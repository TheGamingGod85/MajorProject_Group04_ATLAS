"""
bridge.py — JSON-lines stdio bridge for the Electron UI.

One JSON object per line on stdin/stdout:

  in : {"type": "chat", "text": "..."}   queue a task (or a note while busy)
       {"type": "note", "text": "..."}   inject into the running task
       {"type": "stop"}                  cancel the running task
       {"type": "reset"}                 close the browser, fresh session
                                         (stops the current task first if busy)
       {"type": "exit"}                  shut down
       {"type": "db_config"}             re-send the saved database settings
       {"type": "db_test", "config": {...}}     test credentials, change nothing
       {"type": "db_connect", "config": {...}}  connect, create tables, save
       {"type": "db_schema"}             send the full CREATE TABLE script
       {"type": "settings_get"}          send the current application settings
       {"type": "settings_set", "patch": {...}}  save settings from the UI
       {"type": "voice_audio", "audio_b64": "...", "mime_type": "audio/webm"}
       {"type": "voice_settings_get"}    send public voice configuration + secret status
       {"type": "voice_settings_set", "patch": {...}}  save voice config / API keys
       {"type": "voice_status_get"}      send local speech model status
       {"type": "voice_prepare"}         download/load the local model
       {"type": "voice_transcribe", "audio": "<base64 pcm16>", "request_id": 1}
       {"type": "user_get"}              send the selected user + the user list
       {"type": "user_select", "name": "..."}    pick or create a user
       {"type": "history_get", "limit": 25}      past tasks + results
       {"type": "logs_get", "task_id": 12}       persisted execution log
       {"type": "approval_response", "id": 1, "allow": true, "all": false}

   out: {"type": "ready"}
       {"type": "busy", "value": true|false}
       {"type": "reply", "text": "..."}
       {"type": "error", "text": "..."}
       {"type": "activity", "text": "..."}
       {"type": "task_status", "state": "...", "text": "...", "task_id": 12}
       {"type": "screenshot", "image": "<base64 png>", "url": "..."}
       {"type": "approval_request", "id": 1, "action": "click_at", "detail": "..."}
       {"type": "approval_resolved", "id": 1, "allow": true}
       {"type": "logs", "task_id": 12, "rows": [...]}
       {"type": "db_status", "state": "connected"|"unconfigured"|"error", ...}
       {"type": "db_result", "ok": bool, "text": "...", "action": "..."}
       {"type": "db_schema_sql", "sql": "..."}
       {"type": "settings", "settings": {...}, "secrets": {...}}
       {"type": "settings_saved", "ok": bool, "text": "..."}
       {"type": "voice_status", "state": "absent"|"downloading"|"loading"|"ready"|"error",
        "model": "...", "downloaded": bool, "bytes": 123, "path": "...", "text": "..."}
       {"type": "voice_result", "request_id": 1, "text": "..."}
       {"type": "voice_error", "request_id": 1, "text": "..."}
       {"type": "user", "user": {...}|null, "users": [...]}
       {"type": "history", "rows": [...]}

The password is only ever read here from local settings or a db_* message —
it is never echoed back in any outgoing event.

All rich/print output from the agent stack goes to stderr so stdout stays
protocol-clean.
"""

import json
import queue
import sys
import threading
import time

from . import approval, events, voice
from .db import (
    COMPLETED,
    FAILED,
    STATE_CONNECTED,
    STOPPED,
    DbConfig,
    Recorder,
    agent_type_of,
    authenticate_user,
    cancel_schedule,
    chat_tasks,
    claim_unowned_schedules,
    configure,
    current_user,
    delete_chat,
    ensure_user,
    list_schedules,
    list_users,
    load_config,
    recent_tasks,
    remember_user,
    schema_sql,
    startup_status,
    task_logs,
    test_connection,
)
from .main import Session, load_settings
from .providers import (
    export_provider_secrets,
    list_models,
    provider_secrets_status,
    save_provider_secrets,
)
from .scheduler import Scheduler
from .settings_store import (
    apply_saved,
    claim_legacy_settings,
    export_secrets,
    public_settings,
    save_patch,
    session_scoped_changed,
)
from .voice import VoiceConfigError, VoicePipeline, save_voice_patch


def main() -> int:
    out = sys.stdout
    # Windows pipes default to cp1252 — rich/traceback box chars and our own
    # error text must not blow up mid-write. Protocol stays ASCII via
    # ensure_ascii json; logs go to utf-8 stderr.
    try:
        out.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    # ponytail: whole agent stack prints to stdout (rich consoles resolve
    # sys.stdout dynamically) — shunt it to stderr, keep stdout for JSON only.
    sys.stdout = sys.stderr
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    # Main thread (stdin loop) and worker thread both emit — serialize writes.
    emit_lock = threading.Lock()

    def emit(obj: dict) -> None:
        with emit_lock:
            out.write(json.dumps(obj) + "\n")
            out.flush()

    # Task persistence: one tasks row per task, one execution_logs row per
    # agent action, one task_results row when it finishes. Best-effort — the
    # recorder disables itself rather than letting a database failure kill a
    # task, so this never changes what the agent does.
    recorder = Recorder()
    current: dict = {"task_id": None, "user_id": None, "chat_id": None}

    # Approval gate: the agent thread blocks here while the UI shows the prompt.
    # Ids come from the registry (nonce + counter), so a response from an
    # earlier run can never be replayed into this one.
    registry = approval.ApprovalRegistry()

    def emit_task_status(state: str, text: str = "") -> None:
        emit(
            {
                "type": "task_status",
                "state": state,
                "text": text,
                "task_id": current["task_id"],
                "chat_id": current["chat_id"],
            }
        )

    def emit_event(event: dict) -> None:
        """Agent event sink. events.activity() hands us the whole event dict,
        so forward it as-is — re-wrapping here would ship `text: {type, text}`
        to the renderer and crash its message list. Only activity lines are
        persisted: status changes and screenshots are UI-only."""
        if event.get("type") == "task_status":
            event = {
                **event,
                "task_id": current["task_id"],
                "chat_id": current["chat_id"],
            }
        emit(event)
        if event.get("type") == "activity":
            text = str(event.get("text", ""))
            recorder.log_action(current["task_id"], text, agent_type_of(text))

    def approve(action: str, detail: str) -> bool:
        """Legacy yes/no gate, routed through the same scoped decision."""
        return decide(action, detail) != "block"

    def decide(
        action: str,
        detail: str,
        *,
        risk: str = "",
        scope: str = "",
        explanation: str = "",
    ) -> str:
        """Scoped prompt: `once`, `chat`, or `block`.

        `chat` is remembered by the caller against `scope`, so "this chat"
        never becomes "everything for this task". A timeout or a stop is a
        denial, and the UI is told so its modal closes.
        """
        if settings.get("bypass_permissions"):
            return "once"
        request = registry.open(
            action, detail, risk=risk, scope=scope, explanation=explanation
        )
        emit(request.as_event())
        decision = registry.wait(request)
        if request.expired or request.cancelled:
            emit(
                {
                    "type": "approval_resolved",
                    "id": request.id,
                    "allow": False,
                    "decision": "block",
                    "reason": "expired" if request.expired else "cancelled",
                }
            )
        recorder.log_approval(
            current["task_id"],
            request.detail,
            {"once": "approved_once", "chat": "approved_chat"}.get(decision, "denied"),
        )
        return decision

    events.set_sink(emit_event)
    events.set_approver(approve)
    events.set_decision_approver(decide)

    def emit_db_status(state: str, message: str, config: dict | None = None) -> None:
        """Report database state. `config` must be public_dict() — no password."""
        emit(
            {
                "type": "db_status",
                "state": state,
                "message": message,
                "config": config or {},
            }
        )

    def db_config_from(msg: dict) -> DbConfig:
        """Build settings from a UI message, falling back to saved values.

        A message without a password reuses the saved one, so the renderer
        never has to hold it just to test a connection.
        """
        saved = load_config() or DbConfig()
        raw = msg.get("config") or {}
        password = str(raw.get("password") or "")
        if not password:
            password = saved.password
        try:
            port = int(raw.get("port") or saved.port)
        except (TypeError, ValueError):
            port = saved.port
        return DbConfig(
            host=str(raw.get("host") or saved.host),
            port=port,
            database=str(raw.get("database") or saved.database),
            username=str(raw.get("username") or saved.username),
            password=password,
        )

    settings = load_settings()
    session = Session(settings)
    voice_pipeline = VoicePipeline()
    active_modality: dict = {"value": "text"}
    voice_threads: list[threading.Thread] = []
    ptt_watch_stop = threading.Event()

    def watch_ptt_release(stop_evt: threading.Event) -> None:
        """Poll Windows key state only while global Ctrl+Space hold-to-talk is active."""
        if sys.platform != "win32":
            return
        import ctypes

        user32 = ctypes.windll.user32
        VK_CONTROL = 0x11
        VK_ESCAPE = 0x1B
        VK_SPACE = 0x20
        time.sleep(0.05)
        deadline = time.monotonic() + 60.0
        while not stop_evt.is_set() and time.monotonic() < deadline:
            if user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000:
                emit({"type": "ptt_release", "cancelled": True})
                return
            ctrl_down = bool(user32.GetAsyncKeyState(VK_CONTROL) & 0x8000)
            space_down = bool(user32.GetAsyncKeyState(VK_SPACE) & 0x8000)
            if not (ctrl_down and space_down):
                emit({"type": "ptt_release", "cancelled": False})
                return
            time.sleep(0.025)

    def emit_settings() -> None:
        values, secrets = public_settings(settings, current.get("user_id"))
        emit(
            {
                "type": "settings",
                "settings": values,
                "secrets": secrets,
                "provider_secrets": provider_secrets_status(),
            }
        )

    def handle_models_list(
        provider: str,
        refresh: bool = False,
        endpoint_url: str = "",
        api_key: str = "",
    ) -> None:
        resolved_url = endpoint_url or str(settings.get("custom_endpoint_url") or "")
        models, err = list_models(
            provider,
            refresh=refresh,
            endpoint_url=resolved_url or None,
            api_key=api_key or None,
        )
        emit(
            {
                "type": "models",
                "provider": provider,
                "models": models,
                "error": err,
            }
        )

    def emit_voice_settings() -> None:
        cfg = voice_pipeline.reload()
        emit(
            {
                "type": "voice_settings",
                "config": cfg.public_dict(),
                "secrets": cfg.secrets_status(),
            }
        )

    def handle_voice_audio(audio_b64: str, mime_type: str) -> None:
        emit({"type": "voice_state", "state": "transcribing"})
        try:
            res = voice_pipeline.transcribe_base64(audio_b64, mime_type)
        except VoiceConfigError as exc:
            emit({"type": "voice_error", "text": str(exc)})
            emit({"type": "voice_state", "state": "idle"})
            return
        except Exception as exc:
            emit({"type": "voice_error", "text": f"Transcription failed: {exc}"})
            emit({"type": "voice_state", "state": "idle"})
            return

        if res.empty or not res.text.strip():
            emit(
                {
                    "type": "voice_transcript",
                    "text": "",
                    "empty": True,
                    "provider": res.provider,
                    "as_note": False,
                }
            )
            emit({"type": "voice_state", "state": "idle"})
            return

        transcript = res.text.strip()
        if busy.is_set() and session.note(transcript):
            active_modality["value"] = "audio"
            emit(
                {
                    "type": "voice_transcript",
                    "text": transcript,
                    "empty": False,
                    "provider": res.provider,
                    "as_note": True,
                }
            )
            emit({"type": "voice_state", "state": "idle"})
            return

        emit(
            {
                "type": "voice_transcript",
                "text": transcript,
                "empty": False,
                "provider": res.provider,
                "as_note": False,
            }
        )
        emit({"type": "voice_state", "state": "idle"})
        session.clear_stop()
        tasks.put((transcript, None, "audio"))

    # Speech runs off the stdin loop: downloading a model takes minutes and
    # transcribing takes seconds, neither may block chat or approval messages.
    voice_jobs: queue.Queue = queue.Queue()
    voice_state = {"state": "ready" if voice.is_downloaded() else "absent"}

    def emit_voice_status(state: str, text: str = "") -> None:
        voice_state["state"] = state
        emit({"type": "voice_status", "state": state, "text": text, **voice.status()})

    def run_voice() -> None:
        while True:
            job = voice_jobs.get()
            if job is None:
                return
            kind, msg = job
            try:
                if kind == "prepare":
                    emit_voice_status(
                        "loading" if voice.is_downloaded() else "downloading"
                    )
                    stop = threading.Event()
                    watcher = None
                    if not voice.is_downloaded():
                        def watch() -> None:
                            while not stop.wait(1.0):
                                emit_voice_status("downloading")
                        watcher = threading.Thread(
                            target=watch, daemon=True, name="voice-watch"
                        )
                        watcher.start()
                    try:
                        voice.prepare()
                    finally:
                        stop.set()
                        if watcher is not None:
                            watcher.join(timeout=2)
                    emit_voice_status("ready")
                else:
                    pcm = voice.decode_pcm(str(msg.get("audio") or ""))
                    text = voice.transcribe(pcm, settings)
                    emit(
                        {
                            "type": "voice_result",
                            "request_id": msg.get("request_id"),
                            "text": text,
                        }
                    )
            except Exception as exc:
                detail = str(exc) or type(exc).__name__
                if kind == "prepare":
                    emit_voice_status("error", detail)
                else:
                    emit(
                        {
                            "type": "voice_error",
                            "request_id": msg.get("request_id"),
                            "text": detail,
                        }
                    )

    threading.Thread(target=run_voice, daemon=True, name="voice-worker").start()

    tasks: queue.Queue = queue.Queue()
    busy = threading.Event()
    do_reset = threading.Event()  # reset requested while a task was running

    def reset_session() -> None:
        nonlocal session
        try:
            session.close()
        except Exception:
            pass
        session = Session(settings)
        current["chat_id"] = None
        session.set_user(current.get("user_id"))
        emit({"type": "ready"})

    def switch_user(user_id: int | None) -> None:
        """Apply a different user's settings and session, keeping chats apart."""
        current["user_id"] = user_id
        current["chat_id"] = None
        claim_legacy_settings(user_id)
        fresh = load_settings(user_id)
        # The live Session and every caller hold this same dict, so update it
        # in place: the values that were only a user-A override disappear and
        # the .env/default value takes over again.
        settings.clear()
        settings.update(fresh)
        reset_session()
        if user_id is not None:
            try:
                claim_unowned_schedules(user_id)
            except Exception:
                pass
        emit_settings()

    def run_tasks() -> None:
        while True:
            item = tasks.get()
            if item is None:
                return
            # Items arrive as:
            #   - bare str                  -> (desc, None, "text"), scheduled=False
            #   - 2-tuple (desc, owner_id)  -> (desc, owner_id, "text"), scheduled=True (Scheduler)
            #   - 3-tuple (desc, owner_id, modality) -> Push-to-Talk ("audio"), scheduled=False
            owner_id = None
            modality = "text"
            scheduled = False
            if isinstance(item, tuple):
                if len(item) == 3:
                    msg, owner_id, modality = item
                else:
                    msg, owner_id = item
                    scheduled = True
            else:
                msg = item
            active_modality["value"] = modality
            busy.set()
            emit({"type": "busy", "value": True})
            # Everything below runs inside the try: an exception here used to
            # escape the worker loop, kill its only thread and leave `busy` set
            # forever — the app then silently swallowed every later message as a
            # note to a task that was never running.
            task_id = None
            try:
                user_id = owner_id if owner_id is not None else current.get("user_id")
                if user_id is None:
                    active = current_user()
                    if active:
                        user_id = active.get("user_id")
                        current["user_id"] = user_id
                # A typed message joins the open chat; the first one in a chat
                # takes its own task id as the chat id. A scheduled run always
                # gets a fresh chat so it cannot inject itself into the live
                # conversation.
                chat_id = None if scheduled else current.get("chat_id")
                task_id = recorder.start_task(msg, user_id=user_id, chat_id=chat_id)
                if task_id is not None and chat_id is None:
                    chat_id = task_id
                if not scheduled:
                    current["chat_id"] = chat_id
                current["task_id"] = task_id
                if hasattr(session, "set_user"):
                    session.set_user(user_id)
                if hasattr(session, "set_chat"):
                    session.set_chat(chat_id)
                emit_task_status("running", msg)
                reply = ""
                while True:
                    turn_modality = active_modality["value"]
                    reply = session.chat(msg)
                    emit({"type": "reply", "text": reply, "modality": turn_modality})
                    if (
                        turn_modality == "audio"
                        and reply
                        and not session.is_stopped()
                        and not do_reset.is_set()
                    ):
                        try:
                            speech = voice_pipeline.synthesize(reply)
                            if speech.spoken_text and (
                                speech.audio_b64 or speech.use_browser_tts
                            ):
                                emit(
                                    {
                                        "type": "voice_reply",
                                        "text": speech.spoken_text,
                                        "audio_b64": speech.audio_b64,
                                        "mime_type": speech.mime_type,
                                        "provider": speech.provider,
                                        "use_browser_tts": speech.use_browser_tts,
                                    }
                                )
                        except Exception as tts_exc:
                            emit(
                                {
                                    "type": "voice_error",
                                    "text": f"TTS error: {tts_exc}",
                                }
                            )
                    busy.clear()
                    emit({"type": "busy", "value": False})
                    if do_reset.is_set():
                        break
                    msg = session.take_pending()
                    # A stop ends the whole chain — pending notes are dropped.
                    if msg is None or session.is_stopped():
                        break
                    busy.set()
                    emit({"type": "busy", "value": True})
                final = STOPPED if session.is_stopped() else COMPLETED
                if do_reset.is_set():
                    final = "interrupted"
                verification = getattr(session, "last_verification", None)
                if (
                    verification
                    and verification.get("status") == "failed"
                    and final == COMPLETED
                ):
                    final = FAILED
                recorder.finish_task(task_id, final, reply)
                if verification:
                    emit(
                        {
                            "type": "verification",
                            "status": verification.get("status", "inconclusive"),
                            "details": verification.get("details", ""),
                        }
                    )
                    record_verification = getattr(
                        recorder, "record_verification", None
                    )
                    if record_verification is not None:
                        record_verification(
                            task_id,
                            verification.get("status", "inconclusive"),
                            verification.get("details", ""),
                        )
                emit_task_status(final, reply)
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                if task_id is not None:
                    recorder.log_action(task_id, detail, "agent", FAILED, detail)
                    recorder.finish_task(task_id, FAILED, detail)
                emit_task_status(FAILED, detail)
                emit({"type": "error", "text": detail})
            finally:
                active_modality["value"] = "text"
                current["task_id"] = None
                busy.clear()
                emit({"type": "busy", "value": False})
                if do_reset.is_set():
                    do_reset.clear()
                    reset_session()

    scheduler = None  # bound below; the `finally` must survive an early failure
    threading.Thread(target=run_tasks, daemon=True, name="bridge-worker").start()
    emit({"type": "ready"})

    # Database: load the saved settings, connect, and make sure the ATLAS
    # tables exist. Any failure is reported, never fatal — the UI shows the
    # setup dialog instead of the chat until this succeeds.
    def _init_db():
        try:
            db_state, db_message, db_public = startup_status()
            emit_db_status(db_state, db_message, db_public)
        except Exception as exc:
            emit_db_status("error", f"Database init error: {exc}", None)

    threading.Thread(target=_init_db, daemon=True, name="db-init").start()
    # Don't block startup waiting for DB
    emit_db_status("connecting", "Connecting to the database…", None)

    # Scheduling (§15). A due schedule is pushed onto the very same queue a
    # typed message uses, so it runs the identical pipeline and is recorded the
    # identical way — there is no second execution path to keep in step.
    # Started *after* startup_status so scheduled_tasks exists before the first
    # query; otherwise a fresh database logs one UndefinedTable and any schedule
    # already due is missed until the next poll.
    scheduler = Scheduler(run=lambda desc, owner: tasks.put((desc, owner)))
    scheduler.start()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                emit({"type": "error", "text": "invalid JSON line"})
                continue

            kind = msg.get("type")
            text = str(msg.get("text", ""))

            # Switching users rebuilds the session and swaps their settings;
            # doing that under a running task would pull the floor out of it.
            if kind in ("user_get", "user_select", "user_login", "user_logout") and busy.is_set():
                emit(
                    {
                        "type": "error",
                        "text": "Stop the running task before switching users.",
                    }
                )
                continue

            if kind == "chat" and text:
                active_modality["value"] = "text"
                session.clear_stop()
                tasks.put(text)
            elif kind == "note" and text:
                active_modality["value"] = "text"
                if busy.is_set() and session.note(text):
                    pass  # absorbed by the running task
                else:
                    session.clear_stop()
                    tasks.put(text)
            elif kind == "voice_audio":
                audio_b64 = str(msg.get("audio_b64") or "")
                mime_type = str(msg.get("mime_type") or "audio/webm")
                vt = threading.Thread(
                    target=handle_voice_audio,
                    args=(audio_b64, mime_type),
                    daemon=True,
                    name="bridge-voice-stt",
                )
                voice_threads[:] = [t for t in voice_threads if t.is_alive()]
                voice_threads.append(vt)
                vt.start()
            elif kind == "voice_settings_get":
                emit_voice_settings()
            elif kind == "ptt_watch_release":
                ptt_watch_stop.set()
                ptt_watch_stop = threading.Event()
                watch_evt = ptt_watch_stop
                wt = threading.Thread(
                    target=watch_ptt_release,
                    args=(watch_evt,),
                    daemon=True,
                    name="bridge-ptt-watch",
                )
                voice_threads[:] = [t for t in voice_threads if t.is_alive()]
                voice_threads.append(wt)
                wt.start()
            elif kind == "ptt_stop_watch":
                ptt_watch_stop.set()
            elif kind == "voice_settings_set":
                patch = msg.get("patch") or {}
                try:
                    save_voice_patch(patch)
                except (ValueError, TypeError) as exc:
                    emit(
                        {
                            "type": "voice_settings_saved",
                            "ok": False,
                            "text": str(exc),
                        }
                    )
                else:
                    emit(
                        {
                            "type": "voice_settings_saved",
                            "ok": True,
                            "text": "Voice settings saved.",
                        }
                    )
                    emit_voice_settings()
            elif kind == "stop":
                if busy.is_set():
                    session.stop()
                    # A pending approval would otherwise hold the task for the
                    # full timeout — a stop denies everything still waiting.
                    for waiting in registry.cancel_all():
                        emit(
                            {
                                "type": "approval_resolved",
                                "id": waiting.id,
                                "allow": False,
                                "decision": "block",
                                "reason": "cancelled",
                            }
                        )
            elif kind == "reset":
                if busy.is_set():
                    # The worker closes the session once the stop lands.
                    do_reset.set()
                    session.stop()
                else:
                    reset_session()
            elif kind == "exit":
                break
            elif kind == "status":
                emit(
                    {"type": "ready"}
                )  # renderer re-asks after mount (initial ready may have raced ahead)
            elif kind == "db_config":
                # Re-send what we have (password never included).
                state, message, public = startup_status()
                emit_db_status(state, message, public)
            elif kind == "db_test":
                cfg = db_config_from(msg)
                result = test_connection(cfg)
                emit(
                    {
                        "type": "db_result",
                        "ok": result.ok,
                        "text": result.message,
                        "action": "test",
                    }
                )
            elif kind == "db_connect":
                cfg = db_config_from(msg)
                result = configure(cfg)
                emit(
                    {
                        "type": "db_result",
                        "ok": result.ok,
                        "text": result.message,
                        "action": "connect",
                    }
                )
                # On success the app is unblocked; on failure the saved
                # settings are untouched and the dialog stays open.
                emit_db_status(
                    STATE_CONNECTED if result.ok else "error",
                    result.message,
                    cfg.public_dict(),
                )
            elif kind == "db_schema":
                emit({"type": "db_schema_sql", "sql": schema_sql()})
            elif kind == "user_get":
                active = current_user()
                switch_user((active or {}).get("user_id"))
                emit(
                    {
                        "type": "user",
                        "user": active,
                        "users": list_users(),
                    }
                )
            elif kind == "user_select":
                # Legacy support
                password = str(msg.get("password") or "")
                picked = ensure_user(text, password=password)
                if picked:
                    remember_user(picked["user_id"])
                switch_user((picked or {}).get("user_id"))
                emit(
                    {
                        "type": "user",
                        "user": picked,
                        "users": list_users(),
                        "error": None if picked else "Invalid username or password.",
                    }
                )
            elif kind == "user_login":
                password = str(msg.get("password") or "")
                picked = authenticate_user(text, password=password)
                if not picked:
                    # Try to register if doesn't exist
                    picked = ensure_user(text, password=password)
                if picked:
                    # Per-machine memory only: the database still owns identity
                    # and every task is still recorded against this user_id.
                    remember_user(picked["user_id"])
                switch_user((picked or {}).get("user_id"))
                emit(
                    {
                        "type": "user",
                        "user": picked,
                        "users": list_users(),
                        "error": None if picked else "Invalid username or password.",
                    }
                )
            elif kind == "user_logout":
                remember_user(None)
                switch_user(None)
                emit({"type": "user", "user": None, "users": list_users()})
            elif kind == "history_get":
                try:
                    limit = int(msg.get("limit") or 25)
                except (TypeError, ValueError):
                    limit = 25
                # No signed-in user means no chats, never somebody else's.
                user_id = current.get("user_id")
                emit(
                    {
                        "type": "history",
                        "rows": (
                            recent_tasks(limit=limit, user_id=user_id)
                            if user_id is not None
                            else []
                        ),
                    }
                )
            elif kind == "chat_load":
                if busy.is_set():
                    emit(
                        {
                            "type": "error",
                            "text": "Stop the running task before opening another chat.",
                        }
                    )
                    continue
                try:
                    wanted = int(msg.get("chat_id") or msg.get("task_id"))
                except (TypeError, ValueError):
                    emit({"type": "error", "text": "chat_load needs a chat_id"})
                    continue
                user_id = current.get("user_id")
                rows = chat_tasks(wanted, user_id=user_id)
                if not rows:
                    emit({"type": "error", "text": "That chat is no longer available."})
                    continue
                # A stored chat replaces the live conversation, so the next
                # message continues it instead of the chat left on screen.
                reset_session()
                current["chat_id"] = wanted
                session.set_chat(wanted)
                turns: list[tuple[str, str]] = []
                for row in rows:
                    turns.append(("user", row["description"]))
                    if row["summary"]:
                        turns.append(("assistant", row["summary"]))
                session.load_history(turns)
                emit({"type": "chat_loaded", "chat_id": wanted, "rows": rows})
            elif kind == "chat_delete":
                try:
                    wanted = int(msg.get("chat_id"))
                except (TypeError, ValueError):
                    emit({"type": "error", "text": "chat_delete needs a chat_id"})
                    continue
                user_id = current.get("user_id")
                if user_id is None:
                    emit({"type": "error", "text": "Sign in to delete a chat."})
                    continue
                if busy.is_set() and wanted == current.get("chat_id"):
                    emit(
                        {
                            "type": "error",
                            "text": "Stop the running task before deleting its chat.",
                        }
                    )
                    continue
                if wanted == current.get("chat_id"):
                    current["chat_id"] = None
                emit(
                    {
                        "type": "chat_deleted",
                        "ok": delete_chat(wanted, user_id=user_id),
                        "chat_id": wanted,
                    }
                )
                emit(
                    {
                        "type": "history",
                        "rows": recent_tasks(limit=50, user_id=user_id),
                    }
                )
            elif kind == "schedules_get":
                user_id = current.get("user_id")
                emit(
                    {
                        "type": "schedules",
                        # Send retired one-shots too — the dialog owns the
                        # "show finished" toggle, and a second round trip to
                        # discover their count would be silly.
                        "rows": (
                            list_schedules(user_id=user_id, include_disabled=True)
                            if user_id is not None
                            else []
                        ),
                    }
                )
            elif kind == "schedule_cancel":
                try:
                    wanted = int(msg.get("schedule_id"))
                except (TypeError, ValueError):
                    emit(
                        {"type": "error", "text": "schedule_cancel needs a schedule_id"}
                    )
                else:
                    user_id = current.get("user_id")
                    ok = (
                        cancel_schedule(wanted, user_id=user_id)
                        if user_id is not None
                        else False
                    )
                    emit({"type": "schedule_result", "ok": ok, "schedule_id": wanted})
            elif kind == "logs_get":
                try:
                    wanted = int(msg.get("task_id"))
                except (TypeError, ValueError):
                    emit({"type": "error", "text": "logs_get needs a task_id"})
                else:
                    emit(
                        {
                            "type": "logs",
                            "task_id": wanted,
                            "rows": task_logs(wanted),
                        }
                    )
            elif kind == "approval_response":
                decision = msg.get("decision")
                if decision not in ("once", "chat", "block"):
                    # Older UI: yes/no only.
                    decision = "once" if msg.get("allow") else "block"
                answered = registry.answer(
                    msg.get("id"), decision, allow_all=bool(msg.get("all"))
                )
                if answered is None:
                    continue  # duplicate, stale, timed out or cancelled
                emit(
                    {
                        "type": "approval_resolved",
                        "id": answered.id,
                        "allow": answered.decision != "block",
                        "decision": answered.decision,
                    }
                )
            elif kind == "models_list":
                provider = str(msg.get("provider") or "openrouter").strip().lower()
                refresh = bool(msg.get("refresh"))
                endpoint_url = str(msg.get("endpoint_url") or "").strip()
                api_key = str(msg.get("api_key") or "").strip()
                mt = threading.Thread(
                    target=handle_models_list,
                    args=(provider, refresh, endpoint_url, api_key),
                    daemon=True,
                    name="bridge-models-list",
                )
                voice_threads[:] = [t for t in voice_threads if t.is_alive()]
                voice_threads.append(mt)
                mt.start()
            elif kind == "settings_get":
                emit_settings()
            elif kind == "settings_set":
                patch = msg.get("patch") or {}
                user_id = current.get("user_id")
                try:
                    save_provider_secrets(patch)
                    save_patch(patch, user_id=user_id)
                except (ValueError, TypeError) as exc:
                    emit(
                        {
                            "type": "settings_saved",
                            "ok": False,
                            "text": str(exc),
                        }
                    )
                else:
                    # In-place update: the live Session holds this same dict, so
                    # the next task picks the values up. A session that already
                    # started keeps its browser and models until "New chat".
                    apply_saved(settings, user_id=user_id)
                    export_secrets(user_id=user_id)
                    export_provider_secrets()
                    provider_key_changed = any(
                        str(patch.get(k) or "").strip()
                        for k in ("openrouter_api_key", "nvidia_api_key", "custom_api_key")
                    )
                    emit(
                        {
                            "type": "settings_saved",
                            "ok": True,
                            "text": (
                                "Settings saved."
                                if not (
                                    session.is_active
                                    and (session_scoped_changed(patch) or provider_key_changed)
                                )
                                else "Settings saved. Press New chat to apply them to a new session."
                            ),
                        }
                    )
                    emit_settings()
            elif kind == "voice_status_get":
                emit_voice_status(voice_state["state"])
            elif kind == "voice_prepare":
                voice_jobs.put(("prepare", msg))
            elif kind == "voice_transcribe":
                voice_jobs.put(("transcribe", msg))
            else:
                emit({"type": "error", "text": f"unknown message type: {kind!r}"})
    finally:
        ptt_watch_stop.set()
        events.set_sink(None)
        events.set_approver(None)
        events.set_decision_approver(None)
        for vt in voice_threads:
            vt.join(timeout=2.0)
        if scheduler is not None:
            scheduler.stop()
        tasks.put(None)
        voice_jobs.put(None)
        try:
            session.close()
        except Exception:
            pass  # worker may be mid-call on the same browser

    return 0


if __name__ == "__main__":
    sys.exit(main())
