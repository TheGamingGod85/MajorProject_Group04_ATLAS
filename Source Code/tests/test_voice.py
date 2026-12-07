"""test_voice.py — Push-to-Talk Voice Pipeline & PCM/NIM Transcription tests."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from major_browser_agent import voice

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_voice_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_CONFIG_DIR", str(tmp_path))
    for var in (
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "AZURE_SPEECH_KEY",
        "AZURE_SPEECH_REGION",
        "AZURE_VOICE_NAME",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "VOICE_STT_PROVIDER",
        "VOICE_TTS_PROVIDER",
        "VOICE_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def test_parse_azure_region():
    assert voice.parse_azure_region("eastus") == "eastus"
    assert voice.parse_azure_region("https://westus2.api.cognitive.microsoft.com/") == "westus2"
    assert (
        voice.parse_azure_region("https://centralindia.tts.speech.microsoft.com/cognitiveservices/v1")
        == "centralindia"
    )
    assert voice.parse_azure_region("") == "eastus"


def test_think_tag_filter_streaming():
    flt = voice.ThinkTagFilter()
    chunks = [
        "<thi",
        "nk>internal ",
        "reasoning here</thi",
        "nk>\n\nHello there!",
    ]
    out = "".join(flt.process(c) for c in chunks) + flt.flush()
    assert out == "Hello there!"


def test_format_for_speech_strips_think_markdown_and_urls():
    raw = (
        "<think>Let me analyze the page.</think>\n"
        "### Done!\n"
        "I opened [OpenAI](https://openai.com/research/index) and checked **GPT updates** at "
        "https://www.example.com/some/very/long/path?foo=bar.\n"
        "```python\nprint('hi')\n```"
    )
    spoken = voice.format_for_speech(raw)
    assert "<think>" not in spoken
    assert "Let me analyze" not in spoken
    assert "**" not in spoken
    assert "https://" not in spoken
    assert "foo=bar" not in spoken
    assert "OpenAI" in spoken
    assert "example.com" in spoken


def test_voice_config_persistence_and_write_only_secrets(isolated_voice_dir, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env")
    cfg = voice.load_voice_config()
    assert cfg.groq_api_key == "gsk_from_env"
    assert cfg.resolve_stt_provider() == "groq"
    assert cfg.resolve_tts_provider() == "browser"  # no Azure key -> browser fallback

    updated = voice.save_voice_patch(
        {
            "groq_api_key": "gsk_from_ui",
            "azure_speech_key": "az_secret",
            "azure_speech_region": "https://westus.tts.speech.microsoft.com/cognitiveservices/v1",
            "azure_voice_name": "en-US-AvaMultilingualNeural",
            "voice_enabled": True,
        }
    )
    assert updated.groq_api_key == "gsk_from_ui"
    assert updated.azure_speech_region == "westus"
    assert updated.resolve_tts_provider() == "azure"

    # Public dict never exposes secrets; blank secret patch keeps existing secret.
    pub = updated.public_dict()
    assert "gsk_from_ui" not in json.dumps(pub)
    assert "az_secret" not in json.dumps(pub)
    assert updated.secrets_status() == {
        "groq_api_key": True,
        "azure_speech_key": True,
        "google_api_key": False,
    }

    kept = voice.save_voice_patch({"groq_api_key": "  ", "stt_provider": "auto"})
    assert kept.groq_api_key == "gsk_from_ui"


def test_transcribe_empty_audio_suppressed(isolated_voice_dir):
    cfg = voice.VoiceConfig(groq_api_key="gsk_test")
    res_tiny = voice.transcribe_audio(b"123", config=cfg)
    assert res_tiny.empty is True
    assert res_tiny.text == ""


def test_transcribe_groq_whisper_and_hallucination_guard(isolated_voice_dir):
    cfg = voice.VoiceConfig(groq_api_key="gsk_test", stt_provider="groq")
    payload = b"x" * 2048

    fake_resp_good = SimpleNamespace(
        text="Open Wikipedia and search for Saturn",
        segments=[{"no_speech_prob": 0.05}],
    )
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = fake_resp_good

    with patch("groq.Groq", return_value=fake_client):
        res = voice.transcribe_audio(payload, "audio/webm", config=cfg)
    assert res.empty is False
    assert res.provider == "groq"
    assert res.text == "Open Wikipedia and search for Saturn"

    # Whisper hallucinating "Thank you." on silence must be suppressed.
    fake_resp_silent = SimpleNamespace(
        text="Thank you.",
        segments=[{"no_speech_prob": 0.92}],
    )
    fake_client.audio.transcriptions.create.return_value = fake_resp_silent
    with patch("groq.Groq", return_value=fake_client):
        res_silent = voice.transcribe_audio(payload, "audio/webm", config=cfg)
    assert res_silent.empty is True
    assert res_silent.text == ""


def test_synthesize_speech_azure_and_browser_fallback(isolated_voice_dir):
    # Browser fallback when no Azure key is configured
    cfg_browser = voice.VoiceConfig(tts_provider="auto", azure_speech_key="")
    res_browser = voice.synthesize_speech("<think>hmm</think>All done!", config=cfg_browser)
    assert res_browser.provider == "browser"
    assert res_browser.use_browser_tts is True
    assert res_browser.spoken_text == "All done!"
    assert res_browser.audio_b64 is None

    # Azure Neural TTS REST path
    cfg_azure = voice.VoiceConfig(
        tts_provider="azure",
        azure_speech_key="az-key",
        azure_speech_region="eastus",
        azure_voice_name="en-US-JennyMultilingualNeural",
    )
    fake_http_resp = MagicMock()
    fake_http_resp.content = b"FAKE_MP3_BYTES"
    fake_http_client = MagicMock()
    fake_http_client.__enter__.return_value = fake_http_client
    fake_http_client.post.return_value = fake_http_resp

    with patch("major_browser_agent.voice.httpx.Client", return_value=fake_http_client):
        res_azure = voice.synthesize_speech("**Done!**", config=cfg_azure)

    assert res_azure.provider == "azure"
    assert res_azure.use_browser_tts is False
    assert res_azure.mime_type == "audio/mpeg"
    assert base64.b64decode(res_azure.audio_b64) == b"FAKE_MP3_BYTES"
    call_kwargs = fake_http_client.post.call_args.kwargs
    assert "eastus.tts.speech.microsoft.com/cognitiveservices/v1" in fake_http_client.post.call_args.args[0]
    assert call_kwargs["headers"]["Ocp-Apim-Subscription-Key"] == "az-key"


def test_bridge_voice_settings_and_empty_audio_roundtrip(tmp_path):
    """Spawn real bridge subprocess and verify voice_settings + empty voice_audio handling."""
    env = os.environ.copy()
    env["ATLAS_CONFIG_DIR"] = str(tmp_path)
    env["GROQ_API_KEY"] = "gsk_smoke_test"

    proc = subprocess.Popen(
        [sys.executable, "-m", "major_browser_agent.bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        env=env,
    )
    cmds = [
        {"type": "voice_settings_get"},
        {"type": "voice_settings_set", "patch": {"azure_speech_region": "westus2"}},
        {"type": "voice_audio", "audio_b64": base64.b64encode(b"tiny").decode("ascii"), "mime_type": "audio/webm"},
        {"type": "exit"},
    ]
    proc.stdin.write("\n".join(json.dumps(c) for c in cmds) + "\n")
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=60)

    evts = [json.loads(line) for line in out.splitlines()]
    assert any(e["type"] == "voice_settings_saved" and e["ok"] is True for e in evts)
    vs_events = [e for e in evts if e["type"] == "voice_settings"]
    assert vs_events[-1]["config"]["azure_speech_region"] == "westus2"
    assert vs_events[-1]["secrets"]["groq_api_key"] is True
    # Tiny audio clip must trigger empty turn suppression rather than running Planner/Executor.
    assert any(e["type"] == "voice_transcript" and e["empty"] is True for e in evts)
    assert not any(e["type"] == "reply" for e in evts)
    assert proc.returncode == 0


def test_bridge_modality_separation_chat_vs_voice(isolated_voice_dir, monkeypatch):
    """Text chat stays silent (no voice_reply); voice_audio executes and speaks reply."""
    import io
    import queue
    from major_browser_agent import bridge

    voice.save_voice_patch({"groq_api_key": "gsk_test", "tts_provider": "browser"})

    stdin_q: queue.Queue[str | None] = queue.Queue()
    emitted: list[dict] = []
    got_text_reply = queue.Queue()
    got_voice_reply = queue.Queue()

    class FakeStdin:
        def __iter__(self):
            while True:
                item = stdin_q.get()
                if item is None:
                    return
                yield item

    class FakeStdout(io.StringIO):
        def write(self, s: str) -> int:
            for line in s.splitlines():
                if line.strip():
                    ev = json.loads(line)
                    emitted.append(ev)
                    if ev["type"] == "reply" and ev.get("modality") == "text":
                        got_text_reply.put(ev)
                    elif ev["type"] == "voice_reply":
                        got_voice_reply.put(ev)
            return len(s)

    class FakeSession:
        is_active = False

        def __init__(self, settings):
            pass

        def clear_stop(self):
            pass

        def is_stopped(self):
            return False

        def take_pending(self):
            return None

        def close(self):
            pass

        def chat(self, msg: str) -> str:
            return f"<think>thought</think>**Handled**: {msg}"

    class FakeScheduler:
        def __init__(self, run):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(bridge, "Session", FakeSession)
    monkeypatch.setattr(bridge, "Scheduler", FakeScheduler)
    monkeypatch.setattr(bridge, "startup_status", lambda: ("unconfigured", "", {}))
    monkeypatch.setattr(sys, "stdin", FakeStdin())
    monkeypatch.setattr(sys, "stdout", FakeStdout())
    monkeypatch.setattr(sys, "stderr", FakeStdout())

    fake_audio = base64.b64encode(b"v" * 2048).decode("ascii")
    prev_sink = bridge.events._sink
    prev_approver = bridge.events._approver
    try:
        with patch.object(
            voice.VoicePipeline,
            "transcribe_base64",
            return_value=voice.TranscriptionResult(text="open example", provider="groq"),
        ):
            import threading

            t = threading.Thread(target=bridge.main, daemon=True)
            t.start()

            # 1. Text chat -> must produce reply(modality='text') and NO voice_reply
            stdin_q.put(json.dumps({"type": "chat", "text": "hello text"}))
            got_text_reply.get(timeout=5)
            assert not any(e["type"] == "voice_reply" for e in emitted)

            # 2. Voice turn -> must emit voice_transcript, execute, emit reply(audio) + voice_reply
            stdin_q.put(json.dumps({"type": "voice_audio", "audio_b64": fake_audio, "mime_type": "audio/webm"}))
            vr = got_voice_reply.get(timeout=5)
            assert vr["provider"] == "browser"
            assert vr["text"] == "Handled: open example"
            assert any(
                e["type"] == "voice_transcript" and e["text"] == "open example" and e["empty"] is False
                for e in emitted
            )

            stdin_q.put(json.dumps({"type": "exit"}))
            stdin_q.put(None)
            t.join(timeout=5)
    finally:
        bridge.events.set_sink(prev_sink)
        bridge.events.set_approver(prev_approver)


def test_voice_config_ptt_mode_and_global_toggle(isolated_voice_dir):
    cfg_default = voice.load_voice_config()
    assert cfg_default.ptt_mode == "hold"
    assert cfg_default.global_ptt_enabled is True

    updated = voice.save_voice_patch({"ptt_mode": "toggle", "global_ptt_enabled": False})
    assert updated.ptt_mode == "toggle"
    assert updated.global_ptt_enabled is False

    reloaded = voice.load_voice_config()
    assert reloaded.ptt_mode == "toggle"
    assert reloaded.global_ptt_enabled is False

    with pytest.raises(ValueError):
        voice.save_voice_patch({"ptt_mode": "invalid"})


def test_bridge_ptt_watch_release_emits_release(isolated_voice_dir, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Win32 GetAsyncKeyState test")

    import ctypes
    import io
    import queue
    from major_browser_agent import bridge

    stdin_q: queue.Queue[str | None] = queue.Queue()
    emitted: list[dict] = []
    got_release = queue.Queue()

    class _FakeStdin(io.StringIO):
        def __iter__(self):
            return self

        def __next__(self):
            item = stdin_q.get()
            if item is None:
                raise StopIteration
            return item + "\n"

    class _FakeStdout:
        def write(self, data: str) -> int:
            for line in data.splitlines():
                if line.strip():
                    ev = json.loads(line)
                    emitted.append(ev)
                    if ev.get("type") == "ptt_release":
                        got_release.put(ev)
            return len(data)

        def flush(self):
            pass

        def reconfigure(self, **kwargs):
            pass

    calls = {"n": 0}

    def fake_get_async_key_state(vk: int) -> int:
        calls["n"] += 1
        # First poll: Ctrl & Space held, Esc not held. Next poll: Space released.
        if vk == 0x1B:
            return 0
        if calls["n"] <= 2:
            return 0x8000
        return 0x8000 if vk == 0x11 else 0

    monkeypatch.setattr(ctypes.windll.user32, "GetAsyncKeyState", fake_get_async_key_state)
    monkeypatch.setattr(bridge.sys, "stdin", _FakeStdin())
    monkeypatch.setattr(bridge.sys, "stdout", _FakeStdout())
    monkeypatch.setattr(bridge, "startup_status", lambda: ("connected", "ok", {}))
    monkeypatch.setattr(bridge, "current_user", lambda: {"user_id": 1, "name": "Test"})
    monkeypatch.setattr(bridge, "list_users", lambda: [{"user_id": 1, "name": "Test"}])
    monkeypatch.setattr(bridge, "Recorder", lambda: MagicMock())
    monkeypatch.setattr(bridge, "Scheduler", lambda *a, **kw: MagicMock())

    import threading

    t = threading.Thread(target=bridge.main, daemon=True)
    t.start()
    stdin_q.put(json.dumps({"type": "ptt_watch_release"}))
    rel = got_release.get(timeout=5)
    assert rel == {"type": "ptt_release", "cancelled": False}
    stdin_q.put(json.dumps({"type": "exit"}))
    stdin_q.put(None)
    t.join(timeout=5)


class FakeModel:
    def __init__(self):
        self.calls: list[int] = []

    def recognize(self, waveform, sample_rate=16_000):
        self.calls.append(len(waveform))
        return f"part{len(self.calls)}"


def test_decode_pcm_rejects_garbage():
    with pytest.raises(ValueError):
        voice.decode_pcm("not base64!")


def test_local_transcription_chunks_long_audio(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(voice, "_model", fake)
    pcm = b"\x00\x00" * (16_000 * 30)  # 30 s

    assert voice.transcribe_local(pcm) == "part1 part2"
    assert fake.calls == [16_000 * 25, 16_000 * 5]


def test_local_transcription_rejects_empty_audio(monkeypatch):
    monkeypatch.setattr(voice, "_model", FakeModel())
    with pytest.raises(ValueError):
        voice.transcribe_local(b"")


def test_wav_bytes_is_a_valid_16khz_mono_wav():
    pcm = b"\x01\x00" * 160
    with wave.open(io.BytesIO(voice.wav_bytes(pcm))) as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16_000
        assert wav.getnframes() == 160


def test_provider_falls_back_to_local():
    assert voice.provider({}) == "local"
    assert voice.provider({"voice_provider": "bogus"}) == "local"
    assert voice.provider({"voice_provider": "nvidia"}) == "nvidia"


def test_off_provider_refuses(monkeypatch):
    monkeypatch.setattr(voice, "_model", FakeModel())
    with pytest.raises(ValueError):
        voice.transcribe(b"\x00\x00" * 10, {"voice_provider": "off"})


def test_is_downloaded_needs_the_int8_graphs(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_CONFIG_DIR", str(tmp_path))
    folder = voice.model_dir()
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    assert not voice.is_downloaded()  # config alone is a partial download
    (folder / "encoder-model.int8.onnx").write_bytes(b"x")
    (folder / "decoder_joint-model.int8.onnx").write_bytes(b"x")
    assert voice.is_downloaded()


def test_nim_upload_shape(monkeypatch):
    captured = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"text": "  hello world  "}'

    def fake_urlopen(request, timeout):
        captured.append(request)
        return Response()

    monkeypatch.setenv("NVIDIA_API_KEY", "nv-key")
    monkeypatch.setattr(voice.urllib.request, "urlopen", fake_urlopen)

    text = voice.transcribe_nim(
        b"\x00\x00" * 160, {"nvidia_voice_model": "nvidia/custom-asr"}
    )

    assert text == "hello world"
    request = captured[0]
    assert request.full_url == voice.NIM_URL
    assert request.get_header("Authorization") == "Bearer nv-key"
    assert b'name="model"' in request.data
    assert b"nvidia/custom-asr" in request.data
    assert request.data.startswith(b"--")


def test_nim_requires_a_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(ValueError):
        voice.transcribe_nim(b"\x00\x00", {})
