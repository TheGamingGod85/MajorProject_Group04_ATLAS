"""
runtime.py — ATLAS Core execution runtime.

Extracts computer execution, lifecycle management, approval policy gating,
event distribution, and result verification into a standalone runtime that can
be invoked by external orchestrators (via MCP) or standalone agents (via Planner).
"""

from __future__ import annotations

import base64
import logging
import threading
from typing import Any, Callable, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from .. import events
from ..computers import Computer, EnvState
from ..executor import Executor
from .models import TaskOptions, TaskResult
from .policy import ApprovalPolicy
from .verifier import (
    DefaultVerifier,
    TaskVerifier,
    normalize_verification,
    verifier_for,
)

logger = logging.getLogger(__name__)


class AtlasCore:
    """
    Core execution runtime for ATLAS computer use.

    Responsibilities:
    - Computer & executor lifecycle management
    - Policy and approval enforcement
    - Task execution orchestration
    - Verification and result structuring
    - Telemetry and event bridging
    """

    def __init__(
        self,
        computer: Optional[Computer] = None,
        executor: Optional[Executor] = None,
        model: Optional[BaseChatModel] = None,
        settings: Optional[dict] = None,
        policy: Optional[ApprovalPolicy] = None,
        verifier: Optional[TaskVerifier] = None,
        telemetry_sink: Optional[Callable[[dict], None]] = None,
    ):
        self._computer = computer
        self._executor = executor
        self._model = model
        self._settings = settings or {}
        self._policy = policy or ApprovalPolicy()
        self._verifier = verifier
        self._telemetry_sink = telemetry_sink

        self._active = False
        self._screencast = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def computer(self) -> Optional[Computer]:
        return self._computer

    @property
    def executor(self) -> Optional[Executor]:
        return self._executor

    def clear_grants(self) -> None:
        """Drop chat-scoped browser approvals (a chat change must not inherit them)."""
        if self._executor is not None:
            self._executor.clear_grants()

    @property
    def policy(self) -> ApprovalPolicy:
        return self._policy

    # ------------------------------------------------------------------
    # Lifecycle Management
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Lazily initialize the computer backend, screencast, and executor."""
        with self._lock:
            if self._active:
                return

            # If executor and computer are already provided (e.g. in tests)
            if self._executor is not None and self._computer is not None:
                self._active = True
                return

            # Build from settings if not supplied
            from ..main import DEFAULTS, build_computer, build_model

            if self._settings:
                full_settings = DEFAULTS.copy()
                full_settings.update(self._settings)
                self._settings = full_settings

            if self._model is None and self._settings:
                provider = self._settings.get("executor_provider", "ollama")
                model_name = self._settings.get("executor_model", "qwen3-vl:8b")
                keep_alive = self._settings.get("keep_alive", -1)
                self._model = build_model(
                    provider,
                    model_name,
                    keep_alive,
                    role="executor",
                    requires_vision=True,
                    custom_endpoint_url=self._settings.get("custom_endpoint_url"),
                )

            if self._computer is None and self._settings:
                self._computer = build_computer(self._settings)

            if self._computer is not None and hasattr(self._computer, "__enter__"):
                try:
                    browser_computer = self._computer.__enter__()
                except Exception:
                    try:
                        if hasattr(self._computer, "__exit__"):
                            self._computer.__exit__(None, None, None)
                    except Exception:
                        pass
                    self._computer = None
                    self._executor = None
                    raise
            else:
                browser_computer = self._computer

            if (
                self._executor is None
                and browser_computer is not None
                and self._model is not None
            ):
                bvm = str(self._settings.get("browser_vision_mode", "always")).strip().lower()
                if bvm == "tree_ask":
                    v_mode, v_perm = "tree_first", (lambda: "ask")
                elif bvm == "tree_first":
                    v_mode, v_perm = "tree_first", (lambda: "always")
                else:
                    v_mode, v_perm = "always", None
                self._executor = Executor(
                    computer=browser_computer,
                    model=self._model,
                    vision_mode=v_mode,
                    vision_permission_provider=v_perm,
                )

            self._active = True
            self._start_screencast()

    def _start_screencast(self) -> None:
        """Attach CDP screencast if supported by the browser computer.

        `everyNthFrame` 3 keeps the pane fluid (~20fps) at a third of the IPC
        and encode cost; watching an agent work does not need every repaint.
        Raise it if the pane is the bottleneck rather than the bridge.
        """
        if self._computer is None:
            return
        if not getattr(self._computer, "supports_browser_tabs", True):
            return
        try:
            page = getattr(self._computer, "_page", None)
            if page is None:
                state = self._computer.current_state()
                page = getattr(state, "page", None)
            if page and hasattr(page, "context"):
                cdp = page.context.new_cdp_session(page)
                cdp.on("Page.screencastFrame", lambda f: self._on_frame(cdp, f))
                cdp.send(
                    "Page.startScreencast",
                    {
                        "format": "jpeg",
                        "quality": 60,
                        "maxWidth": 1280,
                        "everyNthFrame": 3,
                    },
                )
                self._screencast = cdp
        except Exception:
            self._screencast = None
        self._publish_initial_frame()

    @staticmethod
    def _on_frame(cdp, frame: dict) -> None:
        try:
            cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})
        except Exception:
            pass
        events.view(frame.get("data", ""))

    def _stop_screencast(self) -> None:
        cdp, self._screencast = self._screencast, None
        if cdp is None:
            return
        try:
            cdp.send("Page.stopScreencast")
            cdp.detach()
        except Exception:
            pass

    def _publish_initial_frame(self) -> None:
        if self._computer is None:
            return
        if getattr(self._computer, "default_vision_mode", "always") != "always":
            return
        try:
            state = self._computer.current_state()
            if state.screenshot:
                events.view(base64.b64encode(state.screenshot).decode("utf-8"), state.url)
        except Exception:
            pass

    def close(self) -> None:
        """Clean up screencast and computer session."""
        with self._lock:
            self._stop_screencast()
            if self._active and self._computer is not None:
                if hasattr(self._computer, "__exit__"):
                    try:
                        self._computer.__exit__(None, None, None)
                    except Exception:
                        pass
            self._active = False

    # ------------------------------------------------------------------
    # Cancellation Controls
    # ------------------------------------------------------------------

    def request_stop(self) -> None:
        """Signal running execution to bail out cleanly."""
        self._stop.set()
        if self._executor is not None:
            self._executor.request_stop()

    def clear_stop(self) -> None:
        """Reset stop signal for subsequent tasks."""
        self._stop.clear()
        if self._executor is not None:
            self._executor.clear_stop()

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    # ------------------------------------------------------------------
    # Execution Orchestration
    # ------------------------------------------------------------------

    def execute_task(
        self,
        task: str,
        options: Optional[TaskOptions] = None,
        approval_handler: Optional[Callable[[str, str], bool]] = None,
        verifier: Optional[TaskVerifier] = None,
    ) -> TaskResult:
        """
        Execute a self-contained computer task through ATLAS Core.

        Orchestration sequence:
            1. Ensure runtime is started.
            2. Bind approval policy/handler to prevent unauthorized actions.
            3. Execute action loop via Executor.
            4. Run verifier hook (distinguishing execution completion from verified success).
            5. Emit telemetry and events.
            6. Return structured TaskResult.
        """
        opts = options or TaskOptions()

        if not task or not task.strip():
            return TaskResult(
                status="failed",
                summary="Empty task description provided.",
                error="Empty task description",
                verified=False,
                verification_status="failed",
            )

        self.start()

        if self._executor is None:
            return TaskResult(
                status="failed",
                summary="ATLAS Core executor is not initialized.",
                error="ExecutorNotInitialized",
                verified=False,
                verification_status="failed",
            )

        # Configure approval handler for this execution run
        original_policy_handler = self._policy._handler
        original_auto_approve = self._policy.auto_approve

        if approval_handler is not None:
            self._policy.set_handler(approval_handler)
        if opts.auto_approve:
            self._policy.auto_approve = True

        # Hook policy into global events approver so Executor.run_task uses it
        previous_global_approver = events._approver
        self._policy.set_fallback(previous_global_approver)
        events.set_approver(self._policy.check)

        events.status("running", f"ATLAS Core: {task}")

        try:
            raw_result = self._executor.run_task(
                task, max_iterations=opts.max_iterations
            )
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            events.status("failed", detail)
            return TaskResult(
                status="failed",
                summary=f"Execution error: {detail}",
                error=detail,
                verified=False,
                verification_status="failed",
            )
        finally:
            # Restore previous approval settings
            self._policy.set_handler(original_policy_handler)
            self._policy.set_fallback(None)
            self._policy.auto_approve = original_auto_approve
            events.set_approver(previous_global_approver)

        status_str = raw_result.get("status", "failed")
        if status_str not in ("success", "failed", "needs_clarification", "stopped"):
            status_str = "failed"

        task_result = TaskResult(
            status=status_str,
            summary=raw_result.get("summary", ""),
            milestones=raw_result.get("milestones", []),
            final_url=raw_result.get("final_url", ""),
            tabs=raw_result.get("tabs", []),
            clarification_question=raw_result.get("clarification_question"),
            verified=False,
        )
        evidence = raw_result.get("verification") or {}
        task_result.metadata["verification"] = evidence

        # The backend's evidence names its kind; a future integration can
        # register a verifier and use the same path.
        active_verifier = (
            verifier
            or self._verifier
            or verifier_for(evidence.get("kind", ""))
            or DefaultVerifier()
        )

        # Run verification check
        try:
            verdict = normalize_verification(
                active_verifier.verify(task, task_result, self._computer)
            )
        except Exception as v_exc:
            verdict = normalize_verification(
                (False, f"Verifier error: {v_exc}")
            )
        task_result.verification_status = verdict.status
        task_result.verified = verdict.status == "verified"
        task_result.verification_details = verdict.details

        # A verified failure is a real failure: a tool returning "done" does not
        # override state that says otherwise.
        if task_result.status == "success" and verdict.status == "failed":
            task_result.status = "failed"
            task_result.error = task_result.error or verdict.details

        # Emit telemetry if configured
        if self._telemetry_sink is not None:
            try:
                self._telemetry_sink(
                    {
                        "task": task,
                        "result": task_result.to_dict(),
                        "final_url": task_result.final_url,
                    }
                )
            except Exception as t_exc:
                logger.debug("Telemetry sink error: %s", t_exc)

        # Emit final event status
        events.status(task_result.status, task_result.summary)
        return task_result
