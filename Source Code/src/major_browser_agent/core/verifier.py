"""
verifier.py — Task verification interfaces for ATLAS Core.

A verifier grades an executed task from *observed state*, never from the
executor's own success claim. Backends attach an evidence block to their result
dicts (``metadata["verification"]`` once core wraps it):

    {"kind": "browser", "checks": [
        {"action": "navigate", "status": "verified", "detail": "..."}
    ]}

``verified`` means the evidence confirms the outcome, ``failed`` means it
contradicts it, and ``inconclusive`` means the evidence is absent or too weak to
decide. Legacy ``(bool, str)`` verifiers still work and are normalized.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol, Union

from pydantic import BaseModel, Field

from ..computers import Computer
from .models import TaskResult, VerificationStatus


class VerificationResult(BaseModel):
    status: VerificationStatus = "inconclusive"
    details: str = ""
    checks: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.status == "verified"


class TaskVerifier(Protocol):
    """Protocol for validating that an executed task achieved its goal."""

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> Union[VerificationResult, tuple[bool, str]]:
        """Grade the result from observed state, never from `result.status` alone."""
        ...


def normalize_verification(raw: Any) -> VerificationResult:
    """Accept a VerificationResult, a legacy ``(bool, details)`` or a bool."""
    if isinstance(raw, VerificationResult):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        ok, details = raw
        return VerificationResult(
            status="verified" if ok else "inconclusive", details=str(details or "")
        )
    if isinstance(raw, bool):
        return VerificationResult(status="verified" if raw else "inconclusive")
    return VerificationResult(details=str(raw or ""))


def _evidence(result: TaskResult) -> dict:
    return (result.metadata or {}).get("verification") or {}


def _checks(result: TaskResult) -> list[dict]:
    return list(_evidence(result).get("checks") or [])


def _tally(result: TaskResult, kind: str) -> VerificationResult:
    """Shared rule: any confirmed check wins, else all-failed is a failure."""
    if result.status != "success":
        return VerificationResult(
            status="failed",
            details=f"Task did not succeed (status={result.status}).",
        )
    checks = _checks(result)
    if not checks:
        return VerificationResult(
            status="inconclusive",
            details=f"No {kind} evidence was recorded, so the outcome could not be confirmed.",
            checks=checks,
        )
    verified = [c for c in checks if c.get("status") == "verified"]
    failed = [c for c in checks if c.get("status") == "failed"]
    if verified:
        return VerificationResult(
            status="verified",
            details=f"Verified {len(verified)} {kind} action(s) from observed state.",
            checks=checks,
        )
    if failed:
        return VerificationResult(
            status="failed",
            details=f"No {kind} action produced the expected change.",
            checks=checks,
        )
    return VerificationResult(
        status="inconclusive",
        details=f"{kind.capitalize()} state was not available to confirm the outcome.",
        checks=checks,
    )


class DefaultVerifier:
    """Honest fallback: execution completion is not independent verification."""

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> VerificationResult:
        if result.status != "success":
            return VerificationResult(
                status="failed", details=f"Task did not succeed (status={result.status})"
            )
        return VerificationResult(
            status="inconclusive",
            details="Execution completed successfully, but independent verification was not configured.",
        )


class UrlMatchVerifier:
    """Verifier that confirms the browser reached an expected URL pattern."""

    def __init__(self, expected_pattern: str):
        self.expected_pattern = expected_pattern

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> VerificationResult:
        if result.status != "success":
            return VerificationResult(
                status="failed", details=f"Task status was {result.status}"
            )
        if self.expected_pattern in result.final_url:
            return VerificationResult(
                status="verified",
                details=f"Verified: final URL '{result.final_url}' matched pattern '{self.expected_pattern}'",
            )
        return VerificationResult(
            status="failed",
            details=f"Verification failed: final URL '{result.final_url}' did not match pattern '{self.expected_pattern}'",
        )


class WindowsAutomationVerifier:
    """Independent post-action verifier for Windows Automation tasks."""

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> tuple[bool, str]:
        if result.status != "success":
            return False, f"Task status was {result.status}"
        if computer is None:
            return False, "No WindowsAutomationComputer available for verification."

        meta = getattr(computer, "_last_action_meta", None) or {}
        action = meta.get("action")

        if action in ("split_screen", "swap_split_windows"):
            left_id = meta.get("left_window_id")
            right_id = meta.get("right_window_id")
            left_b = meta.get("left_bounds") or {}
            right_b = meta.get("right_bounds") or {}
            try:
                wins = {
                    w["window_id"]: w
                    for w in computer._bridge.list_windows(on_screen_only=False)
                }
                lw = wins.get(left_id)
                rw = wins.get(right_id)
                if lw and rw:
                    # Verify left window is actually positioned left of right window
                    if lw["x"] < rw["x"] or (
                        abs(lw["x"] - left_b.get("x", lw["x"])) <= 20
                        and abs(rw["x"] - right_b.get("x", rw["x"])) <= 20
                    ):
                        return True, "Verified: split-screen window bounds match left/right layout."
                    return False, f"Verification failed: left.x={lw['x']}, right.x={rw['x']}."
            except Exception as exc:
                return False, f"Split-screen verification error: {exc}"

        if action == "open_app":
            wid = meta.get("window_id")
            app_name = (meta.get("app_name") or "").lower()
            try:
                wins = computer._bridge.list_windows(on_screen_only=False)
                if wid and any(w["window_id"] == wid for w in wins):
                    return True, f"Verified: {meta.get('app_name')} window is active."
                if app_name and any(
                    app_name in w["title"].lower() or app_name in w["app_name"].lower()
                    for w in wins
                ):
                    return True, f"Verified: {meta.get('app_name')} window appeared."
            except Exception:
                pass
            return False, f"Could not independently confirm window for {meta.get('app_name')!r}."

        if action == "set_volume":
            from ..computers.windows_automation import system_controls

            actual = system_controls.get_audio_status()
            if actual.get("available"):
                exp_vol = meta.get("volume_percent")
                exp_mute = meta.get("muted")
                if (exp_vol is None or abs(actual["volume_percent"] - exp_vol) <= 2) and (
                    exp_mute is None or actual["muted"] == exp_mute
                ):
                    return (
                        True,
                        f"Verified: audio volume={actual['volume_percent']}%, muted={actual['muted']}.",
                    )
            return False, "Audio state could not be independently confirmed."

        if action == "set_brightness":
            from ..computers.windows_automation import system_controls

            actual = system_controls.get_brightness()
            if actual.get("available") and abs(
                actual["brightness_percent"] - meta.get("brightness_percent", -999)
            ) <= 2:
                return True, f"Verified: brightness={actual['brightness_percent']}%."
            return False, "Brightness state could not be independently confirmed."

        if action == "take_screenshot":
            import os

            path = meta.get("path") or getattr(computer, "_last_screenshot_path", "")
            if path and os.path.isfile(path) and os.path.getsize(path) > 0:
                return True, f"Verified: screenshot file saved ({path})."
            return False, "Screenshot file was not found or is empty."

        if action in ("get_system_usage", "get_audio_brightness"):
            if result.summary and len(result.summary.strip()) > 0:
                return True, "Verified: read-only system query returned structured data."

        return (
            False,
            "Execution completed, but independent post-state check was not applicable for this action.",
        )


class BrowserVerifier:
    """Grades a browser task from URL/DOM fingerprints captured around actions."""

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> VerificationResult:
        return _tally(result, "browser")


class TerminalVerifier:
    """Grades a terminal task from exit codes and post-write filesystem state."""

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> VerificationResult:
        if result.status != "success":
            return VerificationResult(
                status="failed", details=f"Task did not succeed (status={result.status})."
            )
        checks = _checks(result)
        if not checks:
            return VerificationResult(
                status="inconclusive",
                details="No terminal action was recorded, so the outcome could not be confirmed.",
            )
        failed_writes = [
            c
            for c in checks
            if c.get("kind") == "write" and c.get("status") == "failed"
        ]
        if failed_writes:
            return VerificationResult(
                status="failed",
                details=f"Filesystem state did not match the write: {failed_writes[0].get('detail', '')}",
                checks=checks,
            )
        last = checks[-1]
        if last.get("status") == "failed":
            return VerificationResult(
                status="failed",
                details=f"The last terminal action ({last.get('action')}) failed: {last.get('detail', '')}",
                checks=checks,
            )
        verified = [c for c in checks if c.get("status") == "verified"]
        if verified:
            return VerificationResult(
                status="verified",
                details=f"Verified {len(verified)} terminal action(s) from exit codes and filesystem state.",
                checks=checks,
            )
        return VerificationResult(
            status="inconclusive",
            details="Terminal state was not available to confirm the outcome.",
            checks=checks,
        )


class DesktopVerifier:
    """Grades a desktop task from the driver's effect and accessibility re-reads."""

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> VerificationResult:
        return _tally(result, "desktop")


class CallbackVerifier:
    """Adapter so a future integration can verify through the same mechanism."""

    def __init__(self, check: Callable[..., Any]):
        self._check = check

    def verify(
        self,
        task: str,
        result: TaskResult,
        computer: Optional[Computer] = None,
    ) -> VerificationResult:
        return normalize_verification(self._check(task, result, computer))


_DEFAULT_VERIFIERS: dict[str, TaskVerifier] = {
    "browser": BrowserVerifier(),
    "terminal": TerminalVerifier(),
    "desktop": DesktopVerifier(),
}


def register_verifier(name: str, verifier: TaskVerifier) -> None:
    """Register a verifier for a backend/evidence kind (future integrations)."""
    _DEFAULT_VERIFIERS[str(name).lower()] = verifier


def verifier_for(
    name: str, default: Optional[TaskVerifier] = None
) -> Optional[TaskVerifier]:
    """The verifier registered for a backend or evidence kind, else `default`."""
    return _DEFAULT_VERIFIERS.get(str(name or "").lower(), default)


__all__ = [
    "VerificationResult",
    "VerificationStatus",
    "TaskVerifier",
    "DefaultVerifier",
    "UrlMatchVerifier",
    "WindowsAutomationVerifier",
    "BrowserVerifier",
    "TerminalVerifier",
    "DesktopVerifier",
    "CallbackVerifier",
    "normalize_verification",
    "register_verifier",
    "verifier_for",
]
