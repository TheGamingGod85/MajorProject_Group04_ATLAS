"""
core — Reusable computer-use runtime for ATLAS.
"""

from .models import TaskOptions, TaskResult, TaskStatus, VerificationStatus
from .policy import ApprovalHandler, ApprovalPolicy
from .runtime import AtlasCore
from .verifier import (
    BrowserVerifier,
    CallbackVerifier,
    DefaultVerifier,
    DesktopVerifier,
    TaskVerifier,
    TerminalVerifier,
    UrlMatchVerifier,
    VerificationResult,
    WindowsAutomationVerifier,
    normalize_verification,
    register_verifier,
    verifier_for,
)

__all__ = [
    "AtlasCore",
    "TaskOptions",
    "TaskResult",
    "TaskStatus",
    "VerificationStatus",
    "ApprovalPolicy",
    "ApprovalHandler",
    "TaskVerifier",
    "DefaultVerifier",
    "UrlMatchVerifier",
    "WindowsAutomationVerifier",
    "BrowserVerifier",
    "TerminalVerifier",
    "DesktopVerifier",
    "CallbackVerifier",
    "VerificationResult",
    "normalize_verification",
    "register_verifier",
    "verifier_for",
]
