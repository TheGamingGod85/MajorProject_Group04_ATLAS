"""settings_store.py — UI-editable application settings.

Everything configurable through `.env` can also be changed from the app's
Settings page. Values edited in the UI are written to
`config/settings-<user_id>.json` (one file per signed-in user;
`config/settings.json` is the pre-login/default file) and applied on top of
`.env`:

    DEFAULTS  <  .env  <  settings saved from the UI

The user's `.env` is never rewritten. Saved secrets are injected into
`os.environ` so the modules that read them directly (Browserbase) keep
working, and are never returned to the renderer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .db.config import config_dir

# Editable, non-secret settings and the type each one is coerced to.
PERSISTED: dict[str, type] = {
    "planner_provider": str,
    "executor_provider": str,
    "model": str,
    "executor_model": str,
    "custom_endpoint_url": str,
    "keep_alive": str,
    "env": str,
    "initial_url": str,
    "profile_path": str,
    "browserbase_project_id": str,
    "max_iterations": int,
    "headless": bool,
    "highlight_mouse": bool,
    "sandbox_mount": str,
    "browser_vision_mode": str,
    "windows_automation_enabled": bool,
    "windows_vision_permission": str,
    "windows_capture_scope": str,
    "allow_local_shell": bool,
    "bypass_permissions": bool,
    "voice_provider": str,
    "nvidia_voice_model": str,
}

# Write-only: stored, applied, never sent to the UI.
SECRETS: tuple[str, ...] = ("browserbase_api_key", "nvidia_api_key")

# Settings that only take effect on a fresh session (models + browser).
SESSION_SCOPED: tuple[str, ...] = (
    "planner_provider",
    "executor_provider",
    "model",
    "executor_model",
    "custom_endpoint_url",
    "env",
    "initial_url",
    "profile_path",
    "headless",
    "highlight_mouse",
    "browserbase_api_key",
    "browserbase_project_id",
    "browser_vision_mode",
    "windows_automation_enabled",
    "windows_capture_scope",
    "allow_local_shell",
)

ENV_KEYS: dict[str, str] = {
    "planner_provider": "PLANNER_PROVIDER",
    "executor_provider": "EXECUTOR_PROVIDER",
    "model": "OLLAMA_MODEL",
    "executor_model": "OLLAMA_EXECUTOR_MODEL",
    "custom_endpoint_url": "CUSTOM_ENDPOINT_URL",
    "keep_alive": "OLLAMA_KEEP_ALIVE",
    "env": "BROWSER_ENV",
    "initial_url": "INITIAL_URL",
    "profile_path": "CHROME_PROFILE_PATH",
    "browserbase_api_key": "BROWSERBASE_API_KEY",
    "browserbase_project_id": "BROWSERBASE_PROJECT_ID",
    "max_iterations": "MAX_ITERATIONS",
    "headless": "PLAYWRIGHT_HEADLESS",
    "highlight_mouse": "HIGHLIGHT_MOUSE",
    "sandbox_mount": "ATLAS_SANDBOX_MOUNT",
    "browser_vision_mode": "BROWSER_VISION_MODE",
    "windows_automation_enabled": "WINDOWS_AUTOMATION_ENABLED",
    "windows_vision_permission": "WINDOWS_VISION_PERMISSION",
    "windows_capture_scope": "WINDOWS_CAPTURE_SCOPE",
    "allow_local_shell": "ATLAS_ALLOW_LOCAL_SHELL",
    "voice_provider": "VOICE_PROVIDER",
    "nvidia_voice_model": "NVIDIA_VOICE_MODEL",
    "nvidia_api_key": "NVIDIA_API_KEY",
}

VALID_ENVIRONMENTS = ("playwright", "edge", "browserbase")
VALID_PROVIDERS = ("openrouter", "ollama", "nvidia", "custom")
VALID_BROWSER_VISION_MODES = ("tree_first", "tree_ask", "always")
VALID_VISION_PERMISSIONS = ("ask", "always", "never")
VALID_CAPTURE_SCOPES = ("window", "desktop")
VALID_VOICE_PROVIDERS = ("local", "nvidia", "off")


def settings_path(user_id: int | None = None) -> Path:
    """Where a user's settings live. `None` is the pre-login/default file."""
    name = "settings.json" if user_id is None else f"settings-{int(user_id)}.json"
    return config_dir() / name


# ---------------------------------------------------------------------------
# Coercion
# ---------------------------------------------------------------------------


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def coerce(key: str, value: Any) -> Any:
    """Convert a UI value to the stored type. Raises ValueError if invalid."""
    kind = PERSISTED.get(key)
    if kind is bool:
        return _as_bool(value)
    if kind is int:
        number = int(str(value).strip())
        if number < 1:
            raise ValueError(f"{key} must be 1 or more")
        return number
    if key == "env":
        choice = str(value).strip().lower()
        if choice not in VALID_ENVIRONMENTS:
            raise ValueError(
                f"environment must be one of {', '.join(VALID_ENVIRONMENTS)}"
            )
        return choice
    if key in ("planner_provider", "executor_provider"):
        choice = str(value).strip().lower()
        if choice not in VALID_PROVIDERS:
            raise ValueError(
                f"{key} must be one of {', '.join(VALID_PROVIDERS)}"
            )
        return choice
    if key == "browser_vision_mode":
        choice = str(value).strip().lower()
        if choice not in VALID_BROWSER_VISION_MODES:
            raise ValueError(
                f"browser_vision_mode must be one of {', '.join(VALID_BROWSER_VISION_MODES)}"
            )
        return choice
    if key == "windows_vision_permission":
        choice = str(value).strip().lower()
        if choice not in VALID_VISION_PERMISSIONS:
            raise ValueError(
                f"windows_vision_permission must be one of {', '.join(VALID_VISION_PERMISSIONS)}"
            )
        return choice
    if key == "windows_capture_scope":
        choice = str(value).strip().lower()
        if choice not in VALID_CAPTURE_SCOPES:
            raise ValueError(
                f"windows_capture_scope must be one of {', '.join(VALID_CAPTURE_SCOPES)}"
            )
        return choice
    if key == "voice_provider":
        choice = str(value).strip().lower() or "local"
        if choice not in VALID_VOICE_PROVIDERS:
            raise ValueError(
                f"voice provider must be one of {', '.join(VALID_VOICE_PROVIDERS)}"
            )
        return choice
    text = str(value).strip()
    if key in ("model", "executor_model", "initial_url", "keep_alive") and not text:
        raise ValueError(f"{key} cannot be empty")
    return text


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------


def load_saved(user_id: int | None = None) -> dict:
    """Raw saved settings, secrets included. Unreadable file → empty."""
    try:
        raw = json.loads(settings_path(user_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def saved_overrides(user_id: int | None = None) -> dict:
    """Saved settings coerced to their stored types (bad values dropped)."""
    out: dict[str, Any] = {}
    for key, raw in load_saved(user_id).items():
        if key not in PERSISTED and key not in SECRETS:
            continue
        try:
            out[key] = coerce(key, raw) if key in PERSISTED else str(raw)
        except (ValueError, TypeError):
            continue
    return out


def claim_legacy_settings(user_id: int | None) -> None:
    """The first real user inherits the pre-isolation settings, once.

    The global file is moved (not copied), so the next user to sign in starts
    from defaults instead of inheriting someone else's keys.
    """
    if user_id is None:
        return
    legacy = settings_path()
    target = settings_path(user_id)
    if target.exists() or not legacy.exists():
        return
    try:
        legacy.replace(target)
    except OSError:
        pass


def save_patch(patch: dict, user_id: int | None = None) -> dict:
    """Validate and merge a UI patch into this user's settings. Returns the state."""
    if not isinstance(patch, dict):
        raise ValueError("patch must be an object")
    merged = load_saved(user_id)
    for key, value in patch.items():
        if key in SECRETS:
            text = str(value).strip()
            if not text:
                continue  # blank means "leave the stored secret alone"
            merged[key] = text
        elif key in PERSISTED:
            merged[key] = coerce(key, value)  # raises ValueError on bad input
        # unknown keys are ignored
    path = settings_path(user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return merged


# `.env` value of each secret env var, captured before any user's secret is
# exported, so switching users can restore it instead of leaking the last key.
_BASE_SECRET_ENV: dict[str, str | None] = {}


def export_secrets(user_id: int | None = None) -> None:
    """Put this user's saved secrets into os.environ (never another user's)."""
    saved = load_saved(user_id)
    for key in SECRETS:
        env_key = ENV_KEYS[key]
        if env_key not in _BASE_SECRET_ENV:
            _BASE_SECRET_ENV[env_key] = os.environ.get(env_key)
        value = saved.get(key)
        if value:
            os.environ[env_key] = str(value)
        elif _BASE_SECRET_ENV[env_key] is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = _BASE_SECRET_ENV[env_key]


def apply_saved(settings: dict, user_id: int | None = None) -> dict:
    """Apply saved settings over the .env-derived dict, in place."""
    for key, value in saved_overrides(user_id).items():
        settings[key] = value
    return settings


def session_scoped_changed(patch: dict) -> bool:
    """True when a patch touches anything a live session already built."""
    return any(key in SESSION_SCOPED for key in patch)


def public_settings(
    settings: dict, user_id: int | None = None
) -> tuple[dict, dict]:
    """What the renderer may see: (settings, {secret_name: is_set})."""
    return (
        {key: settings.get(key) for key in PERSISTED},
        {key: bool(load_saved(user_id).get(key)) for key in SECRETS},
    )
