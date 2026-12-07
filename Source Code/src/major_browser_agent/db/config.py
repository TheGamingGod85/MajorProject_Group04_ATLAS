"""config.py — local persistence of the PostgreSQL connection settings.

The settings file lives outside the source tree (`config/database.json`
relative to the process working directory — the repo root in development,
Electron's per-user data dir when packaged) and is git-ignored.

The password is stored here and nowhere else. It is excluded from every
dict that leaves this module (public_dict) and masked in reprs so it can
never land in a traceback, log line, or bridge event.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 5432
DEFAULT_DATABASE = "atlas"
DEFAULT_USERNAME = "postgres"


def config_dir() -> Path:
    """Directory holding local ATLAS settings (override with ATLAS_CONFIG_DIR)."""
    return Path(os.environ.get("ATLAS_CONFIG_DIR") or "config")


def config_path() -> Path:
    return config_dir() / "database.json"


@dataclass
class DbConfig:
    """Connection settings for one PostgreSQL database."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    database: str = DEFAULT_DATABASE
    username: str = DEFAULT_USERNAME
    password: str = field(default="", repr=False)

    @property
    def dsn_kwargs(self) -> dict:
        """Keyword arguments for psycopg.connect()."""
        return {
            "host": self.host,
            "port": int(self.port),
            "dbname": self.database,
            "user": self.username,
            "password": self.password,
            "connect_timeout": 10,
        }

    def public_dict(self) -> dict:
        """Everything except the password — the only shape the UI may see."""
        data = asdict(self)
        data.pop("password", None)
        return data


def load_config() -> DbConfig | None:
    """Saved settings, or None when nothing usable is stored."""
    try:
        raw = json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        port = int(raw.get("port", DEFAULT_PORT))
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    return DbConfig(
        host=str(raw.get("host") or DEFAULT_HOST),
        port=port,
        database=str(raw.get("database") or DEFAULT_DATABASE),
        username=str(raw.get("username") or DEFAULT_USERNAME),
        password=str(raw.get("password") or ""),
    )


def save_config(cfg: DbConfig) -> Path:
    """Write the settings locally, readable by this user only."""
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    payload["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)  # no-op on Windows, correct on POSIX
    except OSError:
        pass
    return path


def clear_config() -> None:
    """Forget the saved settings (the database itself is untouched)."""
    try:
        config_path().unlink()
    except OSError:
        pass
