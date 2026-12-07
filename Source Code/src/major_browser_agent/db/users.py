"""users.py — user management with password authentication.

Passwords are stored as salted scrypt hashes (`scrypt$n$r$p$salt$hash`).
Rows written before hashing existed hold base64 text; a successful login
upgrades them in place, so no migration script is needed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from pathlib import Path
from typing import Callable, Optional

from .config import DbConfig, config_dir, load_config
from .records import _query

_SELECT = "SELECT user_id, name, email, created_at FROM users ORDER BY name"

# ~16 MiB of memory per hash: expensive for an attacker, instant for a login.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1
_SCRYPT_PREFIX = "scrypt$"


def _row(raw) -> dict:
    return {
        "user_id": raw[0],
        "name": raw[1] or "",
        "email": raw[2] or "",
        "created_at": str(raw[3] or ""),
    }


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=32,
    )
    return (
        f"{_SCRYPT_PREFIX}{_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}$"
        f"{salt.hex()}${digest.hex()}"
    )


def _verify_password(stored: str, password: str) -> bool:
    """Constant-time check; also accepts legacy base64 rows."""
    if not stored:
        return True
    if stored.startswith(_SCRYPT_PREFIX):
        try:
            _, n, r, p, salt_hex, digest_hex = stored.split("$")
            expected = bytes.fromhex(digest_hex)
            actual = hashlib.scrypt(
                password.encode("utf-8"),
                salt=bytes.fromhex(salt_hex),
                n=int(n),
                r=int(r),
                p=int(p),
                dklen=len(expected),
            )
            return hmac.compare_digest(actual, expected)
        except Exception:
            return False
    try:
        return hmac.compare_digest(
            base64.b64decode(stored.encode("utf-8")), password.encode("utf-8")
        )
    except Exception:
        return False


def _needs_rehash(stored: str) -> bool:
    """A legacy base64 row is upgraded on the next successful login."""
    return bool(stored) and not stored.startswith(_SCRYPT_PREFIX)


def list_users(connect: Optional[Callable] = None) -> list[dict]:
    cfg = load_config()
    if cfg is None:
        return []

    def read(conn):
        with conn.cursor() as cur:
            cur.execute(_SELECT)
            return [_row(r) for r in cur.fetchall()]

    return _query(cfg, read, connect) or []


def ensure_user(
    name: str, email: str = "", password: str = "", connect: Optional[Callable] = None
) -> Optional[dict]:
    """Return the user with this name, creating it on first use if no password required."""
    clean = name.strip()
    if not clean:
        return None
    cfg = load_config()
    if cfg is None:
        return None

    def write(conn):
        with conn.cursor() as cur:
            try:
                cur.execute(
                    "SELECT user_id, name, email, created_at, password_hash FROM users "
                    "WHERE lower(name) = lower(%s)",
                    (clean,),
                )
                found = cur.fetchone()
                if found:
                    stored_pwd = found[4] or ""
                    if stored_pwd:
                        if not password or not _verify_password(stored_pwd, password):
                            return None
                        if _needs_rehash(stored_pwd):
                            cur.execute(
                                "UPDATE users SET password_hash = %s WHERE user_id = %s",
                                (_hash_password(password), found[0]),
                            )
                    return _row(found)
                pwd_hash = _hash_password(password) if password else None
                try:
                    cur.execute(
                        "INSERT INTO users (name, email, password_hash) VALUES (%s, %s, %s) "
                        "RETURNING user_id, name, email, created_at",
                        (clean[:100], email[:150], pwd_hash),
                    )
                except Exception:
                    cur.execute(
                        "INSERT INTO users (name, email) VALUES (%s, %s) "
                        "RETURNING user_id, name, email, created_at",
                        (clean[:100], email[:150]),
                    )
                return _row(cur.fetchone())
            except Exception:
                # Pre-migration databases have no password_hash column. Never
                # answer a password login from that fallback: unverifiable means
                # denied, not "let them in".
                if password:
                    return None
                cur.execute(
                    "SELECT user_id, name, email, created_at FROM users "
                    "WHERE lower(name) = lower(%s)",
                    (clean,),
                )
                found = cur.fetchone()
                if found:
                    return _row(found)
                cur.execute(
                    "INSERT INTO users (name, email) VALUES (%s, %s) "
                    "RETURNING user_id, name, email, created_at",
                    (clean[:100], email[:150]),
                )
                return _row(cur.fetchone())

    return _query(cfg, write, connect)


def authenticate_user(
    name: str, password: str = "", connect: Optional[Callable] = None
) -> Optional[dict]:
    """Authenticate user with username and password."""
    clean = name.strip()
    if not clean:
        return None
    cfg = load_config()
    if cfg is None:
        return None

    def read(conn):
        with conn.cursor() as cur:
            try:
                cur.execute(
                    "SELECT user_id, name, email, created_at, password_hash FROM users "
                    "WHERE lower(name) = lower(%s)",
                    (clean,),
                )
                found = cur.fetchone()
                if not found:
                    return None
                stored_pwd = found[4] or ""
                if stored_pwd:
                    if not _verify_password(stored_pwd, password):
                        return None
                    if _needs_rehash(stored_pwd):
                        cur.execute(
                            "UPDATE users SET password_hash = %s WHERE user_id = %s",
                            (_hash_password(password), found[0]),
                        )
                return _row(found)
            except Exception:
                # Same rule as ensure_user: if the hash cannot be read, the
                # password cannot be checked, so deny rather than skip the check.
                return None

    return _query(cfg, read, connect)


def _session_path() -> Path:
    return config_dir() / "session.json"


def remember_user(user_id: Optional[int]) -> None:
    """Record who signed in on this machine, or forget on logout.

    A convenience, not authentication: it only decides which user the login
    screen starts with, and `current_user` still checks that the id exists.
    """
    path = _session_path()
    try:
        if user_id is None:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"user_id": int(user_id)}), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
    except (OSError, TypeError, ValueError):
        pass


def _remembered_user_id() -> Optional[int]:
    try:
        raw = json.loads(_session_path().read_text(encoding="utf-8"))
        return int(raw["user_id"])
    except (OSError, ValueError, TypeError, KeyError):
        return None


def current_user(connect: Optional[Callable] = None) -> Optional[dict]:
    """Who this machine last signed in as, else the only user.

    The session file is per-machine, so a shared database no longer makes the
    last person to run a task anywhere the default user here. A remembered id
    that no longer exists is ignored. Returns None when several users exist and
    this machine has no valid session: then the app must ask.
    """
    users = list_users(connect)
    if not users:
        return None
    remembered = _remembered_user_id()
    if remembered is not None:
        for user in users:
            if user["user_id"] == remembered:
                return user
    return users[0] if len(users) == 1 else None
