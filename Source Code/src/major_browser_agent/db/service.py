"""service.py — PostgreSQL connection testing and schema initialization.

Every operation opens its own short-lived connection and closes it again:

    ponytail: no long-lived connection — psycopg connections are not safe to
    share across the bridge's stdin and worker threads, and nothing in the
    current scope needs a session. Hold one connection when task logging
    starts needing transactions.

The password never appears in any message this module returns: driver errors
are translated into user-friendly text and scrubbed of the password as a
belt-and-braces measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .config import DbConfig, load_config, save_config
from .schema import REQUIRED_TABLES, SCHEMA_SQL, _LIST_TABLES_SQL

try:  # optional so the app still starts (with a clear message) if it's missing
    import psycopg
except ImportError:  # pragma: no cover - exercised only without the driver
    psycopg = None

ConnectFn = Callable[..., object]

STATE_CONNECTED = "connected"
STATE_UNCONFIGURED = "unconfigured"
STATE_ERROR = "error"


@dataclass
class DbResult:
    """Outcome of one database operation. Never carries the password."""

    ok: bool
    message: str
    state: str = STATE_ERROR


def _default_connect(**kwargs) -> object:
    if psycopg is None:
        raise RuntimeError("The PostgreSQL driver is not installed. Run: uv sync")
    return psycopg.connect(**kwargs)


def schema_sql() -> str:
    """The full CREATE TABLE script (also what the UI copies)."""
    return SCHEMA_SQL


def required_tables() -> tuple[str, ...]:
    return REQUIRED_TABLES


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def friendly_error(exc: Exception, cfg: DbConfig) -> str:
    """Turn a driver exception into something a user can act on."""
    text = str(exc).strip() or type(exc).__name__
    if cfg.password:  # never let a password reach the UI, even by accident
        text = text.replace(cfg.password, "***")
    low = text.lower()

    if "authentication failed" in low:
        return (
            f"Authentication failed for user '{cfg.username}'. "
            "Check the username and password."
        )
    if "does not exist" in low and ("database" in low or cfg.database.lower() in low):
        return (
            f"Database '{cfg.database}' does not exist on {cfg.host}:{cfg.port}. "
            "Create it, or use Copy SQL Schema to get the script."
        )
    if any(
        marker in low
        for marker in (
            "could not connect",
            "connection refused",
            "connection timed out",
            "timed out",
            "no route to host",
            "name or service not known",
            "connection reset",
            "eof detected",
        )
    ):
        return (
            f"Cannot reach PostgreSQL at {cfg.host}:{cfg.port}. "
            "Check the host and port, and that the server is running."
        )
    if "permission denied" in low:
        return f"Permission denied on database '{cfg.database}'."
    return text[:300]


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def test_connection(cfg: DbConfig, connect: Optional[ConnectFn] = None) -> DbResult:
    """Can we authenticate and reach the database? Nothing is written."""
    conn = None
    try:
        conn = (connect or _default_connect)(**cfg.dsn_kwargs)
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
    except Exception as exc:
        return DbResult(False, friendly_error(exc, cfg))
    finally:
        if conn is not None:
            _close(conn)
    return DbResult(
        True,
        f"Connected to '{cfg.database}' on {cfg.host}:{cfg.port} as '{cfg.username}'.",
        STATE_CONNECTED,
    )


def ensure_schema(cfg: DbConfig, connect: Optional[ConnectFn] = None) -> DbResult:
    """Create the ATLAS tables when missing; report which ones were created."""
    conn = None
    try:
        conn = (connect or _default_connect)(**cfg.dsn_kwargs)
        with conn.cursor() as cur:
            cur.execute(_LIST_TABLES_SQL)
            present = {str(row[0]).lower() for row in cur.fetchall()}
            missing = [t for t in REQUIRED_TABLES if t not in present]
            if missing:
                cur.execute(SCHEMA_SQL)
                conn.commit()
            # Migrations for existing DBs
            try:
                cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash TEXT")
                cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS email VARCHAR(150)")
                cur.execute("ALTER TABLE tasks ADD COLUMN IF NOT EXISTS chat_id INTEGER")
                cur.execute(
                    "ALTER TABLE task_results ADD COLUMN IF NOT EXISTS verification_details TEXT"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS tasks_chat_id_idx ON tasks (chat_id)"
                )
                conn.commit()
            except Exception:
                pass
    except Exception as exc:
        return DbResult(False, friendly_error(exc, cfg))
    finally:
        if conn is not None:
            _close(conn)

    if missing:
        return DbResult(
            True,
            "Created missing table(s): " + ", ".join(missing) + ".",
            STATE_CONNECTED,
        )
    return DbResult(True, "All ATLAS tables already exist.", STATE_CONNECTED)


def connect_and_prepare(cfg: DbConfig, connect: Optional[ConnectFn] = None) -> DbResult:
    """Connect, verify accessibility, then make sure the schema exists."""
    result = test_connection(cfg, connect)
    if not result.ok:
        return result
    return ensure_schema(cfg, connect)


def configure(cfg: DbConfig, connect: Optional[ConnectFn] = None) -> DbResult:
    """Connect + prepare the schema, and save the settings only if that worked.

    Changing the connection never touches the previous database: no DROP, no
    writes — only CREATE TABLE IF NOT EXISTS against the new one.
    """
    result = connect_and_prepare(cfg, connect)
    if not result.ok:
        return result
    try:
        save_config(cfg)
    except OSError as exc:
        return DbResult(
            False, f"Connected, but could not save the settings: {exc}", STATE_ERROR
        )
    return result


def startup_status(
    connect: Optional[ConnectFn] = None,
) -> tuple[str, str, Optional[dict]]:
    """State to report when the app launches: (state, message, public config).

    Never called with credentials from the UI — it reads the saved settings.
    """
    cfg = load_config()
    if cfg is None:
        return STATE_UNCONFIGURED, "No database configured yet.", None
    result = connect_and_prepare(cfg, connect)
    if not result.ok:
        return STATE_ERROR, result.message, cfg.public_dict()
    return STATE_CONNECTED, result.message, cfg.public_dict()


def _close(conn: object) -> None:
    try:
        conn.close()
    except Exception:
        pass
