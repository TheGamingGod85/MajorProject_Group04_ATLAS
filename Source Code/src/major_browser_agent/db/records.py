"""records.py — runtime writes into the ATLAS tables.

One `tasks` row per task, one `execution_logs` row per agent action, one
`task_results` row per completion. Persistence must never break a running task,
so every failure is reported once on stderr and then recording stops.

    ponytail: one short-lived connection per call, like service.py, and
    recording disables itself after the first failure. A pooled connection that
    retries is worth it once approvals and verification also write here.
"""

from __future__ import annotations

import sys
from typing import Callable, Optional

from .config import DbConfig, load_config

RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
STOPPED = "stopped"


def _query(
    cfg: DbConfig, work: Callable[[object], object], connect: Optional[Callable] = None
):
    """One short-lived connection, one call, never raises. None on failure."""
    conn = None
    try:
        if connect is not None:
            conn = connect(**cfg.dsn_kwargs)
            with conn:
                return work(conn)
        import psycopg

        with psycopg.connect(**cfg.dsn_kwargs) as conn:
            return work(conn)
    except Exception as exc:
        print(f"[db] {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def agent_type_of(activity: object) -> str:
    """`execution_logs.agent_type` from an activity line's own prefix."""
    text = str(activity)
    if text.startswith("Browser-Executor"):
        return "executor"
    if text.startswith("Windows-Automation"):
        return "windows_automation"
    if text.startswith(("Planner", "Plan ")):
        return "planner"
    return "agent"


class Recorder:
    """Best-effort writer. Every method returns None when nothing was recorded."""

    def __init__(
        self, cfg: Optional[DbConfig] = None, connect: Optional[Callable] = None
    ):
        self._cfg = cfg if cfg is not None else load_config()
        self._connect = connect
        self._stopped = False

    @property
    def enabled(self) -> bool:
        return self._cfg is not None and not self._stopped

    def _run(self, write: Callable[[object], object]):
        if not self.enabled:
            return None
        conn = None
        try:
            if self._connect is not None:
                conn = self._connect(**self._cfg.dsn_kwargs)
                with conn:
                    return write(conn)
            import psycopg

            with psycopg.connect(**self._cfg.dsn_kwargs) as conn:
                return write(conn)
        except Exception as exc:
            # A task must never die because the database did.
            self._stopped = True
            print(
                f"[db] task recording disabled: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # -- tasks ---------------------------------------------------------------

    def start_task(
        self,
        description: str,
        input_method: str = "text",
        agent: str = "browser",
        user_id: Optional[int] = None,
        chat_id: Optional[int] = None,
    ) -> Optional[int]:
        def write(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO tasks "
                    "(user_id, chat_id, task_description, input_method, selected_agent, status) "
                    "VALUES (%s, %s, %s, %s, %s, %s) RETURNING task_id",
                    (
                        user_id,
                        chat_id,
                        description[:4000],
                        input_method,
                        agent,
                        RUNNING,
                    ),
                )
                row = cur.fetchone()
                task_id = row[0] if row else None
                # The first task of a chat becomes the chat id, so a conversation
                # keeps one stable id without a separate chats table.
                if task_id is not None and chat_id is None:
                    cur.execute(
                        "UPDATE tasks SET chat_id = task_id WHERE task_id = %s",
                        (task_id,),
                    )
                return task_id

        return self._run(write)

    def finish_task(self, task_id: Optional[int], status: str, summary: str) -> None:
        if task_id is None:
            return

        def write(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE tasks SET status = %s, completed_at = CURRENT_TIMESTAMP "
                    "WHERE task_id = %s",
                    (status, task_id),
                )
                cur.execute(
                    "INSERT INTO task_results (task_id, result_status, result_summary) "
                    "VALUES (%s, %s, %s) "
                    "ON CONFLICT (task_id) DO UPDATE SET result_status = EXCLUDED.result_status, "
                    "result_summary = EXCLUDED.result_summary, completed_at = CURRENT_TIMESTAMP",
                    (task_id, status, summary[:8000]),
                )

        self._run(write)

    def record_verification(
        self, task_id: Optional[int], status: str, details: str = ""
    ) -> None:
        """Store an independent verdict next to the result row. None if absent."""
        if task_id is None:
            return

        def write(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE task_results SET verification_status = %s, "
                    "verification_details = %s WHERE task_id = %s",
                    (status, (details or "")[:8000], task_id),
                )

        self._run(write)

    # -- execution logs ------------------------------------------------------

    def log_action(
        self,
        task_id: Optional[int],
        action: str,
        agent_type: str = "agent",
        status: str = COMPLETED,
        error: Optional[str] = None,
    ) -> None:
        if task_id is None:
            return

        def write(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO execution_logs "
                    "(task_id, agent_type, action, execution_status, error_message) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (task_id, agent_type, action[:4000], status, error),
                )

        self._run(write)

    # -- approvals -----------------------------------------------------------

    def log_approval(
        self,
        task_id: Optional[int],
        action: str,
        approval_status: str,
    ) -> None:
        """Record one permission decision (approved / denied / timeout)."""
        if task_id is None:
            return

        def write(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO approvals "
                    "(task_id, requested_action, approval_status, responded_at) "
                    "VALUES (%s, %s, %s, CURRENT_TIMESTAMP)",
                    (task_id, action[:4000], approval_status),
                )

        self._run(write)


# ---------------------------------------------------------------------------
# Reading history back
# ---------------------------------------------------------------------------

_HISTORY_SQL = (
    "SELECT g.chat_id, g.last_id, f.task_description, l.status, g.created_at, "
    "l.completed_at, l.selected_agent, u.name, r.result_status, r.result_summary, "
    "r.verification_status "
    "FROM (SELECT COALESCE(chat_id, task_id) AS chat_id, MIN(task_id) AS first_id, "
    "MAX(task_id) AS last_id, MIN(created_at) AS created_at FROM tasks t "
    "{where}GROUP BY COALESCE(chat_id, task_id)) g "
    "JOIN tasks f ON f.task_id = g.first_id "
    "JOIN tasks l ON l.task_id = g.last_id "
    "LEFT JOIN task_results r ON r.task_id = l.task_id "
    "LEFT JOIN users u ON u.user_id = l.user_id "
    "ORDER BY g.last_id DESC LIMIT %s"
)


def recent_tasks(
    limit: int = 25,
    user_id: Optional[int] = None,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> list:
    """Past chats newest-first, one row per chat. [] on any failure.

    A chat is a conversation: every task created until the user starts a new
    chat shares its `chat_id`. The row carries the first prompt as the title
    and the latest task's status, so a chat never appears twice.
    """
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return []

    def read(conn):
        where = ""
        params: tuple = ()
        if user_id is not None:
            where = "WHERE t.user_id = %s "
            params = (user_id,)
        sql = _HISTORY_SQL.format(where=where)
        with conn.cursor() as cur:
            cur.execute(sql, params + (max(1, min(int(limit), 200)),))
            return [
                {
                    "chat_id": r[0],
                    "task_id": r[1],
                    "description": r[2] or "",
                    "status": r[3] or "",
                    "created_at": str(r[4] or ""),
                    "completed_at": str(r[5] or ""),
                    "agent": r[6] or "",
                    "user_name": r[7] or "",
                    "result_status": r[8] or "",
                    "summary": r[9] or "",
                    "verification_status": r[10] or "",
                }
                for r in cur.fetchall()
            ]

    return _query(cfg, read, connect) or []


def chat_tasks(
    chat_id: int,
    user_id: Optional[int] = None,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> list:
    """Every task in one chat, oldest first, for replaying its conversation."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return []

    def read(conn):
        sql = (
            "SELECT t.task_id, t.task_description, t.status, r.result_summary, "
            "r.verification_status "
            "FROM tasks t "
            "LEFT JOIN task_results r ON r.task_id = t.task_id "
            "WHERE COALESCE(t.chat_id, t.task_id) = %s "
        )
        params: tuple = (int(chat_id),)
        if user_id is not None:
            sql += "AND t.user_id = %s "
            params += (user_id,)
        sql += "ORDER BY t.task_id"
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [
                {
                    "task_id": r[0],
                    "description": r[1] or "",
                    "status": r[2] or "",
                    "summary": r[3] or "",
                    "verification_status": r[4] or "",
                }
                for r in cur.fetchall()
            ]

    return _query(cfg, read, connect) or []


def delete_chat(
    chat_id: int,
    user_id: Optional[int] = None,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> bool:
    """Delete a chat and everything recorded under it. True if a row went."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return False

    def write(conn):
        sql = "DELETE FROM tasks WHERE COALESCE(chat_id, task_id) = %s "
        params: tuple = (int(chat_id),)
        if user_id is not None:
            sql += "AND user_id = %s "
            params += (user_id,)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return bool(cur.rowcount)

    return bool(_query(cfg, write, connect))


# ---------------------------------------------------------------------------
# Schedules (§15)
#
# A schedule row is a description plus the moment it next fires. These functions
# are module-level rather than Recorder methods because a schedule outlives any
# single task — it is created by one chat, fires much later, and is read by a
# different thread.
# ---------------------------------------------------------------------------


def add_schedule(
    description: str,
    next_run_at,
    interval_minutes: int = 0,
    user_id: Optional[int] = None,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> Optional[int]:
    """Insert a schedule. Returns its id, or None if it was not recorded."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None or not description.strip():
        return None

    def write(conn):
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO scheduled_tasks "
                "(user_id, description, interval_minutes, next_run_at) "
                "VALUES (%s, %s, %s, %s) RETURNING schedule_id",
                (user_id, description.strip(), int(interval_minutes), next_run_at),
            )
            row = cur.fetchone()
            return row[0] if row else None

    return _query(cfg, write, connect)


def list_schedules(
    user_id: Optional[int] = None,
    include_disabled: bool = False,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> list:
    """Upcoming schedules, soonest first. [] when there is no database."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return []

    def read(conn):
        sql = (
            "SELECT schedule_id, description, interval_minutes, next_run_at, "
            "last_run_at, last_status, run_count, enabled "
            "FROM scheduled_tasks WHERE TRUE "
        )
        params: tuple = ()
        if not include_disabled:
            sql += "AND enabled "
        if user_id is not None:
            sql += "AND user_id = %s "
            params = (user_id,)
        sql += "ORDER BY next_run_at, schedule_id LIMIT 200"
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [
                {
                    "schedule_id": r[0],
                    "description": r[1] or "",
                    "interval_minutes": r[2],
                    "next_run_at": str(r[3] or ""),
                    "last_run_at": str(r[4] or ""),
                    "last_status": r[5] or "",
                    "run_count": r[6],
                    "enabled": bool(r[7]),
                }
                for r in cur.fetchall()
            ]

    return _query(cfg, read, connect) or []


def cancel_schedule(
    schedule_id: int,
    user_id: Optional[int] = None,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> bool:
    """Disable a schedule. It stays as a record; it just stops firing."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return False

    def write(conn):
        sql = "UPDATE scheduled_tasks SET enabled = FALSE WHERE schedule_id = %s "
        params: tuple = (int(schedule_id),)
        if user_id is not None:
            sql += "AND user_id = %s "
            params += (user_id,)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return bool(cur.rowcount)

    return bool(_query(cfg, write, connect))


def claim_unowned_schedules(
    user_id: int,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> int:
    """Hand pre-isolation schedules (user_id NULL) to the first user who logs in.

    shortsch: schedules created before per-user isolation have no owner, and
    nobody else can see them; the first login claims them.
    """
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return 0

    def write(conn):
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE scheduled_tasks SET user_id = %s WHERE user_id IS NULL",
                (int(user_id),),
            )
            return cur.rowcount or 0

    return int(_query(cfg, write, connect) or 0)


def due_schedules(
    now,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> list:
    """Enabled schedules whose next_run_at has arrived, soonest first."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return []

    def read(conn):
        with conn.cursor() as cur:
            cur.execute(
                "SELECT schedule_id, user_id, description, interval_minutes, next_run_at "
                "FROM scheduled_tasks "
                "WHERE enabled AND next_run_at <= %s "
                "ORDER BY next_run_at, schedule_id LIMIT 20",
                (now,),
            )
            return [
                {
                    "schedule_id": r[0],
                    "user_id": r[1],
                    "description": r[2] or "",
                    "interval_minutes": r[3] or 0,
                    "next_run_at": r[4],
                }
                for r in cur.fetchall()
            ]

    return _query(cfg, read, connect) or []


def mark_schedule_ran(
    schedule_id: int,
    last_run_at,
    next_run_at=None,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> None:
    """Record a fire: bump the counter, then advance or disable.

    `next_run_at` is passed in rather than computed in SQL on purpose. Two
    reasons: the arithmetic stays in `scheduler.py` where it is ordinary Python
    and testable without a database, and the statement stays portable instead of
    leaning on PostgreSQL's `::interval`. A one-shot gets `None` and is disabled
    rather than deleted, so the row still records what was asked for.
    """
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return

    def write(conn):
        with conn.cursor() as cur:
            if next_run_at is None:
                cur.execute(
                    "UPDATE scheduled_tasks SET last_run_at = %s, "
                    "last_status = 'ran', run_count = run_count + 1, "
                    "enabled = FALSE WHERE schedule_id = %s",
                    (last_run_at, int(schedule_id)),
                )
            else:
                cur.execute(
                    "UPDATE scheduled_tasks SET last_run_at = %s, "
                    "last_status = 'ran', run_count = run_count + 1, "
                    "next_run_at = %s WHERE schedule_id = %s",
                    (last_run_at, next_run_at, int(schedule_id)),
                )

    _query(cfg, write, connect)


def task_logs(
    task_id: int,
    limit: int = 200,
    cfg: Optional[DbConfig] = None,
    connect: Optional[Callable] = None,
) -> list:
    """Persisted execution log for one task, oldest first. [] on any failure."""
    cfg = cfg if cfg is not None else load_config()
    if cfg is None:
        return []

    def read(conn):
        with conn.cursor() as cur:
            cur.execute(
                "SELECT agent_type, action, execution_status, error_message, "
                '"timestamp" FROM execution_logs WHERE task_id = %s '
                "ORDER BY log_id LIMIT %s",
                (task_id, max(1, min(int(limit), 1000))),
            )
            return [
                {
                    "agent": r[0] or "",
                    "action": r[1] or "",
                    "status": r[2] or "",
                    "error": r[3] or "",
                    "timestamp": str(r[4] or ""),
                }
                for r in cur.fetchall()
            ]

    return _query(cfg, read, connect) or []
