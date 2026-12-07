"""scheduler.py — §15, running a task when the user asked for later.

The whole feature is one idea: **a scheduled task is just a task description
that arrives on the task queue at a later moment.** Everything downstream is
already built. Pushing a description onto the bridge's queue runs the same
Planner, the same Browser/OS Executors, the same approval gate, and the same
`Recorder`, so a scheduled run gets a `tasks` row, its `execution_logs`, its
`task_results`, and its place in the History dialog for free. That is why there
is no execution machinery in this file — only a clock and a queue.

Recurrence is an interval in minutes, so "every 30 minutes", "hourly", "daily"
and "weekly" are the same arithmetic and cannot drift apart.

    ponytail: no cron. `when` takes "HH:MM", an ISO datetime, or a relative
    "+30m"/"+2h", which covers everything a chat user actually asks for.
    Add cron only if someone actually asks for "weekdays except holidays" —
    crontab(5) parsing and its five-field edge cases are a project of their own.

Times are naive local time, matching the `TIMESTAMP` columns used everywhere
else in this schema. A schedule does not survive the machine changing timezone.
"""

from __future__ import annotations

import re
import sys
import threading
from datetime import datetime, timedelta
from typing import Callable, Optional

from .db import records

#: How often the loop looks for work. A schedule can fire at any second, but a
#: 30s poll makes a scheduled task start within half a minute of its time,
#: which is well inside what "at 8am" means to a person.
POLL_SECONDS = 30

_RELATIVE = re.compile(r"^\+\s*(\d+)\s*([mhd])$", re.IGNORECASE)
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$")

_UNIT_MINUTES = {"m": 1, "h": 60, "d": 1440}


class ScheduleError(ValueError):
    """The `when` string could not be understood. The message is user-facing."""


def compute_first_run(
    when: str = "", interval_minutes: int = 0, now: Optional[datetime] = None
) -> datetime:
    """When a newly created schedule should first fire.

    `when` accepts:
      ""                      -> one interval from now (recurring only)
      "+30m" / "+2h" / "+1d" -> that far from now
      "08:00"                 -> today at 08:00, or tomorrow if that has passed
      "2026-10-07T08:00"      -> exactly then

    An empty `when` on a one-shot is a mistake worth naming rather than
    defaulting, since "run this once, sometime" is not a schedule.
    """
    now = now or datetime.now()
    interval = max(0, int(interval_minutes or 0))
    text = (when or "").strip()

    if not text:
        if interval > 0:
            return now + timedelta(minutes=interval)
        raise ScheduleError(
            "A one-time schedule needs a time: '08:00', '+30m', or "
            "'2026-10-07T08:00'."
        )

    m = _RELATIVE.match(text)
    if m:
        return now + timedelta(
            minutes=int(m.group(1)) * _UNIT_MINUTES[m.group(2).lower()]
        )

    m = _CLOCK.match(text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ScheduleError(f"'{text}' is not a time of day.")
        today = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if today > now:
            return today
        # Already gone today. A one-shot rolls to tomorrow; a recurring job goes
        # to the next occurrence on its own interval. `advance_past` is what
        # guarantees the result is actually in the future — plain
        # `today + interval` would hand back a time that has already passed for
        # anything under a day, creating the schedule already overdue.
        return (
            advance_past(today, interval, now)
            if interval
            else today + timedelta(days=1)
        )

    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ScheduleError(
            f"Could not read '{text}' as a time. Use '08:00', '+30m', "
            "'+2h', or '2026-10-07T08:00'."
        ) from exc
    return parsed


def advance_past(due: datetime, interval_minutes: int, now: datetime) -> datetime:
    """The next fire strictly after `now`, given the last one was `due`.

    Without this, a daily schedule left due for three days while the app was
    closed would fire on every poll until it caught up — three identical
    "good morning" runs in as many seconds. Skipping the missed occurrences is
    what a user means by "every morning": one run, not a backlog.
    """
    step = timedelta(minutes=max(1, int(interval_minutes)))
    if due > now:
        return due
    missed = int((now - due).total_seconds() // step.total_seconds()) + 1
    return due + step * missed


def cadence_text(interval_minutes: int) -> str:
    """'every 30 minutes' — how a repeat interval reads to a person."""
    every = max(0, int(interval_minutes or 0))
    if not every:
        return "once"
    if every % 1440 == 0:
        return f"every {every // 1440} day(s)"
    if every % 60 == 0:
        return f"every {every // 60} hour(s)"
    return f"every {every} minutes"


def describe(row: dict) -> str:
    """One human line for a schedule, used by the planner's list tool."""
    ran = row.get("run_count") or 0
    tail = f", ran {ran}x" if ran else ""
    return (
        f"#{row.get('schedule_id')} "
        f"{cadence_text(row.get('interval_minutes'))} — "
        f"{row.get('description')}{tail}"
    )


class Scheduler:
    """One daemon thread that fires due schedules onto the task queue.

    `run` receives a task description and the id of the user who scheduled it.
    The owner travels with the task on purpose: the bridge keeps a "current
    user" that a schedule must NOT inherit, because it may fire hours later, or
    after a restart, when a different person is signed in.
    """

    def __init__(
        self,
        run: Callable[[str, Optional[int]], None],
        poll_seconds: int = POLL_SECONDS,
        connect: Optional[Callable] = None,
        printer: Callable[[str], None] = lambda m: print(m, file=sys.stderr),
        clock: Optional[Callable[[], datetime]] = None,
    ):
        self._run = run
        self._poll = max(1, int(poll_seconds))
        self._connect = connect
        self._print = printer
        self._clock = clock or datetime.now
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="atlas-scheduler"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        # Check once immediately so a schedule that came due while the app was
        # closed does not wait a full poll interval on the next launch.
        while True:
            try:
                self.fire_due()
            except Exception as exc:  # a bad row must not kill the clock
                self._print(f"[scheduler] {type(exc).__name__}: {exc}")
            if self._stop.wait(self._poll):
                return

    # -- the actual work ----------------------------------------------------

    def fire_due(self, now: Optional[datetime] = None) -> list[str]:
        """Queue every schedule that is due. Returns the descriptions queued.

        The row is advanced (or disabled) *before* the task is queued, so a
        schedule can never be handed to the queue twice if this loop ticks
        again while the task is still running.
        """
        now = now or self._clock()
        due = records.due_schedules(now, connect=self._connect)
        queued: list[str] = []
        for row in due:
            description = (row.get("description") or "").strip()
            interval = int(row.get("interval_minutes") or 0)
            # None means "one-shot, retire it". The row is advanced before the
            # task is queued so a tick that lands while the task is still
            # running cannot hand the same schedule over twice.
            next_at = (
                advance_past(row["next_run_at"], interval, now)
                if interval > 0
                else None
            )
            records.mark_schedule_ran(
                row["schedule_id"], now, next_at, connect=self._connect
            )
            if not description:
                continue
            queued.append(description)
            try:
                self._run(description, row.get("user_id"))
            except Exception as exc:
                self._print(f"[scheduler] could not queue {description!r}: {exc}")
        return queued
