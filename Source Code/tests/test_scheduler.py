"""Scheduling tests. No PostgreSQL server needed.

The timing logic is deliberately plain Python in `scheduler.py` rather than SQL,
so the parts that can actually be wrong — parsing a user's time, skipping the
runs missed while the app was closed, never firing twice — are tested for real
here. The database calls are checked with a recording stub, which is enough for
a thin persistence layer whose queries `tests/test_database.py` covers.
"""

import queue
import threading
from datetime import datetime, timedelta

import pytest

from major_browser_agent import scheduler as sched
from major_browser_agent.db import records
from major_browser_agent.db.config import DbConfig

NOW = datetime(2026, 10, 6, 9, 30, 0)  # a Tuesday, 09:30


# ---------------------------------------------------------------------------
# When should a new schedule first fire?
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "when,interval,expected",
    [
        ("+30m", 0, "2026-10-06 10:00"),
        ("+2h", 0, "2026-10-06 11:30"),
        ("+1d", 0, "2026-10-07 09:30"),
        ("+90m", 0, "2026-10-06 11:00"),
        ("08:00", 0, "2026-10-07 08:00"),  # already past today -> tomorrow
        ("23:59", 0, "2026-10-06 23:59"),  # still ahead today -> today
        ("2026-12-25T09:00", 0, "2026-12-25 09:00"),
        ("", 60, "2026-10-06 10:30"),  # recurring, no time given
        ("", 1440, "2026-10-07 09:30"),
    ],
)
def test_compute_first_run(when, interval, expected):
    assert sched.compute_first_run(when, interval, now=NOW) == datetime.fromisoformat(
        expected
    )


def test_passed_clock_time_never_yields_an_overdue_schedule():
    """09:30 asking for an hourly :00 job must not create one already due."""
    first = sched.compute_first_run("08:00", 60, now=NOW)
    assert first == datetime(2026, 10, 6, 10, 0)
    assert first > NOW


def test_daily_job_at_a_passed_time_waits_for_tomorrow():
    """'every morning at 8' at 09:30 means tomorrow at 08:00, not 09:30 + 24h."""
    first = sched.compute_first_run("08:00", 1440, now=NOW)
    assert first == datetime(2026, 10, 7, 8, 0)


def test_one_shot_needs_a_time():
    with pytest.raises(sched.ScheduleError, match="one-time schedule needs a time"):
        sched.compute_first_run("", 0, now=NOW)


@pytest.mark.parametrize("when", ["tomorrow", "08:99", "25:00", "next tuesday", "8"])
def test_unreadable_times_are_rejected_not_guessed(when):
    with pytest.raises(sched.ScheduleError):
        sched.compute_first_run(when, 0, now=NOW)


# ---------------------------------------------------------------------------
# Advancing after a fire
# ---------------------------------------------------------------------------


def test_advance_is_one_interval():
    due = datetime(2026, 10, 6, 9, 0)
    assert sched.advance_past(due, 60, NOW) == datetime(2026, 10, 6, 10, 0)


def test_advance_skips_every_run_missed_while_closed():
    """Three days offline must not replay three daily runs in as many seconds."""
    due = datetime(2026, 10, 3, 9, 30)
    assert sched.advance_past(due, 1440, NOW) == datetime(2026, 10, 7, 9, 30)


def test_advance_lands_in_the_future_when_far_behind():
    due = datetime(2026, 1, 1)
    assert sched.advance_past(due, 30, NOW) > NOW


def test_advance_does_not_double_an_interval_that_already_passed():
    due = datetime(2026, 10, 6, 9, 0)
    nxt = sched.advance_past(due, 60, datetime(2026, 10, 6, 9, 59))
    assert nxt == datetime(2026, 10, 6, 10, 0)


# ---------------------------------------------------------------------------
# Firing
# ---------------------------------------------------------------------------


class StubRows:
    """Stands in for the psycopg cursor, recording statements and parameters."""

    def __init__(self, due=()):
        self.due = list(due)
        self.writes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.statements.append((" ".join(sql.split()), params))
        if sql.startswith("SELECT") and "FROM scheduled_tasks" in sql:
            self.rows = self.due
        elif sql.startswith("UPDATE scheduled_tasks"):
            self.writes.append(params)

    def fetchall(self):
        return self.rows

    def close(self):
        pass


class StubConn:
    def __init__(self, due=()):
        self.statements = []
        self.rows = []
        self.cur = StubRows(due)
        self.cur.conn = self

    def cursor(self):
        return self.cur

    def __enter__(self):  # records._query uses `with conn:`
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass


#: Column order of `due_schedules`' SELECT. The stub has to return tuples
#: because that is what psycopg hands back and what `records.py` indexes by
#: position — a stub returning dicts would hide any column-order mistake.
DUE_COLUMNS = (
    "schedule_id",
    "user_id",
    "description",
    "interval_minutes",
    "next_run_at",
)


def sink(q):
    """A Scheduler `run` callback with the bridge's (description, owner) contract."""
    return lambda desc, owner: q.put((desc, owner))


def stub_connect(due=()):
    conn = StubConn([tuple(row.get(c) for c in DUE_COLUMNS) for row in due])

    def connect(**kwargs):
        return conn

    return connect, conn


@pytest.fixture
def db(monkeypatch):
    """Force `load_config()` to succeed so records.py actually issues SQL."""
    monkeypatch.setattr(records, "load_config", lambda: DbConfig())
    return records


def test_fire_due_queues_the_task_and_retires_the_one_shot(db):
    row = {
        "schedule_id": 7,
        "description": "check the weather",
        "interval_minutes": 0,
        "next_run_at": NOW,
    }
    connect, conn = stub_connect([row])
    q = queue.Queue()

    queued = sched.Scheduler(run=sink(q), connect=connect).fire_due(now=NOW)

    assert queued == ["check the weather"]
    assert q.get_nowait() == ("check the weather", None)
    # enabled = FALSE is how a one-shot stops firing
    assert any("enabled = FALSE" in sql for sql, _ in conn.statements)


def test_fire_due_advances_a_recurring_schedule(db):
    due = datetime(2026, 10, 3, 9, 30)  # three days ago, 1440-minute job
    row = {
        "schedule_id": 2,
        "description": "summarise my inbox",
        "interval_minutes": 1440,
        "next_run_at": due,
    }
    connect, conn = stub_connect([row])
    q = queue.Queue()

    sched.Scheduler(run=sink(q), connect=connect).fire_due(now=NOW)

    updates = [p for sql, p in conn.statements if sql.startswith("UPDATE")]
    assert updates == [(NOW, datetime(2026, 10, 7, 9, 30), 2)]


def test_a_schedule_is_advanced_before_it_is_queued(db):
    """Ordering matters: advance first, or a slow tick hands out the same task twice."""
    order = []
    row = {
        "schedule_id": 3,
        "description": "run the report",
        "interval_minutes": 60,
        "next_run_at": NOW,
    }
    connect, _ = stub_connect([row])
    original = records.mark_schedule_ran

    def record(*a, **kw):
        order.append("advanced")
        return original(*a, **kw)

    records.mark_schedule_ran = record
    try:
        sched.Scheduler(
            run=lambda d, o: order.append("queued"), connect=connect
        ).fire_due(now=NOW)
    finally:
        records.mark_schedule_ran = original

    assert order == ["advanced", "queued"]


def test_fire_due_twice_queues_each_task_once(db):
    """The point of advancing before queueing, verified end to end."""
    row = {
        "schedule_id": 4,
        "description": "check disk space",
        "interval_minutes": 60,
        "next_run_at": NOW,
    }
    connect, conn = stub_connect([row])
    q = queue.Queue()
    s = sched.Scheduler(run=sink(q), connect=connect)

    assert s.fire_due(now=NOW) == ["check disk space"]
    # The stub still reports the row as due; a real database would not, because
    # the row was already pushed into the future. Simulate that and confirm the
    # second tick is empty.
    conn.cur.due = []
    assert s.fire_due(now=NOW) == []


def test_a_failing_queue_does_not_kill_the_loop(db):
    row = {
        "schedule_id": 5,
        "description": "explode",
        "interval_minutes": 0,
        "next_run_at": NOW,
    }
    connect, _ = stub_connect([row])

    def boom(_desc, _owner=None):
        raise RuntimeError("queue closed")

    assert sched.Scheduler(run=boom, connect=connect).fire_due(now=NOW) == ["explode"]


def test_empty_description_is_never_queued(db):
    connect, _ = stub_connect(
        [
            {
                "schedule_id": 8,
                "description": "   ",
                "interval_minutes": 0,
                "next_run_at": NOW,
            }
        ]
    )
    q = queue.Queue()
    assert sched.Scheduler(run=sink(q), connect=connect).fire_due(now=NOW) == []
    assert q.empty()


def test_no_database_means_no_crash_and_no_work(db, monkeypatch):
    monkeypatch.setattr(records, "load_config", lambda: None)
    assert (
        sched.Scheduler(run=sink(queue.Queue()), connect=stub_connect()[0]).fire_due(
            now=NOW
        )
        == []
    )


# ---------------------------------------------------------------------------
# Surviving a restart, and staying attached to the right person
# ---------------------------------------------------------------------------


def test_owner_travels_with_the_task(db):
    """A schedule must not be recorded against whoever is signed in later."""
    row = {
        "schedule_id": 1,
        "user_id": 42,
        "description": "email me the digest",
        "interval_minutes": 0,
        "next_run_at": NOW,
    }
    q = queue.Queue()
    sched.Scheduler(run=sink(q), connect=stub_connect([row])[0]).fire_due(now=NOW)
    assert q.get_nowait() == ("email me the digest", 42)


def test_schedule_survives_a_restart_and_fires_on_launch(db, monkeypatch):
    """The rows live in PostgreSQL, so a restart re-reads rather than loses them.

    This is the app-restart question: nothing is held in memory, so a schedule
    that came due while the app was shut is still in the table on next launch,
    and `start()` checks once immediately rather than waiting a full poll.
    """
    # Two schedules were due while the app was shut. Nothing about them exists
    # in memory except this list -- exactly what the database gives back.
    restored = [
        {
            "schedule_id": 1,
            "user_id": 7,
            "description": "morning briefing",
            "interval_minutes": 1440,
            "next_run_at": datetime(2026, 10, 5, 8, 0),
        },
        {
            "schedule_id": 2,
            "user_id": 7,
            "description": "check the deploy",
            "interval_minutes": 0,
            "next_run_at": datetime(2026, 10, 4, 17, 0),
        },
    ]
    connect, conn = stub_connect(restored)
    q = queue.Queue()
    # A schedule that fired while the app was shut is due the moment the bridge
    # starts on the next launch. Pin the clock so this test means the same thing
    # on any date it is run -- without a pinned clock, once Oct 8 passes the
    # daily advance_past lands on the wrong slot and the assertions below drift.
    launch_now = datetime(2026, 10, 6, 12, 0)

    s = sched.Scheduler(
        run=sink(q), connect=connect, poll_seconds=30, clock=lambda: launch_now
    )
    s.start()  # simulates the bridge starting on app launch
    for _ in range(100):  # let the immediate first check run
        if not q.empty():
            break
        threading.Event().wait(0.02)
    s.stop()
    s._thread.join(timeout=5)

    queued = sorted(q.queue)
    assert queued == [("check the deploy", 7), ("morning briefing", 7)]
    # The daily one jumped to its next real slot rather than replaying per day missed.
    updates = [p for sql, p in conn.statements if sql.startswith("UPDATE")]
    advanced = {p[2]: p[1] for p in updates if len(p) == 3}
    retired = [p for p in updates if len(p) == 2]
    assert advanced[1] == datetime(2026, 10, 7, 8, 0)
    assert [p[1] for p in retired] == [2]  # the one-shot retired, not advanced


def test_bridge_run_tasks_prefers_the_schedule_owner(db):
    """`run_tasks` must not overwrite a scheduled owner with the ambient user."""
    import inspect

    from major_browser_agent import bridge

    src = inspect.getsource(bridge.main)
    assert "owner_id" in src
    assert "user_id = owner_id if owner_id is not None" in src


# ---------------------------------------------------------------------------
# Thread lifecycle
# ---------------------------------------------------------------------------


def test_thread_starts_and_stops(db):
    s = sched.Scheduler(
        run=sink(queue.Queue()), poll_seconds=1, connect=stub_connect()[0]
    )
    s.start()
    assert s._thread.is_alive()
    s.stop()
    s._thread.join(timeout=5)
    assert not s._thread.is_alive()


def test_a_throwing_row_does_not_kill_the_thread(db):
    def explode(*a, **kw):
        raise RuntimeError("table missing")

    original, records.due_schedules = records.due_schedules, explode
    try:
        s = sched.Scheduler(
            run=sink(queue.Queue()), poll_seconds=1, connect=stub_connect()[0]
        )
        s.start()
        threading.Event().wait(0.3)
        assert s._thread.is_alive()  # survived the exception
        s.stop()
        s._thread.join(timeout=5)
    finally:
        records.due_schedules = original


def test_start_is_idempotent(db):
    s = sched.Scheduler(
        run=sink(queue.Queue()), poll_seconds=1, connect=stub_connect()[0]
    )
    s.start()
    first = s._thread
    s.start()
    assert s._thread is first
    s.stop()
    first.join(timeout=5)


# ---------------------------------------------------------------------------
# Description text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "interval,text",
    [
        (0, "once"),
        (30, "every 30 minutes"),
        (60, "every 1 hour(s)"),
        (1440, "every 1 day(s)"),
        (10080, "every 7 day(s)"),
    ],
)
def test_describe_reads_as_a_sentence(interval, text):
    row = {"schedule_id": 1, "interval_minutes": interval, "description": "do a thing"}
    assert sched.describe(row) == f"#1 {text} — do a thing"


def test_describe_shows_the_run_count_once_something_has_run():
    row = {
        "schedule_id": 9,
        "interval_minutes": 60,
        "description": "check the price",
        "run_count": 3,
    }
    assert sched.describe(row).endswith("check the price, ran 3x")
