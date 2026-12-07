"""Database + settings service tests. No PostgreSQL server needed.

Every database test injects a fake `connect`, so nothing here touches the
network; the settings tests redirect ATLAS_CONFIG_DIR at tmp_path.
"""

import base64
import json
import os

import pytest

from major_browser_agent.db import (
    DbConfig,
    Recorder,
    agent_type_of,
    cancel_schedule,
    chat_tasks,
    current_user,
    delete_chat,
    ensure_user,
    recent_tasks,
    remember_user,
    task_logs,
)
from major_browser_agent.db import service as dbsvc
from major_browser_agent.db.config import config_dir, config_path, save_config
from major_browser_agent.db.schema import REQUIRED_TABLES, SCHEMA_SQL
from major_browser_agent.db.users import _hash_password, _verify_password
from major_browser_agent.settings_store import (
    claim_legacy_settings,
    coerce,
    load_saved,
    public_settings,
    save_patch,
    saved_overrides,
    session_scoped_changed,
    settings_path,
)

# ---------------------------------------------------------------------------
# Fake psycopg connection
# ---------------------------------------------------------------------------


class FakeCursor:
    rowcount = 1

    def __init__(self, conn):
        self._conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._conn.executed.append(sql)
        if "table_schema" in sql:
            self._rows = [(name,) for name in self._conn.tables]
        elif "task_results" in sql:
            self._rows = list(self._conn.task_rows)
        elif "JOIN users u ON u.user_id = t.user_id" in sql:
            self._rows = list(self._conn.active_rows)
        elif "INSERT INTO users" in sql:
            name = params[0] if params else "Ada"
            email = params[1] if params and len(params) > 1 else ""
            self._rows = [(1, name, email, "2026-01-01")]
        elif "FROM users" in sql:
            self._rows = list(self._conn.user_rows)
        elif "INSERT INTO tasks" in sql:
            self._rows = [(1,)]
        elif "FROM tasks t" in sql:
            self._rows = list(self._conn.task_rows)
        elif "FROM execution_logs" in sql:
            self._rows = list(self._conn.log_rows)
        elif "SELECT 1" in sql:
            self._rows = [(1,)]
        else:
            self._rows = []

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def close(self):
        pass


class FakeConn:
    """Answers `SELECT 1` and the information_schema table query."""

    def __init__(
        self, tables=(), user_rows=(), task_rows=(), log_rows=(), active_rows=()
    ):
        self.tables = list(tables)
        self.user_rows = list(user_rows)
        self.task_rows = list(task_rows)
        self.log_rows = list(log_rows)
        self.active_rows = list(active_rows)
        self.executed = []
        self.commits = 0
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not any(exc):
            self.commit()
        self.close()
        return False


def raiser(exc):
    def _connect(**kwargs):
        raise exc

    return _connect


@pytest.fixture
def config():
    # ATLAS_CONFIG_DIR is already redirected per-test by conftest.
    return DbConfig(
        host="localhost", database="atlas", username="postgres", password="secret"
    )


@pytest.fixture
def saved_config(config):
    dbsvc.save_config(config)
    return config


# ---------------------------------------------------------------------------
# Connection testing
# ---------------------------------------------------------------------------


def test_valid_connection(config):
    conn = FakeConn()
    result = dbsvc.test_connection(config, connect=lambda **kw: conn)
    assert result.ok
    assert result.state == dbsvc.STATE_CONNECTED
    assert conn.closed, "connection must not be leaked"


def test_invalid_credentials(config):
    result = dbsvc.test_connection(
        config,
        connect=raiser(
            RuntimeError("password authentication failed for user postgres")
        ),
    )
    assert not result.ok
    assert "password" in result.message.lower()
    assert "secret" not in result.message, "password must never reach the UI"


def test_server_unreachable(config):
    result = dbsvc.test_connection(
        config,
        connect=raiser(
            OSError(
                "connection to server at 127.0.0.1 port 5432 failed: Connection refused"
            )
        ),
    )
    assert not result.ok
    assert "5432" in result.message


def test_missing_database(config):
    result = dbsvc.test_connection(
        config, connect=raiser(RuntimeError('database "atlas" does not exist'))
    )
    assert "does not exist" in result.message
    assert "Copy SQL Schema" in result.message


# ---------------------------------------------------------------------------
# Schema initialization
# ---------------------------------------------------------------------------


def test_schema_created_when_tables_missing(config):
    conn = FakeConn(tables=[])
    result = dbsvc.ensure_schema(config, connect=lambda **kw: conn)
    assert result.ok
    assert SCHEMA_SQL in conn.executed
    # One commit for the schema, one for the column migrations that always run.
    assert conn.commits == 2


def test_schema_skipped_when_all_tables_present(config):
    conn = FakeConn(tables=list(REQUIRED_TABLES))
    result = dbsvc.ensure_schema(config, connect=lambda **kw: conn)
    assert result.ok
    assert SCHEMA_SQL not in conn.executed
    # Still one commit: the users-column migration for older databases.
    assert conn.commits == 1


def test_partial_schema_completed(config):
    conn = FakeConn(tables=["users", "tasks"])
    result = dbsvc.ensure_schema(config, connect=lambda **kw: conn)
    assert result.ok
    assert SCHEMA_SQL in conn.executed
    assert "approvals" in result.message


# ---------------------------------------------------------------------------
# Configuration lifecycle
# ---------------------------------------------------------------------------


def test_configuration_saved_after_success(config):
    result = dbsvc.configure(config, connect=lambda **kw: FakeConn())
    assert result.ok
    saved = json.loads(config_path().read_text(encoding="utf-8"))
    assert saved["database"] == "atlas"
    assert saved["saved_at"]


def test_configuration_not_saved_when_connection_fails(config):
    result = dbsvc.configure(config, connect=raiser(OSError("Connection refused")))
    assert not result.ok
    assert not config_path().exists(), "a failed test must not replace the saved config"


def test_startup_status_unconfigured_without_saved_file(config):
    state, message, public = dbsvc.startup_status(
        connect=raiser(AssertionError("must not connect"))
    )
    assert state == dbsvc.STATE_UNCONFIGURED
    assert public is None


def test_startup_status_connected_creates_missing_tables(config):
    save_config(config)
    state, message, public = dbsvc.startup_status(
        connect=lambda **kw: FakeConn(tables=list(REQUIRED_TABLES))
    )
    assert state == dbsvc.STATE_CONNECTED
    assert "password" not in public
    assert "secret" not in json.dumps(public)


def test_startup_status_error_reports_config(config):
    save_config(config)
    state, message, public = dbsvc.startup_status(
        connect=raiser(OSError("Connection refused"))
    )
    assert state == dbsvc.STATE_ERROR
    assert public["host"] == "localhost"
    assert "password" not in public


# ---------------------------------------------------------------------------
# Settings store (.env replacement)
# ---------------------------------------------------------------------------


def test_saved_settings_override_env_values(config):
    save_patch({"model": "from-ui", "max_iterations": "3", "headless": "true"})
    assert saved_overrides() == {
        "model": "from-ui",
        "max_iterations": 3,
        "headless": True,
    }


def test_empty_optional_value_allowed(config):
    save_patch({"profile_path": ""})
    assert saved_overrides() == {"profile_path": ""}


def test_bad_values_rejected(config):
    with pytest.raises(ValueError):
        save_patch({"max_iterations": "0"})
    with pytest.raises(ValueError):
        save_patch({"env": "firefox"})
    with pytest.raises(ValueError):
        coerce("initial_url", "")


def test_unknown_keys_ignored(config):
    save_patch({"nonsense": "x", "model": "m"})
    assert load_saved()["model"] == "m"
    assert "nonsense" not in load_saved()


def test_secret_is_write_only(config):
    save_patch({"browserbase_api_key": "bb-secret"})
    assert load_saved()["browserbase_api_key"] == "bb-secret"
    values, secrets = public_settings({})
    assert "bb-secret" not in json.dumps(values)
    assert secrets == {"browserbase_api_key": True, "nvidia_api_key": False}
    save_patch({"browserbase_api_key": "  "})  # blank keeps the stored secret
    assert load_saved()["browserbase_api_key"] == "bb-secret"


def test_corrupt_settings_file_is_ignored(config):
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text("{not json", encoding="utf-8")
    assert load_saved() == {}
    assert saved_overrides() == {}


def test_settings_are_isolated_per_user(config):
    save_patch({"model": "user-one"}, user_id=1)
    save_patch({"browserbase_api_key": "key-two"}, user_id=2)

    assert saved_overrides(user_id=1) == {"model": "user-one"}
    assert saved_overrides(user_id=2) == {"browserbase_api_key": "key-two"}
    assert settings_path(1) != settings_path(2)
    # The pre-login/default file never sees either user's values.
    assert load_saved() == {}
    values, secrets = public_settings({}, user_id=2)
    assert secrets == {"browserbase_api_key": True, "nvidia_api_key": False}
    assert public_settings({}, user_id=1)[1] == {
        "browserbase_api_key": False,
        "nvidia_api_key": False,
    }


def test_first_user_claims_the_legacy_settings(config):
    save_patch({"model": "old"}, user_id=None)
    claim_legacy_settings(1)
    assert saved_overrides(user_id=1) == {"model": "old"}
    assert not settings_path().exists()
    # The second user starts clean instead of inheriting someone else's keys.
    assert saved_overrides(user_id=2) == {}


def test_switching_users_swaps_the_browserbase_key(config, monkeypatch):
    from major_browser_agent import settings_store

    monkeypatch.setenv("BROWSERBASE_API_KEY", "from-dotenv")
    monkeypatch.setattr(settings_store, "_BASE_SECRET_ENV", {})
    save_patch({"browserbase_api_key": "key-one"}, user_id=1)
    save_patch({"browserbase_api_key": "key-two"}, user_id=2)

    settings_store.export_secrets(1)
    assert os.environ["BROWSERBASE_API_KEY"] == "key-one"
    settings_store.export_secrets(2)
    assert os.environ["BROWSERBASE_API_KEY"] == "key-two"
    # A user with no saved key gets the .env value back, not user 2's key.
    settings_store.export_secrets(3)
    assert os.environ["BROWSERBASE_API_KEY"] == "from-dotenv"


def test_session_scoped_change_detection():
    assert session_scoped_changed({"model": "m"})
    assert not session_scoped_changed({"keep_alive": "5m", "max_iterations": 4})


# ---------------------------------------------------------------------------
# Runtime recording (bridge → tasks / execution_logs / task_results)
# ---------------------------------------------------------------------------


def test_task_lifecycle_is_recorded(config):
    conn = FakeConn()
    recorder = Recorder(config, connect=lambda **kw: conn)

    task_id = recorder.start_task("search for cats")
    assert task_id == 1
    recorder.log_action(task_id, "Planner: Plan 1/2", "planner")
    recorder.finish_task(task_id, "completed", "found 3 results")

    sql = "\n".join(conn.executed)
    assert "INSERT INTO tasks" in sql
    # The first message of a chat adopts its own id as the chat id.
    assert "SET chat_id = task_id" in sql
    assert "INSERT INTO execution_logs" in sql
    assert "UPDATE tasks SET status" in sql
    assert "INSERT INTO task_results" in sql
    assert conn.commits >= 3


def test_verification_is_recorded(config):
    conn = FakeConn()
    recorder = Recorder(config, connect=lambda **kw: conn)
    task_id = recorder.start_task("open the page")
    recorder.finish_task(task_id, "completed", "done")
    recorder.record_verification(task_id, "verified", "DOM changed")

    sql = "\n".join(conn.executed)
    assert "UPDATE task_results SET verification_status" in sql
    assert "verification_details" in sql


def test_follow_up_message_joins_its_chat(config):
    conn = FakeConn()
    recorder = Recorder(config, connect=lambda **kw: conn)
    assert recorder.start_task("follow-up", chat_id=9) == 1
    assert "SET chat_id = task_id" not in "\n".join(conn.executed)
    assert "chat_id" in conn.executed[0]


def test_activity_prefix_becomes_agent_type():
    assert agent_type_of("Browser-Executor → click(3)") == "executor"
    assert agent_type_of("Planner: thinking") == "planner"
    assert agent_type_of("Plan 2/4: search") == "planner"
    assert agent_type_of("something else") == "agent"
    # Defensive: the sink must never be handed the raw event dict again.
    assert agent_type_of({"type": "activity", "text": "Planner: x"}) == "agent"


def test_recorder_stops_after_first_failure(config):
    calls = []

    def boom(**kwargs):
        calls.append(1)
        raise OSError("Connection refused")

    recorder = Recorder(config, connect=boom)
    assert recorder.start_task("x") is None
    assert recorder.enabled is False
    recorder.log_action(1, "anything")
    assert len(calls) == 1, "a failed database must not be retried per action"


def test_recorder_without_config_is_inert(config):
    recorder = Recorder(cfg=None)
    assert recorder.enabled is False
    assert recorder.start_task("x") is None
    assert recorder.finish_task(1, "completed", "ok") is None


# ---------------------------------------------------------------------------
# Users and history
# ---------------------------------------------------------------------------


def test_new_user_is_created(saved_config):
    conn = FakeConn()
    user = ensure_user("Ada", connect=lambda **kw: conn)
    assert user["name"] == "Ada"
    assert "INSERT INTO users" in "\n".join(conn.executed)


def test_existing_user_is_reused(saved_config):
    conn = FakeConn(user_rows=[(7, "Ada", "a@b.c", "2026-01-01")])
    user = ensure_user("ada", connect=lambda **kw: conn)
    assert user["user_id"] == 7
    assert "INSERT INTO users" not in "\n".join(conn.executed)


def test_blank_user_name_is_refused(saved_config):
    assert ensure_user("   ", connect=lambda **kw: FakeConn()) is None


def test_passwords_are_salted_scrypt_hashes():
    first = _hash_password("correct horse")
    second = _hash_password("correct horse")
    assert first.startswith("scrypt$") and first != second  # salt per hash
    assert _verify_password(first, "correct horse")
    assert not _verify_password(first, "wrong horse")


def test_legacy_base64_password_still_verifies():
    legacy = base64.b64encode(b"old secret").decode("utf-8")
    assert _verify_password(legacy, "old secret")
    assert not _verify_password(legacy, "new secret")


def test_authenticate_checks_the_password_and_upgrades_legacy_rows(saved_config):
    from major_browser_agent.db.users import authenticate_user

    scrypt_row = [(1, "Ada", "", "2026-01-01", _hash_password("s3cret"))]
    conn = FakeConn(user_rows=scrypt_row)
    assert authenticate_user("ada", "s3cret", connect=lambda **kw: conn)["user_id"] == 1
    assert authenticate_user("ada", "nope", connect=lambda **kw: FakeConn(user_rows=scrypt_row)) is None

    legacy = base64.b64encode(b"old secret").decode("utf-8")
    conn = FakeConn(user_rows=[(1, "Ada", "", "2026-01-01", legacy)])
    assert authenticate_user("ada", "old secret", connect=lambda **kw: conn)["user_id"] == 1
    assert "UPDATE users SET password_hash" in "\n".join(conn.executed)


def test_single_user_is_auto_selected(saved_config):
    conn = FakeConn(user_rows=[(1, "Ada", "", "x")])
    assert current_user(connect=lambda **kw: conn)["user_id"] == 1


def test_several_users_force_a_choice(saved_config):
    conn = FakeConn(user_rows=[(1, "Ada", "", "x"), (2, "Grace", "", "x")])
    assert current_user(connect=lambda **kw: conn) is None


def test_history_is_read_back_per_user(config):
    conn = FakeConn(
        task_rows=[
            (
                3,
                3,
                "buy milk",
                "completed",
                "2026-10-02 10:00:00",
                "2026-10-02 10:01:00",
                "browser",
                "Ada",
                "completed",
                "bought it",
                "verified",
            )
        ]
    )
    rows = recent_tasks(limit=10, user_id=1, cfg=config, connect=lambda **kw: conn)
    assert rows[0]["chat_id"] == 3
    assert rows[0]["description"] == "buy milk"
    assert rows[0]["user_name"] == "Ada"
    assert rows[0]["summary"] == "bought it"
    assert rows[0]["verification_status"] == "verified"
    assert "WHERE t.user_id" in conn.executed[0]
    assert "COALESCE(chat_id, task_id)" in conn.executed[0]


def test_chat_tasks_and_delete_are_scoped_to_the_user(config):
    conn = FakeConn()
    chats = chat_tasks(7, user_id=2, cfg=config, connect=lambda **kw: conn)
    assert chats == []
    assert "COALESCE(t.chat_id, t.task_id) = %s" in conn.executed[0]
    assert "AND t.user_id = %s" in conn.executed[0]

    conn = FakeConn()
    assert delete_chat(7, user_id=2, cfg=config, connect=lambda **kw: conn)
    assert "DELETE FROM tasks" in conn.executed[0]
    assert "AND user_id = %s" in conn.executed[0]


def test_cancel_schedule_is_scoped_to_the_user(config):
    conn = FakeConn()
    assert cancel_schedule(5, user_id=2, cfg=config, connect=lambda **kw: conn)
    assert "UPDATE scheduled_tasks" in conn.executed[0]
    assert "AND user_id = %s" in conn.executed[0]


def test_history_without_database_is_empty(config):
    assert recent_tasks(cfg=None) == []


def test_execution_log_is_read_back(config):
    conn = FakeConn(
        log_rows=[
            (
                "executor",
                "Browser-Executor → click_at(x=500)",
                "completed",
                "",
                "2026-10-02 10:00:05",
            )
        ]
    )
    rows = task_logs(12, cfg=config, connect=lambda **kw: conn)
    assert rows[0]["agent"] == "executor"
    assert "click_at" in rows[0]["action"]
    assert "WHERE task_id" in conn.executed[0]


def test_approval_decision_is_written(config):
    conn = FakeConn()
    Recorder(cfg=config, connect=lambda **kw: conn).log_approval(
        7, "click_at(x=500)", "denied"
    )
    sql = "\n".join(conn.executed)
    assert "INSERT INTO approvals" in sql
    assert "responded_at" in sql


def test_remembered_user_is_restored_on_this_machine(saved_config):
    # The session file is local; the shared database is not the identity.
    conn = FakeConn(user_rows=[(1, "Ada", "", "x"), (2, "Grace", "", "x")])
    remember_user(2)
    picked = current_user(connect=lambda **kw: conn)
    assert picked is not None and picked["user_id"] == 2


def test_logout_clears_the_remembered_user(saved_config):
    conn = FakeConn(user_rows=[(1, "Ada", "", "x"), (2, "Grace", "", "x")])
    remember_user(2)
    remember_user(None)
    assert current_user(connect=lambda **kw: conn) is None


def test_remembered_user_that_no_longer_exists_is_ignored(saved_config):
    conn = FakeConn(user_rows=[(1, "Ada", "", "x"), (2, "Grace", "", "x")])
    remember_user(99)
    assert current_user(connect=lambda **kw: conn) is None


def test_single_user_fallback_survives_a_stale_session(saved_config):
    conn = FakeConn(user_rows=[(1, "Ada", "", "x")])
    remember_user(99)
    picked = current_user(connect=lambda **kw: conn)
    assert picked is not None and picked["user_id"] == 1


def test_corrupt_session_asks_instead_of_guessing(saved_config):
    conn = FakeConn(user_rows=[(1, "Ada", "", "x"), (2, "Grace", "", "x")])
    path = config_dir() / "session.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert current_user(connect=lambda **kw: conn) is None
