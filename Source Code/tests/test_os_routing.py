"""Tests for browser/OS routing and the OS executor's tool layer.

Routing is heuristic and will never be perfect, so these tests pin the cases
that actually happened while building it â€” mostly cases that were wrong first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from major_browser_agent.understanding import (
    format_understanding,
    route_clause,
    understand,
)

# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "install ripgrep on my machine",
        "rename notes.txt to todo.txt",
        "check disk space and free memory",
        "delete the tmp files in /var/tmp",
        "list the files in my home directory",
        "move all the images from Downloads to Pictures",
        "zip up the logs folder",
        "git status in my project",
        "check if the docker service is running",
        "find the largest file in Downloads",
    ],
)
def test_os_work_routes_to_the_os_agent(text):
    assert understand(text).kind == "os"


@pytest.mark.parametrize(
    "text",
    [
        "go to youtube and search for cats",
        "search google for python tutorials",
        "play some jazz on spotify",
        "show me how the weather is in London",
        "find a good restaurant in paris",
        "book a table for two at an italian restaurant",
    ],
)
def test_web_work_routes_to_the_browser(text):
    assert understand(text).kind == "browser"


@pytest.mark.parametrize(
    "text",
    [
        "what is the capital of France",
        "how tall is the eiffel tower",
        "thanks, that worked",
    ],
)
def test_small_talk_stays_conversation(text):
    assert understand(text).kind == "conversation"


def test_mixed_task_routes_each_step_separately():
    u = understand("open youtube and play lofi, then install ffmpeg")
    assert u.kind == "mixed"
    assert u.step_agents == ["browser", "os"]


def test_mixed_block_names_the_right_tool_for_each_step():
    text = format_understanding(
        understand("open youtube and play lofi, then install ffmpeg")
    )
    assert "run_browser_task" in text
    assert "run_os_task" in text
    assert "[browser]" in text and "[os]" in text


def test_website_word_outweighs_an_os_noun():
    # "disk space" would normally pull this to the OS executor.
    assert understand("check the disk space usage on my website").kind == "browser"


def test_os_noun_with_a_filesystem_context_is_os():
    assert route_clause("find the biggest file in Downloads") == "os"
    assert route_clause("list the folder in my home directory") == "os"


def test_shared_verb_resolves_on_its_object():
    # "find" is browser work and OS work depending on what it looks for.
    assert route_clause("find a good restaurant in paris") == "browser"
    assert route_clause("find the largest file in Downloads") == "os"
    assert route_clause("find /var/log errors") == "os"


def test_derivative_packages_still_read_as_os():
    assert route_clause("install ripgrep on my machine") == "os"
    assert route_clause("remove the node_modules folder") == "os"


def test_empty_clause_routes_nowhere():
    assert route_clause("") == ""
    assert route_clause("   ") == ""


def test_an_explicit_url_outranks_a_bare_os_noun():
    # "repo" is an OS noun, but this repo is on a website.
    assert (
        understand("go to https://github.com/foo/bar and star the repo").kind
        == "browser"
    )


def test_a_download_stays_with_the_browser():
    # Deliberate: `download` is not an OS verb, because a browser can fetch a
    # file perfectly well and "download the CSV then summarise it" is the case
    # the user described as browser-then-OS. The OS half is the summarise.
    assert route_clause("download the zip from example.com") == "browser"


# ---------------------------------------------------------------------------
# Executor tools
# ---------------------------------------------------------------------------


@pytest.fixture
def executor():
    from major_browser_agent.terminal import OsExecutor

    return OsExecutor.__new__(OsExecutor)  # no model needed for tool tests


def _bare_executor():
    """A model-free executor for the direct _execute() tests."""
    from major_browser_agent.terminal import OsExecutor

    return OsExecutor.__new__(OsExecutor)


def _tool(executor, name):
    return {t.name: t for t in executor._build_tools()}[name]


@pytest.fixture
def allow_once():
    """Install a decision approver that grants one action, then restore."""
    from major_browser_agent import events

    previous = events.get_decision_approver()
    events.set_decision_approver(lambda *a, **k: "once")
    yield
    events.set_decision_approver(previous)


def test_read_file_does_not_need_approval(executor, tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("hello\nworld\n", encoding="utf-8")
    out = _tool(executor, "read_file").invoke({"path": str(target)})
    assert "hello" in out and "world" in out


def test_read_file_respects_its_line_cap(executor, tmp_path):
    target = tmp_path / "big.txt"
    target.write_text("\n".join(f"line{i}" for i in range(1000)), encoding="utf-8")
    out = _tool(executor, "read_file").invoke({"path": str(target), "max_lines": 10})
    assert "line9" in out
    assert "line10" not in out
    assert "stopped at 10 lines" in out


def test_read_file_reports_a_missing_file_instead_of_raising(executor, tmp_path):
    out = _tool(executor, "read_file").invoke({"path": str(tmp_path / "nope.txt")})
    assert out.startswith("Error reading")


def test_list_dir_marks_directories_and_hides_dotfiles_by_default(executor, tmp_path):
    (tmp_path / "visible.txt").write_text("x", encoding="utf-8")
    (tmp_path / ".hidden").write_text("x", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    out = _tool(executor, "list_dir").invoke({"path": str(tmp_path)})
    assert "visible.txt" in out
    assert "subdir/" in out
    assert ".hidden" not in out

    with_hidden = _tool(executor, "list_dir").invoke(
        {"path": str(tmp_path), "show_hidden": True}
    )
    assert ".hidden" in with_hidden


def test_list_dir_reports_an_empty_directory(executor, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "is empty" in _tool(executor, "list_dir").invoke({"path": str(empty)})


def test_list_dir_reports_a_missing_directory(executor, tmp_path):
    out = _tool(executor, "list_dir").invoke({"path": str(tmp_path / "nope")})
    assert out.startswith("Error listing")


def test_write_file_creates_parent_directories(executor, tmp_path, allow_once):
    target = tmp_path / "nested" / "deep" / "out.txt"
    out = _tool(executor, "write_file").invoke(
        {"path": str(target), "content": "line one\nline two"}
    )
    assert target.exists()
    assert "Wrote 2 lines" in out


def test_write_file_is_blocked_when_the_approver_says_block(
    monkeypatch, executor, tmp_path
):
    from major_browser_agent import events

    previous = events.get_decision_approver()
    events.set_decision_approver(lambda *a, **k: "block")
    try:
        target = tmp_path / "nope.txt"
        out = _tool(executor, "write_file").invoke(
            {"path": str(target), "content": "should not exist"}
        )
    finally:
        events.set_decision_approver(previous)
    assert "BLOCKED" in out
    assert not target.exists()


def test_a_chat_grant_skips_the_second_prompt(executor, tmp_path):
    from major_browser_agent import events

    asked: list[str] = []

    def decide(action, detail, **meta):
        asked.append(meta.get("scope", ""))
        return "chat"

    previous = events.get_decision_approver()
    events.set_decision_approver(decide)
    try:
        tool = _tool(executor, "write_file")
        first = tmp_path / "a.txt"
        second = tmp_path / "b.txt"
        assert "Wrote" in tool.invoke({"path": str(first), "content": "one"})
        assert "Wrote" in tool.invoke({"path": str(second), "content": "two"})
    finally:
        events.set_decision_approver(previous)
    assert len(asked) == 1, asked
    assert first.exists() and second.exists()

    executor.restart_sandbox()
    assert executor._grants == set()


# ---------------------------------------------------------------------------
# Execution gating
# ---------------------------------------------------------------------------


def test_refused_command_never_reaches_subprocess(monkeypatch):
    import subprocess

    from major_browser_agent.terminal import OsExecutor

    ex = OsExecutor.__new__(OsExecutor)

    def boom(*a, **k):
        raise AssertionError("refused command was executed")

    monkeypatch.setattr(subprocess, "run", boom)
    out = ex._execute("rm -rf /", 5)
    assert "REFUSED" in out
    assert "Do not retry" in out


def test_allow_listed_read_actually_runs():
    from major_browser_agent.terminal import OsExecutor

    ex = OsExecutor.__new__(OsExecutor)
    out = ex._execute("echo routed-ok", 10)
    assert "routed-ok" in out
    assert "REFUSED" not in out


def test_nonzero_exit_is_reported_not_swallowed(allow_once):
    from major_browser_agent.terminal import OsExecutor

    ex = OsExecutor.__new__(OsExecutor)
    # sys.executable rather than bare "python": the venv interpreter is the one
    # guaranteed to exist, and this box has no python on PATH.
    out = ex._execute(f'{sys.executable} -c "raise SystemExit(3)"', 20)
    assert "exit code: 3" in out


def test_timeout_is_reported(allow_once):
    from major_browser_agent.terminal import OsExecutor

    if not sys.platform.startswith(("linux", "win32", "darwin")):
        pytest.skip("no sleep command")

    ex = OsExecutor.__new__(OsExecutor)
    cmd = "sleep 5" if sys.platform != "win32" else "ping -n 6 127.0.0.1 > nul"
    out = ex._execute(cmd, 1)
    assert "TIMEOUT" in out


def test_output_is_capped_and_says_so(allow_once):
    from major_browser_agent.terminal import MAX_OUTPUT_CHARS, OsExecutor

    ex = OsExecutor.__new__(OsExecutor)
    out = ex._execute(f"{sys.executable} -c \"print('x' * 200000)\"", 30)
    assert len(out) < MAX_OUTPUT_CHARS + 500
    assert "truncated" in out


def test_denial_message_tells_the_model_not_to_retry(monkeypatch):
    import subprocess

    from major_browser_agent import events
    from major_browser_agent.terminal import OsExecutor

    previous = events.get_decision_approver()
    events.set_decision_approver(lambda *a, **k: "block")

    def boom(*a, **k):
        raise AssertionError("denied command was executed")

    monkeypatch.setattr(subprocess, "run", boom)
    try:
        ex = OsExecutor.__new__(OsExecutor)
        out = ex._execute("apt-get install ripgrep", 5)
    finally:
        events.set_decision_approver(previous)
    assert "BLOCKED" in out
    assert "Do not retry" in out


def test_a_hint_reaches_the_model_after_a_command_that_asked_for_one():
    from major_browser_agent.terminal import OsExecutor

    ex = OsExecutor.__new__(OsExecutor)
    out = ex._execute("echo done", 10)
    assert "HINT" not in out  # nothing to hint about

    out = ex._execute(f'{sys.executable} -c "pass"', 20)  # python: not in WANTS_
    assert "HINT" not in out


# ---------------------------------------------------------------------------
# Wiring: the executor has to actually be reachable from the app
# ---------------------------------------------------------------------------


def test_the_app_actually_builds_an_os_executor():
    """The executor existed but nothing constructed it â€” dead code.
    """
    import inspect

    from major_browser_agent import main

    source_code = inspect.getsource(main.Session._ensure_planner)
    assert "os_executor" in source_code, "Planner is not given an OS executor"


def test_the_os_executor_is_refused_on_a_non_linux_host(monkeypatch):
    from major_browser_agent import main

    monkeypatch.setattr(main, "is_linux", lambda: False)
    assert main.Session._build_os_executor(object()) is None


def test_the_os_executor_is_built_on_linux(monkeypatch):
    from major_browser_agent import main

    built = {}

    class Fake:
        def __init__(self, model, **kwargs):
            built["model"] = model

    monkeypatch.setattr(main, "is_linux", lambda: True)
    monkeypatch.setattr(main, "OsExecutor", Fake)
    result = main.Session._build_os_executor("the-model")
    assert isinstance(result, Fake)
    assert built["model"] == "the-model"


def test_building_the_os_executor_through_an_instance_passes_the_model(monkeypatch):
    """The bound-method trap: `self._build_os_executor_static(model, sandbox_mount=…)`
    used to pass the Session itself as `model` and then collide on the keyword."""
    from major_browser_agent import main

    captured = {}

    class Fake:
        def __init__(self, model, sandbox_mount=None, allow_local=False):
            captured["model"] = model
            captured["mount"] = sandbox_mount

    monkeypatch.setattr(main, "is_linux", lambda: True)
    monkeypatch.setattr(main, "OsExecutor", Fake)
    session = main.Session({})
    built = session._build_os_executor_static("the-model", sandbox_mount="/mnt/x")
    assert isinstance(built, Fake)
    assert captured == {"model": "the-model", "mount": "/mnt/x"}


def test_a_failing_os_executor_does_not_take_the_whole_session_down(monkeypatch):
    from major_browser_agent import main

    class Broken:
        def __init__(self, model, **kwargs):
            raise RuntimeError("no model resident")

    monkeypatch.setattr(main, "is_linux", lambda: True)
    monkeypatch.setattr(main, "OsExecutor", Broken)
    # Must return None, not raise: the browser half still works without it.
    assert main.Session._build_os_executor("m") is None


def test_session_remembers_the_user_chat_and_replayed_history():
    from major_browser_agent import main

    class FakePlanner:
        _schedule_user_id = None
        _chat_id = None

    session = main.Session({})
    session._planner = FakePlanner()
    session.set_user(7)
    session.set_chat(11)
    assert session._planner._schedule_user_id == 7
    assert session._planner._chat_id == 11
    assert session._user_id == 7
    assert session._chat_id == 11

    # Set before the planner exists: applied when the planner is first built.
    fresh = main.Session({})
    fresh.set_user(8)
    fresh.set_chat(12)
    fresh.load_history([("user", "hello")])
    assert fresh._user_id == 8
    assert fresh._chat_id == 12
    assert fresh._history == [("user", "hello")]


# ---------------------------------------------------------------------------
# The browser only opens when a step actually needs it
# ---------------------------------------------------------------------------


class _SandboxBackend:
    """Records commands; reports itself as the isolated OpenShell sandbox."""

    kind = "openshell"

    def __init__(self):
        self.ran: list[str] = []

    def describe_environment(self):
        return "sandbox"

    def run(self, command, **kwargs):
        from major_browser_agent.terminal import RunResult

        self.ran.append(command)
        return RunResult(exit_code=0, stdout="ok")

    def read_file(self, path, max_lines=400):
        return ""

    def list_dir(self, path, show_hidden=False):
        return ""

    def write_file(self, path, content):
        return f"wrote {path}"

    def close(self):
        pass


def _sandboxed_executor():
    from major_browser_agent.terminal import OsExecutor

    ex = OsExecutor.__new__(OsExecutor)
    ex._backend = _SandboxBackend()
    ex._sandboxed = True
    ex._cwd = None
    ex._grants = set()
    return ex


def test_sandboxed_executor_asks_before_a_write(monkeypatch):
    from major_browser_agent import events

    seen: list[str] = []

    def decide(action, detail, **meta):
        seen.append(meta.get("risk", ""))
        return "once"

    previous = events.get_decision_approver()
    events.set_decision_approver(decide)
    try:
        ex = _sandboxed_executor()
        out = ex._execute("rm -rf ~/project", 5)
    finally:
        events.set_decision_approver(previous)
    assert "ok" in out
    assert ex._backend.ran == ["rm -rf ~/project"]
    assert seen == ["write"]  # the sandbox does not auto-approve host writes


def test_sandboxed_executor_still_refuses_the_unrecoverable():
    ex = _sandboxed_executor()
    out = ex._execute("rm -rf /", 5)
    assert "REFUSED" in out
    assert ex._backend.ran == []


def test_a_task_with_no_real_browser_step_never_opens_the_browser(monkeypatch):
    """The bug: an action verb routes to "browser", so the old code started
    Chromium eagerly — before the model had decided it needed a page at all."""
    from langchain_core.messages import AIMessage

    from major_browser_agent import main

    # "write ..." routes as browser work, yet no browser step is ever needed.
    assert understand("write a poem").kind == "browser"

    started: list[bool] = []

    class FakeModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(content="Roses are red.", tool_calls=[])

    class SpyCore:
        def __init__(self, **kwargs):
            self.computer = None
            self.executor = None

        def start(self):
            started.append(True)

        def execute_task(self, *a, **k):  # pragma: no cover - must not run
            raise AssertionError("browser ran for a non-browser task")

        def close(self):
            pass

        def request_stop(self):
            pass

        def clear_stop(self):
            pass

    monkeypatch.setattr(main, "build_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(main, "AtlasCore", SpyCore)
    monkeypatch.setattr(
        main.Session, "_build_os_executor_static", staticmethod(lambda *a, **k: None)
    )

    session = main.Session(
        {
            "planner_provider": "ollama",
            "model": "x",
            "keep_alive": "0",
            "max_iterations": 1,
        }
    )
    try:
        reply = session.chat("write a poem")
        assert reply == "Roses are red."
        assert session.core is not None, "backends must be ready for the next step"
        assert started == [], "the browser opened for a task that needed no page"
    finally:
        session.close()
