"""Shared test doubles: a fake browser Computer and a scripted chat model."""

import pytest

from major_browser_agent.computers import EnvState


@pytest.fixture(autouse=True)
def isolated_config_dir(tmp_path, monkeypatch):
    """Keep every test away from the real config/database.json.

    That file points at a live Supabase instance, so a test that forgets to
    sandbox ATLAS_CONFIG_DIR silently reads and writes the developer's data —
    which is exactly how "no database configured" tests start failing.
    """
    monkeypatch.setenv("ATLAS_CONFIG_DIR", str(tmp_path / "config"))


@pytest.fixture(autouse=True)
def auto_approve_backend_actions():
    """Every backend gates mutating actions. Tests that are not about approvals
    grant them explicitly, so their subject stays the executor, not the gate.
    Approval tests install their own approver, which takes precedence."""
    from major_browser_agent import events

    previous = events.get_approver()
    events.set_approver(lambda action, detail: True)
    yield
    events.set_approver(previous)


class FakeComputer:
    """Records every action. `fail_on` makes named methods raise."""

    def __init__(self, fail_on=(), fingerprints=None):
        self.actions: list[tuple] = []
        self.fail_on = set(fail_on)
        self.url = "about:blank"
        # Optional page-state script: one dict per fingerprint read, last repeats.
        self._fingerprints = list(fingerprints) if fingerprints is not None else None

    def _record(self, name, **kwargs):
        if name in self.fail_on:
            raise RuntimeError(f"{name} exploded")
        self.actions.append((name, kwargs))
        return self._state()

    def _state(self):
        return EnvState(screenshot=b"\x89PNG-fake", url=self.url)

    def screen_size(self):
        return (1440, 1080)

    def current_state(self):
        return self._state()

    def page_fingerprint(self):
        if self._fingerprints is None:
            return None
        if len(self._fingerprints) > 1:
            return self._fingerprints.pop(0)
        return self._fingerprints[0] if self._fingerprints else None

    def open_web_browser(self):
        return self._state()

    def navigate(self, url):
        state = self._record("navigate", url=url)
        self.url = url
        return state

    def click_at(self, x, y):
        return self._record("click_at", x=x, y=y)

    def type_text_at(self, x, y, text, press_enter=False, clear_before_typing=True):
        return self._record(
            "type_text_at",
            x=x,
            y=y,
            text=text,
            press_enter=press_enter,
            clear_before_typing=clear_before_typing,
        )

    def type_into(self, target, text, press_enter=False, clear_before_typing=True):
        return self._record(
            "type_into",
            target=target,
            text=text,
            press_enter=press_enter,
            clear_before_typing=clear_before_typing,
        )

    def get_tabs(self):
        return [{"index": 0, "title": "fake", "url": self.url, "is_active": True}]

    def open_new_tab(self, url=""):
        return self._record("open_new_tab", url=url)

    def open_new_window(self, url=""):
        return self._record("open_new_window", url=url)


class ScriptedModel:
    """Returns queued responses in order; records the messages of each call."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("scripted model ran out of responses")
        return self._responses.pop(0)
