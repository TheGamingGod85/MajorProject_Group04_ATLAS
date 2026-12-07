"""A tab the person closes must not fail the step.

Reported: "if I or some other user closes the tab, the task fails — it says it
can't access the browser". Playwright keeps the Page object after it is closed,
so every later call raised `TargetClosedError: Page.screenshot: Target page,
context or browser has been closed` (real rows: tasks 77-79 on 2026-11-09).
"""

import pytest
from playwright.sync_api import sync_playwright

from major_browser_agent.computers.playwright.playwright import PlaywrightComputer


@pytest.fixture
def computer():
    c = PlaywrightComputer(screen_size=(800, 600))
    c._playwright = sync_playwright().start()
    c._browser = c._playwright.chromium.launch(headless=True)
    c._context = c._browser.new_context(viewport={"width": 800, "height": 600})
    first = c._context.new_page()
    c._pages.append(first)
    c._page = first
    first.set_content("<h1>first</h1>")
    yield c
    c._browser.close()
    c._playwright.stop()


def test_closing_the_driven_tab_falls_back_to_a_live_one(computer):
    first = computer._page
    computer.open_new_tab()
    active = computer._page
    assert active is not first

    active.close()  # the user closes the tab ATLAS was driving

    assert computer._page is first
    assert computer.current_state().screenshot


def test_closing_every_tab_opens_a_fresh_one(computer):
    first = computer._page
    first.close()

    page = computer._page  # recovery instead of TargetClosedError

    assert not page.is_closed()
    page.set_content("<h1>fresh</h1>")
    assert computer.current_state().screenshot


def test_tab_indices_skip_closed_tabs(computer):
    second = computer._context.new_page()
    computer._pages.append(second)
    computer._page = second
    computer._pages[0].close()  # the user closes the first tab

    tabs = computer.get_tabs()

    assert [t["index"] for t in tabs] == [0]
    computer.switch_to_tab(0)
    assert computer._page is second
