"""Checks for locator-based type_into() and live screen_size() tracking."""

from pathlib import Path

import pytest
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

from major_browser_agent.computers.playwright.playwright import PlaywrightComputer

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

HTML = """
<label for="email">Email address</label><input id="email">
<input placeholder="Search queries here">
<input title="Secret" type="password">
<input type="search" aria-label="Find a product">
"""


@pytest.fixture
def computer():
    c = PlaywrightComputer(screen_size=(1280, 720))
    c._playwright = sync_playwright().start()
    c._browser = c._playwright.chromium.launch(headless=True)
    c._context = c._browser.new_context(viewport={"width": 1280, "height": 720})
    c._page = c._context.new_page()
    c._page.set_content(HTML)
    yield c
    c._browser.close()
    c._playwright.stop()


def test_type_into_by_placeholder(computer):
    computer.type_into("Search queries", "hello world")
    assert (
        computer._page.locator('input[placeholder="Search queries here"]').input_value()
        == "hello world"
    )


def test_type_into_by_label(computer):
    computer.type_into("Email address", "a@b.c")
    assert computer._page.locator("#email").input_value() == "a@b.c"


def test_type_into_clears_existing(computer):
    computer._page.fill("#email", "old")
    computer.type_into("Email address", "new")
    assert computer._page.locator("#email").input_value() == "new"


def test_type_into_unknown_field_points_to_fallback(computer):
    with pytest.raises(ValueError, match="type_text_at"):
        computer.type_into("no such field", "x")


def test_screen_size_tracks_viewport_resize(computer):
    computer._page.set_viewport_size({"width": 800, "height": 600})
    assert computer.screen_size() == (800, 600)
