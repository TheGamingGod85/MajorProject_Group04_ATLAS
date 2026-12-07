"""DOM tools: read_page, click_element, select_option, set_checked,
wait_for_element, seek_media — real headless Chromium, static HTML, no network.
"""

from pathlib import Path

import pytest
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

from major_browser_agent.computers.playwright.playwright import PlaywrightComputer

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

HTML = """
<h1>Welcome back</h1>
<label for="email">Email address</label><input id="email">
<label><input type="checkbox" id="agree"> Remember me</label>
<select aria-label="Country">
  <option value="IN">India</option>
  <option value="US">United States</option>
</select>
<button id="go" onclick="document.getElementById('out').textContent='clicked'">
  Sign in
</button>
<div id="out"></div>
<a href="#next">Next page</a>
<button id="icon" onclick="document.getElementById('out').textContent='icon'">
  <svg width="12" height="12"></svg>
</button>
<button onclick="document.getElementById('out').textContent='deleted'">
  <svg width="12" height="12"></svg>
</button>
<button onclick="document.getElementById('out').textContent='deleted2'">
  <svg width="12" height="12"></svg>
</button>
<div role="slider" aria-label="Seek" aria-valuemin="0" aria-valuemax="100"
     aria-valuenow="30" style="width:400px;height:20px;background:#ccc"></div>
<input type="range" aria-label="Volume" min="0" max="100" value="10">
<video id="v"></video>
<div id="host"></div>
<iframe srcdoc="<button onclick='parent.document.title=&quot;framed&quot;'>Inside frame</button>"></iframe>
<script>
  window.clicks = [];
  document.addEventListener('click', e => window.clicks.push(Math.round(e.clientX)));
const root = document.getElementById('host').attachShadow({ mode: 'open' });
  root.innerHTML = "<button id='sbtn'>Shadow action</button>";
  root.getElementById('sbtn').onclick = () => root.host.setAttribute('data-hit', '1');
  setTimeout(() => {
    const b = document.createElement('button');
    b.textContent = 'Results';
    document.body.appendChild(b);
  }, 400);
</script>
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


def test_read_page_names_controls_and_text(computer):
    page = computer.read_page()
    assert "# Welcome back" in page
    assert "button: Sign in" in page
    assert "link: Next page" in page
    assert "select: Country" in page
    assert "field: Email address" in page
    assert "Remember me" in page


def refs_with(text, needle):
    """The L-indexes read_page printed on lines containing `needle`."""
    return [
        line.split()[0]
        for line in text.splitlines()
        if needle in line and line.startswith("L")
    ]


def test_read_page_reports_position_state_and_media(computer):
    page = computer.read_page()
    # every control line carries a viewport coordinate for the click_at fallback
    sign_in = next(line for line in page.splitlines() if "Sign in" in line)
    assert "@" in sign_in
    # a role=slider div is listed with its value, even though it is not a button
    assert any(
        "slider: Seek" in line and "value=30/100" in line for line in page.splitlines()
    )
    assert "check: Remember me" in page
    assert "media: <video>" in page


def test_read_page_numbers_unlabelled_controls(computer):
    # icon-only buttons have nothing to search for, so they must still be listed
    assert len(refs_with(computer.read_page(), "button: (no label)")) == 3


def test_click_ref_clicks_an_icon_only_button(computer):
    ref = refs_with(computer.read_page(), "button: (no label)")[0]
    computer.click_ref(ref)
    assert computer._page.locator("#out").inner_text() == "icon"


def test_click_ref_disambiguates_repeated_controls(computer):
    # three identical-looking icon buttons: only the L-index tells them apart
    first, second, third = refs_with(computer.read_page(), "button: (no label)")
    computer.click_ref(second)
    assert computer._page.locator("#out").inner_text() == "deleted"
    computer.click_ref(third)
    assert computer._page.locator("#out").inner_text() == "deleted2"
    computer.click_ref(first)
    assert computer._page.locator("#out").inner_text() == "icon"


def test_bad_control_refs_point_back_at_read_page(computer):
    with pytest.raises(ValueError, match="read_page"):
        computer.click_ref("L9999")
    with pytest.raises(ValueError, match="L-index"):
        computer.click_ref("banana")


def test_read_page_finds_controls_inside_frames(computer):
    computer._page.wait_for_timeout(200)
    assert "Inside frame" in computer.read_page()


def test_read_page_truncates_on_request(computer):
    assert computer.read_page(max_chars=120).endswith("raise max_chars]")


def test_click_element_by_visible_text(computer):
    computer.click_element("Sign in")
    assert computer._page.locator("#out").inner_text() == "clicked"


def test_click_element_fraction_hits_that_point_along_an_element(computer):
    computer.click_element("Seek", fraction=0.25)
    (clicked_x,) = computer._page.evaluate("window.clicks")
    # the slider starts at x=8 (body margin) and is 400px wide -> ~108
    assert 90 < clicked_x < 130


def test_click_element_fraction_fills_range_inputs(computer):
    computer.click_element("Volume", fraction=0.8)
    assert computer._page.get_by_label("Volume").input_value() == "80"


def test_click_element_rejects_a_fraction_outside_the_element(computer):
    with pytest.raises(ValueError, match="0.0"):
        computer.click_element("Seek", fraction=1.5)


def test_click_element_inside_a_frame(computer):
    computer._page.wait_for_timeout(200)
    computer.click_element("Inside frame")
    assert computer._page.title() == "framed"


def test_select_option_accepts_visible_text(computer):
    computer.select_option("Country", "United States")
    assert computer._page.locator("select").input_value() == "US"


def test_set_checked_by_label(computer):
    computer.set_checked("Remember me", True)
    assert computer._page.locator("#agree").is_checked()


def test_wait_for_element_catches_a_late_arrival(computer):
    computer.wait_for_element("Results", timeout_ms=5000)
    assert computer._page.get_by_role("button", name="Results").is_visible()


def test_wait_for_element_times_out_with_a_next_step(computer):
    with pytest.raises(ValueError, match="read_page"):
        computer.wait_for_element("Never shows up", timeout_ms=300)


def test_wait_for_element_hidden_is_satisfied_when_already_gone(computer):
    assert computer.wait_for_element("Never shows up", state="hidden", timeout_ms=300)


def test_read_page_reaches_inside_open_shadow_roots(computer):
    # document.querySelectorAll stops at a shadow boundary; the enumerator must not
    assert "button: Shadow action" in computer.read_page()


def test_click_element_reaches_inside_a_shadow_root(computer):
    computer.click_element("Shadow action")
    assert computer._page.locator("#host").get_attribute("data-hit") == "1"


def test_click_ref_reaches_inside_a_shadow_root(computer):
    ref = refs_with(computer.read_page(), "button: Shadow action")[0]
    computer.click_ref(ref)
    assert computer._page.locator("#host").get_attribute("data-hit") == "1"


def test_seek_media_sets_absolute_time(computer):
    computer.seek_media(720)
    assert computer._page.evaluate("document.querySelector('video').currentTime") == 720


def test_unknown_targets_point_at_read_page(computer):
    with pytest.raises(ValueError, match="read_page"):
        computer.click_element("no such button")
    with pytest.raises(ValueError, match="read_page"):
        computer.select_option("no such dropdown", "x")
    with pytest.raises(ValueError, match="read_page"):
        computer.set_checked("no such box", True)
