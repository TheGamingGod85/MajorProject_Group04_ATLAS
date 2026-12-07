# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import termcolor
import time
import os
import sys
import random
from ..computer import (
    Computer,
    EnvState,
)
import playwright.sync_api
from playwright.sync_api import sync_playwright
from typing import Literal

# Define a mapping from the user-friendly key names to Playwright's expected key names.
# Playwright is generally good with case-insensitivity for these, but it's best to be canonical.
# See: https://playwright.dev/docs/api/class-keyboard#keyboard-press
# Keys like 'a', 'b', '1', '$' are passed directly.
PLAYWRIGHT_KEY_MAP = {
    "backspace": "Backspace",
    "tab": "Tab",
    "return": "Enter",  # Playwright uses 'Enter'
    "enter": "Enter",
    "shift": "Shift",
    "control": "ControlOrMeta",
    "alt": "Alt",
    "escape": "Escape",
    "space": "Space",  # Can also just be " "
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "end": "End",
    "home": "Home",
    "left": "ArrowLeft",
    "up": "ArrowUp",
    "right": "ArrowRight",
    "down": "ArrowDown",
    "insert": "Insert",
    "delete": "Delete",
    "semicolon": ";",  # For actual character ';'
    "equals": "=",  # For actual character '='
    "multiply": "Multiply",  # NumpadMultiply
    "add": "Add",  # NumpadAdd
    "separator": "Separator",  # Numpad specific
    "subtract": "Subtract",  # NumpadSubtract, or just '-' for character
    "decimal": "Decimal",  # NumpadDecimal, or just '.' for character
    "divide": "Divide",  # NumpadDivide, or just '/' for character
    "f1": "F1",
    "f2": "F2",
    "f3": "F3",
    "f4": "F4",
    "f5": "F5",
    "f6": "F6",
    "f7": "F7",
    "f8": "F8",
    "f9": "F9",
    "f10": "F10",
    "f11": "F11",
    "f12": "F12",
    "command": "Meta",  # 'Meta' is Command on macOS, Windows key on Windows
}


class PlaywrightComputer(Computer):
    """Connects to a local Playwright instance."""

    def __init__(
        self,
        screen_size: tuple[int, int],
        initial_url: str = "https://www.google.com",
        search_engine_url: str = "https://www.google.com",
        highlight_mouse: bool = False,
        user_data_dir: str | None = None,
        channel: str | None = None,
    ):
        self._initial_url = initial_url
        self._screen_size = screen_size
        self._search_engine_url = search_engine_url
        self._highlight_mouse = highlight_mouse
        self._user_data_dir = user_data_dir
        # channel: "chrome", "msedge", or None (bundled Chromium).
        # Defaults to "chrome" when a user_data_dir is provided.
        self._channel = channel or ("chrome" if user_data_dir else None)
        self._browser = None  # only set in fresh-browser mode
        # Multi-tab support: list of all open pages; self._page is always active.
        self._pages: list[playwright.sync_api.Page] = []
        self._active: playwright.sync_api.Page | None = None

    @property
    def _page(self):
        """The active tab — and never a closed one.

        A person can close the tab ATLAS is driving at any moment. Playwright
        keeps the Page object, so every later `_page.x` raised
        `TargetClosedError: Target page, context or browser has been closed`
        and the step failed even though the browser was still fine. Fall back
        to a live tab, and open a fresh one when none is left.
        """
        if self._active is not None and not self._closed(self._active):
            return self._active
        self._prune()
        if self._pages:
            self._active = self._pages[-1]
            return self._active
        context = getattr(self, "_context", None)
        if context is None:
            raise RuntimeError("the browser is not running")
        self._active = context.new_page()
        self._pages.append(self._active)
        return self._active

    @_page.setter
    def _page(self, page) -> None:
        self._active = page

    @staticmethod
    def _closed(page) -> bool:
        # Playwright's `is_closed` is a method, and raises once the driver is gone.
        try:
            return page.is_closed()
        except Exception:
            return True

    def _prune(self) -> None:
        """Forget tabs that were closed, so tab indices stay honest."""
        self._pages = [p for p in self._pages if not self._closed(p)]

    def _handle_new_page(self, new_page: playwright.sync_api.Page):
        """Store newly opened tabs instead of closing them.

        Websites often open links in a new tab. We intercept this and register
        the page in self._pages so the Browser-Executor can switch to it.
        """
        self._pages.append(new_page)
        # Automatically bring the new tab into focus.
        self._page = new_page
        new_page.bring_to_front()

    def __enter__(self):
        import subprocess

        print("Creating session...")
        # A running Edge holds a lock on its profile dir — only Edge persistent
        # mode uses one, so never touch the user's Edge in any other mode.
        if self._channel == "msedge":
            print("Closing running Edge instances to avoid profile lock errors…")
            try:
                subprocess.run(
                    ["taskkill", "/F", "/IM", "msedge.exe"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass

        self._playwright = sync_playwright().start()
        try:
            # Shared stealth args used in both modes.
            stealth_args = [
                "--disable-extensions",
                "--disable-file-system",
                "--disable-plugins",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--disable-default-apps",
                "--disable-sync",
                "--disable-blink-features=AutomationControlled",
                "--start-fullscreen",  # Maximizes vertical space by hiding OS taskbar and browser chrome
                # No '--no-sandbox' arg means the sandbox is on.
            ]
            user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
            is_headless = bool(os.environ.get("PLAYWRIGHT_HEADLESS", False))

            # Stealth init script to mask automation fingerprints.
            stealth_init_script = """
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined
                });
                window.chrome = {
                    runtime: {}
                };
                Object.defineProperty(navigator, 'plugins', {
                    get: () => [1, 2, 3, 4, 5]
                });
                Object.defineProperty(navigator, 'languages', {
                    get: () => ['en-US', 'en']
                });
            """

            if self._user_data_dir:
                # --- Persistent profile mode ---
                # launch_persistent_context() returns a BrowserContext directly.
                # channel selects the real installed browser ("chrome" or "msedge").
                browser_label = {"msedge": "Microsoft Edge", "chrome": "Chrome"}.get(
                    self._channel, "Browser"
                )
                print(
                    f"Launching {browser_label} with persistent profile: {self._user_data_dir}"
                )
                self._context = self._playwright.chromium.launch_persistent_context(
                    user_data_dir=self._user_data_dir,
                    channel=self._channel,
                    headless=is_headless,
                    args=stealth_args,
                    no_viewport=True,
                    user_agent=user_agent,
                )
                # self._browser stays None in this mode.
            else:
                # --- Fresh browser mode (original behavior) ---
                self._browser = self._playwright.chromium.launch(
                    args=stealth_args,
                    headless=is_headless,
                )
                self._context = self._browser.new_context(
                    no_viewport=True,
                    user_agent=user_agent,
                )

            # Apply stealth script to whichever context was created.
            self._context.add_init_script(stealth_init_script)

            self._page = self._context.new_page()
            self._pages.append(self._page)  # register initial tab

            print(f"Loading {self._initial_url}…")
            # domcontentloaded, not the default "load": third-party resources
            # (analytics/CDN beacons) can hang >30s and fail the whole start.
            self._page.goto(self._initial_url, wait_until="domcontentloaded")

            # Maximize the browser window via CDP so we get the maximum possible
            # viewport height. This is necessary because on a 1080p screen the OS
            # chrome (taskbar + title bar + Edge chrome) reduces available height,
            # and Edge will physically cap any viewport larger than what fits.
            try:
                cdp = self._page.context.new_cdp_session(self._page)
                window_id = cdp.send("Browser.getWindowForTarget")["windowId"]
                cdp.send(
                    "Browser.setWindowBounds",
                    {
                        "windowId": window_id,
                        "bounds": {"windowState": "maximized"},
                    },
                )
                cdp.detach()
            except Exception:
                pass  # CDP not available in all contexts; not fatal.

            self._context.on("page", self._handle_new_page)

            # Read the ground-truth viewport dimensions from JavaScript AFTER
            # navigation. window.innerWidth/Height is what the page's CSS actually
            # sees — this may be less than the requested size because:
            #   • The user's screen is too small to fit the requested height
            #   • Edge's OS chrome (title bar, tabs, address bar) eats into height
            #   • launch_persistent_context may ignore the viewport parameter
            # Syncing self._screen_size here ensures coordinate mapping (0-1000)
            # always matches the real, usable viewport area.
            actual_w = self._page.evaluate("window.innerWidth")
            actual_h = self._page.evaluate("window.innerHeight")
            self._screen_size = (actual_w, actual_h)

            termcolor.cprint(
                f"Viewport (actual): {actual_w} x {actual_h} px",
                color="cyan",
            )

            mode = (
                f"Edge (persistent profile)"
                if self._channel == "msedge"
                else ("persistent profile" if self._user_data_dir else "fresh browser")
            )
            termcolor.cprint(
                f"Started local playwright ({mode}).",
                color="green",
                attrs=["bold"],
            )
            return self
        except Exception:
            try:
                self.__exit__(None, None, None)
            except Exception:
                pass
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Always stop Playwright even if teardown raises: a leaked running
        # event loop makes the next sync_playwright().start() on this thread
        # fail with "Sync API inside the asyncio loop".
        context = getattr(self, "_context", None)
        browser = getattr(self, "_browser", None)
        playwright = getattr(self, "_playwright", None)
        self._context = None
        self._browser = None
        self._playwright = None
        self._page = None
        if hasattr(self, "_pages"):
            self._pages.clear()
        try:
            if context is not None:
                try:
                    context.close()
                except Exception:
                    pass
            # In persistent context mode, launch_persistent_context() owns the
            # browser internally — closing the context is sufficient.
            # In fresh-browser mode, we must also explicitly close the browser.
            if browser is not None:
                try:
                    browser.close()
                except Exception as e:
                    # Browser was already shut down because of SIGINT or such.
                    if (
                        "Browser.close: Connection closed while reading from the driver"
                        in str(e)
                    ):
                        pass
                    else:
                        raise
        finally:
            if playwright is not None:
                try:
                    playwright.stop()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Tab management (multi-tab API used by Executor)
    # ------------------------------------------------------------------

    def open_new_tab(self, url: str = "") -> EnvState:
        """Open a new browser tab and make it active."""
        self._prune()
        new_page = self._context.new_page()
        self._pages.append(new_page)
        self._page = new_page
        if url:
            self._page.goto(url, wait_until="domcontentloaded")
            self._page.wait_for_load_state("domcontentloaded")
        return self.current_state()

    def switch_to_tab(self, index: int) -> EnvState:
        """Switch the active tab to the given 0-based index."""
        self._prune()
        if index < 0 or index >= len(self._pages):
            raise IndexError(
                f"Tab index {index} is out of range. "
                f"Valid range: 0–{len(self._pages) - 1}."
            )
        self._page = self._pages[index]
        self._page.bring_to_front()
        return self.current_state()

    def close_tab(self, index: int) -> EnvState:
        """Close the tab at the given 0-based index and switch to the previous one."""
        self._prune()
        if len(self._pages) <= 1:
            raise ValueError("Cannot close the last remaining tab.")
        if index < 0 or index >= len(self._pages):
            raise IndexError(
                f"Tab index {index} is out of range. "
                f"Valid range: 0–{len(self._pages) - 1}."
            )
        page_to_close = self._pages.pop(index)
        page_to_close.close()
        # Switch to the nearest remaining tab
        new_index = min(index, len(self._pages) - 1)
        self._page = self._pages[new_index]
        self._page.bring_to_front()
        return self.current_state()

    def get_tabs(self) -> list[dict]:
        """Return a snapshot of all open tabs with index, url, title, and active flag."""
        self._prune()
        result = []
        for i, page in enumerate(self._pages):
            try:
                title = page.title()
            except Exception:
                title = ""
            result.append(
                {
                    "index": i,
                    "url": page.url,
                    "title": title,
                    "is_active": page == self._page,
                }
            )
        return result

    def open_new_window(self, url: str = "") -> EnvState:
        """Close this browser and relaunch it as one fresh window.

        Playwright has no "new window" primitive for a persistent profile, so
        the honest implementation is a relaunch: the old window and all of its
        tabs go away. The caller must confirm with the user first.
        """
        self.__exit__(None, None, None)
        self._pages = []
        self.__enter__()
        if url:
            normalized = (
                url if url.startswith(("http://", "https://")) else "https://" + url
            )
            self._page.goto(normalized, wait_until="domcontentloaded")
        return self.current_state()

    def open_web_browser(self) -> EnvState:
        return self.current_state()

    def click_at(self, x: int, y: int):
        self.highlight_mouse(x, y)
        self._page.mouse.click(x, y)
        self._page.wait_for_load_state()
        return self.current_state()

    def hover_at(self, x: int, y: int):
        self.highlight_mouse(x, y)
        self._page.mouse.move(x, y)
        self._page.wait_for_load_state()
        return self.current_state()

    def type_text_at(
        self,
        x: int,
        y: int,
        text: str,
        press_enter: bool = False,
        clear_before_typing: bool = True,
    ) -> EnvState:
        self.highlight_mouse(x, y)
        self._page.mouse.click(x, y)
        self._page.wait_for_load_state()
        self._type_into_focused(text, press_enter, clear_before_typing)
        return self.current_state()

    def _scopes(self) -> list:
        """Main document first, then every frame. Ads, trackers and broken
        embeds raise on evaluate, so callers must tolerate failures per scope."""
        try:
            frames = [f for f in self._page.frames if f is not self._page.main_frame]
        except Exception:
            frames = []
        return [self._page, *frames]

    def _locate(
        self,
        target: str,
        roles: tuple[str, ...] = (),
        text: bool = False,
    ) -> playwright.sync_api.Locator | None:
        """Resolve a human-readable target to one element, or None.

        Placeholder/label/title come first because they are what a person
        actually reads on a form; accessible roles are the fallback. Callers
        pass the roles valid for what they are looking for, so a click never
        lands on a text node and a keystroke never lands on a button. Frames
        are searched after the main document, so an embedded control is still
        reachable when the page hides it behind an <iframe>.
        """
        for scope in self._scopes():
            strategies = [
                scope.get_by_placeholder(target, exact=False),
                scope.get_by_label(target, exact=False),
                scope.get_by_title(target, exact=False),
            ]
            if text:
                strategies.append(scope.get_by_text(target, exact=False))
            strategies += [
                scope.get_by_role(role, name=target, exact=False) for role in roles
            ]

            for strategy in strategies:
                try:
                    if strategy.count():
                        return strategy.first
                except Exception:
                    continue
        return None

    def type_into(
        self,
        target: str,
        text: str,
        press_enter: bool = False,
        clear_before_typing: bool = True,
    ) -> EnvState:
        field = self._locate(target, roles=("textbox", "searchbox"))
        if field is None:
            raise ValueError(
                f"No text field matches {target!r}. "
                "Fall back to type_text_at with coordinates instead."
            )
        field.click()
        self._page.wait_for_load_state()
        self._type_into_focused(text, press_enter, clear_before_typing)
        return self.current_state()

    # ------------------------------------------------------------------
    # DOM tools — act by name instead of by coordinate
    # ------------------------------------------------------------------

    _CLICKABLE_ROLES = (
        "button",
        "link",
        "menuitem",
        "tab",
        "checkbox",
        "radio",
        "combobox",
        "option",
        "slider",
        "spinbutton",
        "switch",
        "treeitem",
    )

    _FIELD_ROLES = ("textbox", "searchbox", "combobox")

    # One pass over the DOM. Everything with an ARIA role is listed — not a
    # hand-picked set of tags — so custom widgets (sliders, switches, trees,
    # tabs, progress bars) are visible even when a site ignores <button>.
    # Each line carries the element's viewport position, which is what turns
    # "I know the name but not the pixels" from a dead end into a coordinate
    # the model can hand straight to click_at. Controls first, prose last, so
    # truncation drops text and never a target.
    #
    # Controls carry an L<index> handle: read_page numbers every control in
    # document order, including ones with no label at all, and click_ref acts on
    # that index. The filter is viewport-independent (it tests size, not
    # position), so scrolling does not renumber anything.
    _READ_PAGE_JS = r"""(arg) => {
      const vis = (el) => {
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      };
      const clip = (s, n) => (s || '').replace(/\s+/g, ' ').trim().slice(0, n || 80);
      const label = (el) => {
        const lbl = el.labels && el.labels[0] ? el.labels[0].innerText : '';
        const parts = [lbl, el.getAttribute('aria-label'), el.getAttribute('placeholder'),
                       el.getAttribute('title'), el.getAttribute('name'), el.innerText];
        for (const p of parts) {
          const t = clip(p);
          if (t) return t;
        }
        return '';
      };
      const state = (el) => {
        let s = '';
        const now = el.getAttribute('aria-valuenow');
        if (now !== null) {
          s += ' value=' + now + '/' + (el.getAttribute('aria-valuemax') || '?');
        }
        const text = el.getAttribute('aria-valuetext');
        if (text) s += ' (' + clip(text, 40) + ')';
        const checked = el.getAttribute('aria-checked');
        if (checked !== null) s += ' checked=' + checked;
        if (el.getAttribute('aria-expanded') !== null) {
          s += ' expanded=' + el.getAttribute('aria-expanded');
        }
        if (el.disabled || el.getAttribute('aria-disabled') === 'true') s += ' disabled';
        if (el.tagName === 'INPUT' && el.type !== 'checkbox' && el.type !== 'radio') {
          s += ' value=' + el.value;
        }
        return s;
      };
      const prefixOf = (el) => {
        const role = (el.getAttribute('role') || '').toLowerCase();
        const type = (el.type || '').toLowerCase();
        if (el.tagName === 'A') return 'link: ';
        if (el.tagName === 'SELECT' || role === 'combobox') return 'select: ';
        if (role === 'slider') return 'slider: ';
        if (role === 'checkbox' || role === 'radio' || type === 'checkbox' || type === 'radio') return 'check: ';
        if (el.tagName === 'BUTTON' || role === 'button' || role === 'tab' || role === 'menuitem' ||
            type === 'submit' || type === 'button' || type === 'reset') return 'button: ';
        if (role) return role + ': ';
        if (el.tagName === 'TEXTAREA' || type === 'text' || type === 'search' ||
            type === 'email' || type === 'password' || type === 'tel' || type === 'url' ||
            type === 'number' || type === 'date') return 'field: ';
        return '';
      };
      const controls = [];
      // Walk open shadow roots too. document.querySelectorAll stops at a shadow
      // boundary, so without this every web component (and any design system
      // built on one) is invisible to read_page even though Playwright's own
      // locators can reach it. Closed roots expose no .shadowRoot, so they stay
      // unreachable — that is a web-platform limit, not a gap we can close.
      const collect = (root) => {
        for (const el of root.querySelectorAll('a[href],button,input,textarea,select,[role]')) {
          controls.push(el);
        }
        for (const el of root.querySelectorAll('*')) {
          if (el.shadowRoot) collect(el.shadowRoot);
        }
      };
      collect(document);
      const shown = controls.filter(el => vis(el) && prefixOf(el) !== '');
      // Same enumeration, different job: hand back the raw element so
      // click_ref can act on a control that has no name to search for.
      if (arg && arg.want === 'handle') return shown[arg.index] || null;
      const out = [];
      for (const el of document.querySelectorAll('h1,h2,h3,h4,h5,h6')) {
        if (!vis(el)) continue;
        const t = label(el);
        if (t) out.push('# ' + t);
      }
      shown.forEach((el, i) => {
        const r = el.getBoundingClientRect();
        out.push('L' + i + ' ' + prefixOf(el) + (label(el) || '(no label)') + state(el) +
                 ' @' + Math.round(r.x) + ',' + Math.round(r.y));
      });
      const media = document.querySelectorAll('video,audio');
      for (const m of media) {
        const dur = isFinite(m.duration) ? Math.round(m.duration) + 's' : 'unknown';
        out.push('media: <' + m.tagName.toLowerCase() + '> duration=' + dur +
                 ' position=' + Math.round(m.currentTime) + 's' + (m.paused ? ' paused' : ' playing'));
      }
      for (const f of document.querySelectorAll('iframe')) {
        out.push('iframe: ' + (f.getAttribute('src') || '(no src — look inside with read_page)'));
      }
      return {
        outline: out.join('\n'),
        text: document.body ? document.body.innerText.replace(/\n{3,}/g, '\n\n').trim() : ''
      };
    }"""

    def read_page(self, max_chars: int = 4000) -> str:
        chunks = []
        for index, scope in enumerate(self._scopes()):
            try:
                data = scope.evaluate(self._READ_PAGE_JS)
            except Exception:
                continue  # cross-origin or detached frame
            outline = (data.get("outline") or "").strip()
            text = (data.get("text") or "").strip()
            where = "main document" if index == 0 else f"frame {index}"
            chunks.append(f"--- {where} ---")
            chunks.append(outline or "(nothing visible)")
            # Only the main document's prose is worth the tokens.
            if index == 0 and text:
                chunks.append("text: " + text)
        body = f"URL: {self._page.url}\n\n" + "\n".join(chunks)
        if len(body) > max_chars:
            body = body[:max_chars] + "\n[truncated — scroll, or raise max_chars]"
        return body

    def click_element(self, target: str, fraction: float | None = None) -> EnvState:
        element = self._locate(target, roles=self._CLICKABLE_ROLES, text=True)
        if element is None:
            raise ValueError(
                f"No clickable element matches {target!r}. Call read_page to see "
                "what is on the page, or fall back to click_at with coordinates."
            )
        if fraction is None:
            element.click()
        else:
            if not 0.0 <= fraction <= 1.0:
                raise ValueError(f"fraction must be 0.0–1.0, got {fraction}.")
            if element.evaluate("el => el.tagName === 'INPUT' && el.type === 'range'"):
                # <input type=range> ignores positional clicks; fill() is exact.
                element.fill(str(round(fraction * 100)))
            else:
                box = element.bounding_box()
                if not box or box["width"] == 0:
                    raise ValueError(
                        f"{target!r} has no clickable box — nothing to aim at."
                    )
                self._page.mouse.click(
                    box["x"] + box["width"] * fraction,
                    box["y"] + box["height"] / 2,
                )
        self._page.wait_for_load_state()
        return self.current_state()

    def click_ref(self, ref: str) -> EnvState:
        """Click the control read_page numbered `ref` (e.g. "L7").

        The escape hatch for controls with nothing to search for: an icon-only
        button, a glyph, a repeated row action. Names are more robust, so reach
        for click_element first; use this when the element has no name.
        """
        digits = "".join(ch for ch in str(ref) if ch.isdigit())
        if not digits:
            raise ValueError(
                f"{ref!r} is not a control reference. Use an L-index from read_page."
            )
        index = int(digits)
        for scope in self._scopes():
            try:
                handle = scope.evaluate_handle(
                    self._READ_PAGE_JS, {"want": "handle", "index": index}
                )
                element = handle.as_element()
            except Exception:
                continue  # cross-origin or detached frame
            if element is None:
                continue
            element.click()
            self._page.wait_for_load_state()
            return self.current_state()
        raise ValueError(
            f"No control {ref!r} on this page any more — the DOM moved since the "
            "last read_page. Call read_page again and use a fresh L-index."
        )

    def wait_for_element(
        self, target: str, state: str = "visible", timeout_ms: int = 10000
    ) -> EnvState:
        """Wait for a named element to appear, disappear or change visibility.

        The anti-stuck tool: "the page has not updated yet" is a wait, not a
        retry loop. `state` is Playwright's vocabulary — attached, detached,
        visible, hidden.
        """
        # Waiting for something that is not there yet is the common case, so a
        # zero-match must still produce a locator to wait on.
        candidates = [self._page.get_by_text(target, exact=False)]
        candidates += [
            self._page.get_by_role(role, name=target, exact=False)
            for role in (
                "alert",
                "status",
                "region",
                "dialog",
                "heading",
                "list",
                "listitem",
                "row",
                "gridcell",
                "option",
                "menuitem",
                "tab",
                "button",
                "link",
                "textbox",
                "combobox",
                "checkbox",
                "radio",
                "slider",
                "progressbar",
                "spinbutton",
                "switch",
                "treeitem",
            )
        ]
        candidates += [
            self._page.get_by_label(target, exact=False),
            self._page.get_by_placeholder(target, exact=False),
            self._page.get_by_title(target, exact=False),
        ]
        waiting = candidates[0]
        for candidate in candidates:
            try:
                if candidate.count():
                    waiting = candidate
                    break
            except Exception:
                continue
        waiting = waiting.first
        if state == "hidden" or state == "detached":
            try:
                if not waiting.count():
                    return self.current_state()  # already gone
            except Exception:
                return self.current_state()
        try:
            waiting.wait_for(state=state, timeout=int(timeout_ms))
        except Exception as exc:
            raise ValueError(
                f"Timed out after {timeout_ms}ms waiting for {target!r} to be "
                f"{state}: {type(exc).__name__}. read_page shows what is there now."
            ) from exc
        return self.current_state()

    def select_option(self, target: str, value: str) -> EnvState:
        dropdown = self._locate(target, roles=("combobox",))
        if dropdown is None:
            raise ValueError(
                f"No dropdown matches {target!r}. read_page lists every select "
                "with its options."
            )
        try:
            dropdown.select_option(value=value)
        except Exception:
            # Models quote the option's visible text more often than its value.
            dropdown.select_option(label=value)
        self._page.wait_for_load_state()
        return self.current_state()

    def set_checked(self, target: str, checked: bool = True) -> EnvState:
        box = self._locate(target, roles=("checkbox", "radio"), text=True)
        if box is None:
            raise ValueError(
                f"No checkbox or radio button matches {target!r}. Call read_page first."
            )
        box.set_checked(bool(checked))
        self._page.wait_for_load_state()
        return self.current_state()

    def seek_media(self, seconds: float, media_index: int = 0) -> EnvState:
        """Jump a <video>/<audio> to an absolute time.

        Dragging a progress bar by eye is the classic thing a vision agent gets
        wrong; setting currentTime is exact to the frame and works on every
        player that uses the native media element. media_index picks which one
        when a page has several.
        """
        for scope in self._scopes():
            try:
                landed = scope.evaluate(
                    """args => {
                        const m = document.querySelectorAll('video, audio')[args.index];
                        if (!m) return null;
                        m.currentTime = args.seconds;
                        return m.currentTime;
                    }""",
                    {"index": int(media_index), "seconds": float(seconds)},
                )
            except Exception:
                continue
            if landed is not None:
                self._page.wait_for_load_state()
                return self.current_state()
        raise ValueError(
            "No <video>/<audio> element on this page to seek. read_page lists "
            "any media it finds with their duration."
        )

    def _type_into_focused(
        self, text: str, press_enter: bool, clear_before_typing: bool
    ) -> None:
        if clear_before_typing:
            if sys.platform == "darwin":
                self.key_combination(["Command", "A"])
            else:
                self.key_combination(["Control", "A"])
            self.key_combination(["Delete"])

        # insert_text writes the whole string in one shot (fires input events,
        # no per-key CDP round trips) instead of typing key-by-key.
        self._page.keyboard.insert_text(text)
        self._page.wait_for_load_state()

        if press_enter:
            self.key_combination(["Enter"])
        self._page.wait_for_load_state()

    def _horizontal_document_scroll(
        self, direction: Literal["left", "right"]
    ) -> EnvState:
        # Scroll by 50% of the viewport size.
        horizontal_scroll_amount = self.screen_size()[0] // 2
        if direction == "left":
            sign = "-"
        else:
            sign = ""
        scroll_argument = f"{sign}{horizontal_scroll_amount}"
        # Scroll using JS.
        self._page.evaluate(f"window.scrollBy({scroll_argument}, 0); ")
        self._page.wait_for_load_state()
        return self.current_state()

    def scroll_document(
        self, direction: Literal["up", "down", "left", "right"]
    ) -> EnvState:
        if direction == "down":
            return self.key_combination(["PageDown"])
        elif direction == "up":
            return self.key_combination(["PageUp"])
        elif direction in ("left", "right"):
            return self._horizontal_document_scroll(direction)
        else:
            raise ValueError("Unsupported direction: ", direction)

    def scroll_at(
        self,
        x: int,
        y: int,
        direction: Literal["up", "down", "left", "right"],
        magnitude: int = 800,
    ) -> EnvState:
        self.highlight_mouse(x, y)

        self._page.mouse.move(x, y)
        self._page.wait_for_load_state()

        dx = 0
        dy = 0
        if direction == "up":
            dy = -magnitude
        elif direction == "down":
            dy = magnitude
        elif direction == "left":
            dx = -magnitude
        elif direction == "right":
            dx = magnitude
        else:
            raise ValueError("Unsupported direction: ", direction)

        self._page.mouse.wheel(dx, dy)
        self._page.wait_for_load_state()
        return self.current_state()

    def wait_5_seconds(self) -> EnvState:
        time.sleep(5)
        return self.current_state()

    def go_back(self) -> EnvState:
        self._page.go_back()
        self._page.wait_for_load_state()
        return self.current_state()

    def go_forward(self) -> EnvState:
        self._page.go_forward()
        self._page.wait_for_load_state()
        return self.current_state()

    def search(self) -> EnvState:
        return self.navigate(self._search_engine_url)

    def navigate(self, url: str) -> EnvState:
        normalized_url = url
        if not normalized_url.startswith(("http://", "https://")):
            normalized_url = "https://" + normalized_url
        self._page.goto(normalized_url, wait_until="domcontentloaded")
        self._page.wait_for_load_state("domcontentloaded")
        self._simulate_human_on_google()
        # Additional wait time to simulate human browsing and avoid bot detection
        print("Waiting 6 seconds for page to settle...")
        time.sleep(5)
        return self.current_state()

    def _simulate_human_on_google(self):
        """Simulates human interaction (random clicks) if we are on the Google home page."""
        try:
            from urllib.parse import urlparse

            parsed_url = urlparse(self._page.url)
            # Check if it's a google domain and the path is empty or just /
            is_google = "google." in parsed_url.netloc
            is_home = parsed_url.path in ["", "/"]

            if is_google and is_home:
                print(
                    f"Simulating human interaction on Google home page ({self._page.url})..."
                )
                # The Google logo is usually around (center_x, 150-300)
                # We'll click in a safe area near it
                width, height = self.screen_size()
                center_x = width // 2

                for _ in range(random.randint(2, 4)):
                    # Random offset from center top area
                    x = center_x + random.randint(-150, 150)
                    y = random.randint(100, 250)

                    self._page.mouse.move(x, y)
                    time.sleep(random.uniform(0.2, 0.5))
                    self._page.mouse.click(x, y)
                    time.sleep(random.uniform(0.5, 1.2))

                print(f"Human-like interaction complete.")
        except Exception as e:
            print(f"Warning: Failed to simulate human interaction: {e}")

    def key_combination(self, keys: list[str]) -> EnvState:
        # Normalize all keys to the Playwright compatible version.
        keys = [PLAYWRIGHT_KEY_MAP.get(k.lower(), k) for k in keys]

        for key in keys[:-1]:
            self._page.keyboard.down(key)

        self._page.keyboard.press(keys[-1])

        for key in reversed(keys[:-1]):
            self._page.keyboard.up(key)

        return self.current_state()

    def drag_and_drop(
        self, x: int, y: int, destination_x: int, destination_y: int
    ) -> EnvState:
        self.highlight_mouse(x, y)
        self._page.mouse.move(x, y)
        self._page.wait_for_load_state()
        self._page.mouse.down()
        self._page.wait_for_load_state()

        self.highlight_mouse(destination_x, destination_y)
        self._page.mouse.move(destination_x, destination_y)
        self._page.wait_for_load_state()
        self._page.mouse.up()
        return self.current_state()

    def current_state(self) -> EnvState:
        self._page.wait_for_load_state()
        # Even if Playwright reports the page as loaded, it may not be so.
        # Add a manual sleep to make sure the page has finished rendering.
        time.sleep(0.5)
        screenshot_bytes = self._page.screenshot(type="png", full_page=False)
        return EnvState(screenshot=screenshot_bytes, url=self._page.url)

    def page_fingerprint(self) -> dict | None:
        page = getattr(self, "_page", None)
        if page is None:
            return None
        # shortcut: DOM text + input values, no screenshot hash — a second
        # screenshot per action is too expensive. Add the hash if DOM text
        # proves too coarse for canvas-only apps.
        return page.evaluate(
            """() => ({
                url: location.href,
                title: document.title,
                text: (document.body ? document.body.innerText : '').slice(0, 4000),
                inputs: Array.from(
                    document.querySelectorAll('input,textarea,select')
                ).map((e) => e.value || e.checked || ''),
            })"""
        )

    def screen_size(self) -> tuple[int, int]:
        # Read live so mid-session window resizes don't skew the 0-1000
        # coordinate mapping. Falls back to last known size if page is gone.
        try:
            w = self._page.evaluate("window.innerWidth")
            h = self._page.evaluate("window.innerHeight")
            if w and h:
                self._screen_size = (w, h)
        except Exception:
            pass
        return self._screen_size

    def highlight_mouse(self, x: int, y: int):
        if not self._highlight_mouse:
            return
        self._page.evaluate(f"""
        () => {{
            const element_id = "playwright-feedback-circle";
            const div = document.createElement('div');
            div.id = element_id;
            div.style.pointerEvents = 'none';
            div.style.border = '4px solid red';
            div.style.borderRadius = '50%';
            div.style.width = '20px';
            div.style.height = '20px';
            div.style.position = 'fixed';
            div.style.zIndex = '9999';
            document.body.appendChild(div);

            div.hidden = false;
            div.style.left = {x} - 10 + 'px';
            div.style.top = {y} - 10 + 'px';

            setTimeout(() => {{
                div.hidden = true;
            }}, 2000);
        }}
    """)
        # Wait a bit for the user to see the cursor.
        time.sleep(1)
