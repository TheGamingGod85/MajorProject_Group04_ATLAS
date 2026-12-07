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
import abc
import pydantic
from typing import Literal


class EnvState(pydantic.BaseModel):
    # The screenshot in PNG format.
    screenshot: bytes
    url: str


class Computer(abc.ABC):
    """Defines an interface for environments."""

    @abc.abstractmethod
    def screen_size(self) -> tuple[int, int]:
        """Returns the screen size of the environment."""

    @abc.abstractmethod
    def open_web_browser(self) -> EnvState:
        """Opens the web browser."""

    @abc.abstractmethod
    def click_at(self, x: int, y: int) -> EnvState:
        """Clicks at a specific x, y  coordinate on the webpage.

        The 'x' and 'y' values are absolute values, scaled to the height and width of the screen.
        """

    @abc.abstractmethod
    def hover_at(self, x: int, y: int) -> EnvState:
        """Hovers at a specific x, y coordinate on the webpage.

        May be used to explore sub-menus that appear on hover.
        The 'x' and 'y' values are absolute values, scaled to the height and width of the screen.
        """

    @abc.abstractmethod
    def type_text_at(
        self,
        x: int,
        y: int,
        text: str,
        press_enter: bool,
        clear_before_typing: bool,
    ) -> EnvState:
        """Types text at a specific x, y coordinate.

        The system automatically presses ENTER after typing. To disable this, set `press_enter` to False.
        The system automatically clears any existing content before typing the specified `text`. To disable this, set `clear_before_typing` to False.
        The 'x' and 'y' values are absolute values, scaled to the height and width of the screen.
        """

    def type_into(
        self,
        target: str,
        text: str,
        press_enter: bool,
        clear_before_typing: bool,
    ) -> EnvState:
        """Types text into a form field found by placeholder, label, or name.

        Unlike type_text_at this does not depend on screen coordinates, so it
        survives window resizes. Falls back to a NotImplementedError for
        environments without DOM access.
        """
        raise NotImplementedError(
            "type_into is not implemented for this environment; use type_text_at."
        )

    # ------------------------------------------------------------------
    # DOM access (Default implementations raise NotImplementedError)
    # ------------------------------------------------------------------

    def read_page(self, max_chars: int = 4000) -> str:
        """Return the page's text and its interactive elements as plain text.

        Reading the DOM beats reading pixels: no coordinates to guess, no
        screenshot tokens. Raises NotImplementedError without DOM access.
        """
        raise NotImplementedError(
            "read_page is not implemented for this environment; read the screenshot."
        )

    def click_element(self, target: str, fraction: float | None = None) -> EnvState:
        """Click the element named by its visible text or accessible name.

        `fraction` (0.0–1.0) aims at that point along the element instead of
        its centre — the only reliable way to hit a slider or progress bar.
        """
        raise NotImplementedError(
            "click_element is not implemented for this environment; use click_at."
        )

    def select_option(self, target: str, value: str) -> EnvState:
        """Choose an option in the dropdown named by its label."""
        raise NotImplementedError(
            "select_option is not implemented for this environment."
        )

    def set_checked(self, target: str, checked: bool = True) -> EnvState:
        """Tick or clear the checkbox / radio button named by its label."""
        raise NotImplementedError(
            "set_checked is not implemented for this environment."
        )

    def click_ref(self, ref: str) -> EnvState:
        """Click the control that read_page numbered `ref` (e.g. "L7").

        The escape hatch for controls with no searchable name — icon-only
        buttons, glyphs, repeated row actions.
        """
        raise NotImplementedError(
            "click_ref is not implemented for this environment; use click_at."
        )

    def wait_for_element(
        self, target: str, state: str = "visible", timeout_ms: int = 10000
    ) -> EnvState:
        """Wait for a named element to reach `state`.

        `state` is Playwright's vocabulary: attached, detached, visible, hidden.
        """
        raise NotImplementedError(
            "wait_for_element is not implemented for this environment."
        )

    def seek_media(self, seconds: float, media_index: int = 0) -> EnvState:
        """Jump a <video>/<audio> element to an absolute time in seconds."""
        raise NotImplementedError("seek_media is not implemented for this environment.")

    @abc.abstractmethod
    def scroll_document(
        self, direction: Literal["up", "down", "left", "right"]
    ) -> EnvState:
        """Scrolls the entire webpage "up", "down", "left" or "right" based on direction."""

    @abc.abstractmethod
    def scroll_at(
        self,
        x: int,
        y: int,
        direction: Literal["up", "down", "left", "right"],
        magnitude: int,
    ) -> EnvState:
        """Scrolls up, down, right, or left at a x, y coordinate by magnitude.

        The 'x' and 'y' values are absolute values, scaled to the height and width of the screen.
        """

    @abc.abstractmethod
    def wait_5_seconds(self) -> EnvState:
        """Waits for 5 seconds to allow unfinished webpage processes to complete."""

    @abc.abstractmethod
    def go_back(self) -> EnvState:
        """Navigates back to the previous webpage in the browser history."""

    @abc.abstractmethod
    def go_forward(self) -> EnvState:
        """Navigates forward to the next webpage in the browser history."""

    @abc.abstractmethod
    def search(self) -> EnvState:
        """Directly jumps to a search engine home page.

        Used when you need to start with a search. For example, this is used when
        the current website doesn't have the information needed or because a new
        task is being started.
        """

    @abc.abstractmethod
    def navigate(self, url: str) -> EnvState:
        """Navigates directly to a specified URL."""

    @abc.abstractmethod
    def key_combination(self, keys: list[str]) -> EnvState:
        """Presses keyboard keys and combinations, such as "control+c" or "enter"."""

    @abc.abstractmethod
    def drag_and_drop(
        self, x: int, y: int, destination_x: int, destination_y: int
    ) -> EnvState:
        """Drag and drop an element from a x, y coordinate to a destination destination_y, destination_x coordinate.
        The 'x', 'y', 'destination_y' and 'destination_x' values are absolute values, scaled to the height and width of the screen.
        """

    @abc.abstractmethod
    def current_state(self) -> EnvState:
        """Returns the current state of the current webpage."""

    def page_fingerprint(self) -> dict | None:
        """A cheap snapshot of what the page shows, for outcome verification.

        URL alone is too weak (most clicks keep the URL) and a screenshot per
        action is too expensive. Computers that cannot provide one return None,
        which makes verification ``inconclusive`` rather than guessing.
        """
        return None

    # ------------------------------------------------------------------
    # Tab Management (Default implementations raise NotImplementedError)
    # ------------------------------------------------------------------

    def open_new_tab(self, url: str = "") -> EnvState:
        """Open a new browser tab and make it active."""
        raise NotImplementedError(
            "Multi-tab support is not implemented for this environment."
        )

    def switch_to_tab(self, index: int) -> EnvState:
        """Switch the active tab to the given 0-based index."""
        raise NotImplementedError(
            "Multi-tab support is not implemented for this environment."
        )

    def close_tab(self, index: int) -> EnvState:
        """Close the tab at the given 0-based index."""
        raise NotImplementedError(
            "Multi-tab support is not implemented for this environment."
        )

    def open_new_window(self, url: str = "") -> EnvState:
        """Replace the browser window with a fresh one.

        Environments that cannot own a window fall back to a new tab, which is
        the same visible result without closing anything.
        """
        return self.open_new_tab(url)

    def get_tabs(self) -> list[dict]:
        """Return a list of dicts describing all open tabs."""
        return []
