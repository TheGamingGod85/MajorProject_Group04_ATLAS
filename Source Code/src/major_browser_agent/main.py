import os
import queue
import sys
import threading
from dotenv import load_dotenv

load_dotenv()

# This project folder is shared between a Windows and a Linux checkout, so
# PLAYWRIGHT_BROWSERS_PATH in .env points at a Windows drive letter (`D:/...`)
# that does not exist on Linux (and vice versa). Clear an unusable path so
# Playwright falls back to its per-OS default cache instead of failing to
# launch Chromium on the "other" operating system.
_browsers_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
if _browsers_path and not os.path.isdir(_browsers_path):
    os.environ.pop("PLAYWRIGHT_BROWSERS_PATH", None)
# OLLAMA_HOST is commonly set to the server's bind address (0.0.0.0); the
# client can't dial that on Windows (WinError 10049), so use loopback instead.
# Must run before `import ollama` — its module-level client reads the env once.
if "0.0.0.0" in os.environ.get("OLLAMA_HOST", ""):
    os.environ["OLLAMA_HOST"] = os.environ["OLLAMA_HOST"].replace(
        "0.0.0.0", "127.0.0.1"
    )

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich import box

from .computers import BrowserbaseComputer, PlaywrightComputer, WindowsAutomationComputer
from .executor import Executor
from .os_detect import is_linux
from .terminal import TerminalExecutor as OsExecutor
from .desktop import DesktopExecutor
from .planner import Planner
from .core import (
    ApprovalPolicy,
    AtlasCore,
    TaskOptions,
    TaskResult,
    WindowsAutomationVerifier,
)
from .providers import (
    DEFAULT_OLLAMA_LOCAL_EXECUTOR_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    OpenRouterFailoverModel,
    export_provider_secrets,
    get_custom_api_key,
    list_models,
    resolve_custom_base_url,
)
from .settings_store import apply_saved, export_secrets
import questionary
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

try:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
except ImportError:
    ChatNVIDIA = None

console = Console()
PLAYWRIGHT_SCREEN_SIZE = (1440, 1080)

# ---------------------------------------------------------------------------
# Default settings — all overridable via .env or the /options command
# ---------------------------------------------------------------------------
DEFAULTS = {
    "planner_provider": "openrouter",
    "executor_provider": "ollama",
    "model": DEFAULT_OPENROUTER_MODEL,  # Planner model (conversational + planning)
    "executor_model": DEFAULT_OLLAMA_LOCAL_EXECUTOR_MODEL,  # Browser-Executor model (local Ollama vision)
    "custom_endpoint_url": "",
    "env": "playwright",
    "initial_url": "https://www.google.com",
    "profile_path": None,
    "headless": False,
    "highlight_mouse": False,
    "max_iterations": 10,
    "keep_alive": "30m",
    "browser_vision_mode": "tree_first",
    "windows_automation_enabled": True,
    "windows_vision_permission": "ask",
    "windows_capture_scope": "window",
    "allow_local_shell": False,
    "bypass_permissions": False,
    "voice_provider": "local",
    "nvidia_voice_model": "nvidia/parakeet-tdt-0.6b-v2",
}

OPTION_LABELS = {
    "model": "Planner model (OpenRouter / Ollama / NVIDIA)",
    "executor_model": "Browser-Executor model (vision-capable)",
    "env": "Browser environment  (playwright / edge / browserbase)",
    "initial_url": "Initial URL",
    "profile_path": "Profile path  (auto-set for 'edge', blank = fresh session)",
    "headless": "Headless mode        (true / false)",
    "highlight_mouse": "Highlight mouse      (true / false)",
    "allow_local_shell": "Allow local shell    (true / false, no sandbox)",
    "max_iterations": "Max Browser-Executor iterations (number)",
    "keep_alive": "Ollama GPU keep-alive (e.g. 30m, 1h, -1 = forever)",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_default_edge_profile_path() -> str:
    """Returns the default Edge User Data directory for the current Windows user."""
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    return os.path.join(local_app_data, "Microsoft", "Edge", "User Data")


def load_settings(user_id: int | None = None) -> dict:
    """Build settings dict: hard defaults → .env overrides → this user's saved overrides."""
    s = DEFAULTS.copy()
    if os.environ.get("PLANNER_PROVIDER"):
        s["planner_provider"] = os.environ["PLANNER_PROVIDER"].strip().lower()
    if os.environ.get("EXECUTOR_PROVIDER"):
        s["executor_provider"] = os.environ["EXECUTOR_PROVIDER"].strip().lower()
    if os.environ.get("PLANNER_MODEL"):
        s["model"] = os.environ["PLANNER_MODEL"]
    elif os.environ.get("OPENROUTER_MODEL") and s["planner_provider"] == "openrouter":
        s["model"] = os.environ["OPENROUTER_MODEL"]
    elif os.environ.get("OLLAMA_MODEL") and s["planner_provider"] == "ollama":
        s["model"] = os.environ["OLLAMA_MODEL"]
    if os.environ.get("EXECUTOR_MODEL"):
        s["executor_model"] = os.environ["EXECUTOR_MODEL"]
    elif os.environ.get("OLLAMA_EXECUTOR_MODEL") and s["executor_provider"] == "ollama":
        s["executor_model"] = os.environ["OLLAMA_EXECUTOR_MODEL"]
    if os.environ.get("BROWSER_ENV") in ("playwright", "browserbase", "edge"):
        s["env"] = os.environ["BROWSER_ENV"]
    if os.environ.get("CHROME_PROFILE_PATH"):
        s["profile_path"] = os.environ["CHROME_PROFILE_PATH"]
    if os.environ.get("INITIAL_URL"):
        s["initial_url"] = os.environ["INITIAL_URL"]
    if os.environ.get("PLAYWRIGHT_HEADLESS", "").lower() == "true":
        s["headless"] = True
    if os.environ.get("HIGHLIGHT_MOUSE", "").lower() == "true":
        s["highlight_mouse"] = True
    if os.environ.get("MAX_ITERATIONS", "").isdigit():
        s["max_iterations"] = int(os.environ["MAX_ITERATIONS"])
    if os.environ.get("OLLAMA_KEEP_ALIVE"):
        s["keep_alive"] = os.environ["OLLAMA_KEEP_ALIVE"]
    if os.environ.get("CUSTOM_ENDPOINT_URL"):
        s["custom_endpoint_url"] = os.environ["CUSTOM_ENDPOINT_URL"].strip()
    if os.environ.get("BROWSER_VISION_MODE", "").strip().lower() in (
        "tree_first",
        "tree_ask",
        "always",
    ):
        s["browser_vision_mode"] = os.environ["BROWSER_VISION_MODE"].strip().lower()
    if os.environ.get("WINDOWS_AUTOMATION_ENABLED"):
        s["windows_automation_enabled"] = (
            os.environ["WINDOWS_AUTOMATION_ENABLED"].strip().lower()
            in ("1", "true", "yes", "on")
        )
    if os.environ.get("WINDOWS_VISION_PERMISSION", "").strip().lower() in (
        "ask",
        "always",
        "never",
    ):
        s["windows_vision_permission"] = (
            os.environ["WINDOWS_VISION_PERMISSION"].strip().lower()
        )
    if os.environ.get("WINDOWS_CAPTURE_SCOPE", "").strip().lower() in (
        "window",
        "desktop",
    ):
        s["windows_capture_scope"] = os.environ["WINDOWS_CAPTURE_SCOPE"].strip().lower()
    if os.environ.get("ATLAS_ALLOW_LOCAL_SHELL", "").lower() == "true":
        s["allow_local_shell"] = True
    if os.environ.get("VOICE_PROVIDER") in ("local", "nvidia", "off"):
        s["voice_provider"] = os.environ["VOICE_PROVIDER"]
    if os.environ.get("NVIDIA_VOICE_MODEL"):
        s["nvidia_voice_model"] = os.environ["NVIDIA_VOICE_MODEL"]
    if s["env"] == "edge" and not s["profile_path"]:
        s["profile_path"] = get_default_edge_profile_path()
    # Saved from the Settings page — wins over .env, and secrets (e.g. Browserbase
    # & OpenRouter keys) are re-exported so modules reading os.environ see them.
    apply_saved(s, user_id)
    export_secrets(user_id)
    export_provider_secrets()
    return s


def _bool_display(val: bool) -> str:
    return "[green]on[/green]" if val else "[dim]off[/dim]"


def show_banner(settings: dict):
    """Print a welcome banner with current active settings."""
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column("Setting", style="dim")
    table.add_column("Value", style="cyan bold")

    env_display = settings["env"]
    if settings["env"] == "edge":
        env_display = "edge  [dim](Microsoft Edge — persistent profile)[/dim]"

    table.add_row(
        "Planner model",
        f"{settings['model']} [dim]({settings.get('planner_provider', 'ollama')})[/dim]",
    )
    table.add_row(
        "Browser-Executor model",
        f"{settings['executor_model']} [dim]({settings.get('executor_provider', 'ollama')})[/dim]",
    )
    table.add_row("Environment", env_display)
    table.add_row("Initial URL", settings["initial_url"])
    table.add_row("Profile", settings["profile_path"] or "[dim]fresh session[/dim]")
    table.add_row("Headless", _bool_display(settings["headless"]))
    table.add_row("Max iterations", str(settings["max_iterations"]))
    table.add_row("GPU keep-alive", settings["keep_alive"])

    console.print()
    console.print(
        Panel(
            table,
            title="[bold white]Computer Use Agent[/bold white]",
            subtitle="[dim]Type a task to begin  •  /help for commands[/dim]",
            border_style="bright_blue",
            padding=(1, 2),
        )
    )
    console.print()


def show_help():
    """Print the /help reference card."""
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("Command", style="bold yellow", min_width=18)
    table.add_column("Description")

    table.add_row("/options", "View and change settings (model, env, profile, …)")
    table.add_row("/reset", "Close the browser and start a fresh session")
    table.add_row("/status", "Show current settings and session state")
    table.add_row("/memory", "Print the current contents of memory/remember.md")
    table.add_row("/help", "Show this help card")
    table.add_row("exit / quit", "Close the browser and exit")

    console.print()
    console.print(Panel(table, title="[bold]Commands[/bold]", border_style="dim"))
    console.print()


def show_status(settings: dict, session_active: bool):
    """Print current settings and whether a browser session is running."""
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column("Setting", style="dim")
    table.add_column("Value", style="cyan")

    for key, label in OPTION_LABELS.items():
        val = settings[key]
        if isinstance(val, bool):
            display = _bool_display(val)
        elif val is None:
            display = "[dim]not set[/dim]"
        else:
            display = str(val)
        table.add_row(label.split("(")[0].strip(), display)

    session_str = "[green]● active[/green]" if session_active else "[dim]○ none[/dim]"
    table.add_row("Browser session", session_str)

    console.print()
    console.print(Panel(table, title="[bold]Current Status[/bold]", border_style="dim"))
    console.print()


def run_options_menu(settings: dict) -> dict:
    """
    Interactive /options menu.
    Shows numbered list of settings; user picks one to change, or 0 to exit.
    Returns the (potentially modified) settings dict.
    """
    keys = list(OPTION_LABELS.keys())

    while True:
        console.print()
        table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
        table.add_column("#", style="bold yellow", justify="right", min_width=3)
        table.add_column("Setting", min_width=40)
        table.add_column("Current value", style="cyan")

        for i, key in enumerate(keys, start=1):
            val = settings[key]
            if isinstance(val, bool):
                display = _bool_display(val)
            elif val is None:
                display = "[dim]not set[/dim]"
            else:
                display = str(val)
            table.add_row(str(i), OPTION_LABELS[key], display)

        table.add_row("0", "[dim]Done — back to chat[/dim]", "")
        console.print(
            Panel(table, title="[bold]Options[/bold]", border_style="bright_blue")
        )

        choice = Prompt.ask("\n[yellow]Pick a number to change[/yellow]", default="0")

        if choice == "0" or choice.lower() in ("", "done", "back"):
            break

        if not choice.isdigit() or int(choice) < 1 or int(choice) > len(keys):
            console.print("[red]Invalid choice.[/red]")
            continue

        key = keys[int(choice) - 1]
        current = settings[key]

        if isinstance(current, bool):
            settings[key] = Confirm.ask(
                f"  [cyan]{OPTION_LABELS[key]}[/cyan]",
                default=current,
            )
        elif key == "max_iterations":
            raw = Prompt.ask(
                f"  [cyan]{OPTION_LABELS[key]}[/cyan]", default=str(current)
            )
            if raw.isdigit():
                settings[key] = int(raw)
            else:
                console.print("[red]Must be a whole number. Not changed.[/red]")
        elif key == "env":
            raw = Prompt.ask(
                f"  [cyan]{OPTION_LABELS[key]}[/cyan]",
                choices=["playwright", "edge", "browserbase"],
                default=current,
            )
            settings[key] = raw
            if raw == "edge" and not settings.get("profile_path"):
                settings["profile_path"] = get_default_edge_profile_path()
                console.print(
                    f"  [dim]Auto-set profile path: {settings['profile_path']}[/dim]"
                )
        elif key in ("model", "executor_model"):
            provider_key = "planner_provider" if key == "model" else "executor_provider"
            current_provider = settings.get(provider_key, "openrouter" if key == "model" else "ollama")

            console.print(f"\n  [cyan]Changing {OPTION_LABELS[key]}[/cyan]")

            provider_labels = {
                "openrouter": "OpenRouter (Free / Cloud)",
                "ollama": "Ollama (Local & Cloud)",
                "nvidia": "NVIDIA NIM (Cloud)",
                "custom": "Custom Endpoint (OpenAI-compatible)",
            }
            provider_choice = questionary.select(
                "Choose Provider:",
                choices=list(provider_labels.values()),
                default=provider_labels.get(current_provider, provider_labels["ollama"]),
            ).ask()

            if not provider_choice:
                continue  # user cancelled

            provider_name = next(
                (k for k, v in provider_labels.items() if v == provider_choice),
                "ollama",
            )

            endpoint_url = settings.get("custom_endpoint_url") or ""
            if provider_name == "custom":
                endpoint_url = Prompt.ask(
                    "  [cyan]Custom Endpoint URL (e.g. http://localhost:1234/v1)[/cyan]",
                    default=endpoint_url,
                ).strip()
                settings["custom_endpoint_url"] = endpoint_url

            with console.status(f"Fetching {provider_name} models...", spinner="dots"):
                fetched_models, fetch_err = list_models(
                    provider_name,
                    refresh=True,
                    endpoint_url=endpoint_url if provider_name == "custom" else None,
                )
            if fetch_err:
                console.print(f"  [yellow]{fetch_err}[/yellow]")

            available_models = [m["id"] for m in fetched_models]
            custom_option = "<Type Custom Model Name>"
            choices = available_models + [custom_option]

            selected_model = questionary.select(
                f"Choose a model ({len(available_models)} available):",
                choices=choices,
                use_indicator=True,
            ).ask()

            if not selected_model:
                continue  # cancelled

            if selected_model == custom_option:
                selected_model = Prompt.ask(
                    f"  [cyan]Enter custom model name[/cyan]", default=current or ""
                )

            settings[key] = selected_model.strip()
            settings[provider_key] = provider_name
        else:
            raw = Prompt.ask(
                f"  [cyan]{OPTION_LABELS[key]}[/cyan]",
                default=current or "",
            )
            settings[key] = (
                raw.strip() or None if key == "profile_path" else raw.strip()
            )

        console.print(f"  [green]OK Updated.[/green]")

    console.print()
    return settings


# ---------------------------------------------------------------------------
# Browser / model factories
# ---------------------------------------------------------------------------


def build_model(
    provider: str,
    model_name: str,
    keep_alive: str,
    *,
    role: str = "planner",
    requires_vision: bool = False,
    custom_endpoint_url: Optional[str] = None,
    custom_api_key: Optional[str] = None,
):
    prov = (provider or "ollama").strip().lower()
    if prov == "openrouter":
        return OpenRouterFailoverModel(
            model_name=model_name or DEFAULT_OPENROUTER_MODEL,
            role=role,
            requires_vision=requires_vision,
            temperature=0,
        )
    if prov == "nvidia":
        if not ChatNVIDIA:
            raise ImportError("langchain-nvidia-ai-endpoints is not installed")
        return ChatNVIDIA(
            model=model_name,
            temperature=0,
        )
    if prov == "custom":
        base_url = resolve_custom_base_url(
            custom_endpoint_url or os.environ.get("CUSTOM_ENDPOINT_URL", "")
        )
        if not base_url:
            raise ValueError(
                "Custom Endpoint URL is not set. Add it in Settings → Models."
            )
        api_key = (custom_api_key or get_custom_api_key() or "not-needed").strip()
        return ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
            temperature=0,
            reasoning_effort="none",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    return ChatOllama(
        model=model_name,
        temperature=0,
        reasoning=False,
        keep_alive=keep_alive,
    )


def build_computer(settings: dict):
    env = settings["env"]

    if env == "edge":
        profile = settings["profile_path"] or get_default_edge_profile_path()
        return PlaywrightComputer(
            screen_size=PLAYWRIGHT_SCREEN_SIZE,
            initial_url=settings["initial_url"],
            highlight_mouse=settings["highlight_mouse"],
            user_data_dir=profile,
            channel="msedge",
        )
    elif env == "playwright":
        return PlaywrightComputer(
            screen_size=PLAYWRIGHT_SCREEN_SIZE,
            initial_url=settings["initial_url"],
            highlight_mouse=settings["highlight_mouse"],
            user_data_dir=settings["profile_path"],
        )
    elif env == "browserbase":
        return BrowserbaseComputer(
            screen_size=PLAYWRIGHT_SCREEN_SIZE,
            initial_url=settings["initial_url"],
        )
    else:
        raise ValueError(f"Unknown environment: {env}")


# ---------------------------------------------------------------------------
# Session — owns the browser lifetime and the Planner+Browser-Executor stack
# ---------------------------------------------------------------------------


class Session:
    """Owns the live browser, Browser-Executor, Windows Automation, and Planner for the current session."""

    def __init__(self, settings: dict):
        self._settings = settings
        self._core: AtlasCore | None = None
        self._windows_core: AtlasCore | None = None
        self._planner: Planner | None = None
        self._active = False
        self._backend_lock = threading.RLock()
        self._user_id: int | None = None
        self._chat_id: int | None = None
        #: Verification of the most recent turn, read by the bridge after chat.
        self._last_verification: dict | None = None
        # Turns replayed from a stored chat, applied when the planner is built.
        self._history: list[tuple[str, str]] = []

    def set_user(self, user_id: int | None) -> None:
        """Attribute tasks scheduled from chat to the signed-in user."""
        self._user_id = user_id
        if self._planner is not None:
            self._planner._schedule_user_id = user_id

    def set_chat(self, chat_id: int | None) -> None:
        """Keep graph rows in the same chat as the message that started them.

        A different chat means a different sandbox: shell state, files and
        chat-scoped approvals never carry over. A scheduled run gets a fresh
        chat id, so it gets a fresh sandbox too.
        """
        changed = chat_id != self._chat_id
        self._chat_id = chat_id
        if self._planner is not None:
            self._planner._chat_id = chat_id
            executor = getattr(self._planner, "_os_executor", None)
            if changed and executor is not None:
                executor.restart_sandbox()
            desktop = getattr(self._planner, "_desktop_executor", None)
            if changed and desktop is not None:
                desktop.clear_grants()
            browser = getattr(self._planner, "_executor", None)
            if changed and browser is not None:
                browser.clear_grants()

    def load_history(self, turns: list[tuple[str, str]]) -> None:
        """Replay a stored chat into the next planner that answers."""
        self._history = list(turns)
        if self._planner is not None:
            self._replay_history()

    def _replay_history(self) -> None:
        if self._planner is None:
            return
        self._planner._conversation = []
        for role, text in self._history:
            self.add_to_conversation(role, text)

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def core(self) -> AtlasCore | None:
        return self._core

    @property
    def windows_core(self) -> AtlasCore | None:
        return self._windows_core

    @property
    def computer(self):
        return self._core.computer if self._core else None

    @property
    def executor(self):
        return self._core.executor if self._core else None

    @property
    def _computer(self):
        return self.computer

    @property
    def _executor(self):
        return self.executor

    @staticmethod
    def _build_os_executor_static(
        planner_model,
        sandbox_mount: str | None = None,
        allow_local: bool = False,
    ):
        if not is_linux():
            return None
        try:
            return OsExecutor(
                model=planner_model,
                sandbox_mount=sandbox_mount,
                allow_local=allow_local,
            )
        except Exception as exc:
            console.print(f"[yellow]OS-Executor unavailable: {exc}[/yellow]")
            return None

    @staticmethod
    def _build_os_executor(
        planner_model,
        sandbox_mount: str | None = None,
        allow_local: bool = False,
    ):
        return Session._build_os_executor_static(
            planner_model, sandbox_mount=sandbox_mount, allow_local=allow_local
        )

    @staticmethod
    def _build_desktop_executor_static(planner_model):
        """The CUA desktop backend, or None if cua-driver is not installed.

        Built on every host: `DesktopExecutor` reports a headless or missing
        driver as an unavailable task result, which is more useful to the
        Planner than a silently absent backend.
        """
        try:
            return DesktopExecutor(model=planner_model)
        except Exception as exc:
            console.print(f"[yellow]Desktop-Executor unavailable: {exc}[/yellow]")
            return None

    @staticmethod
    def _build_windows_core_static(
        settings: dict,
        planner_model=None,
    ) -> AtlasCore | None:
        if sys.platform != "win32":
            return None
        if not settings.get("windows_automation_enabled", True):
            return None
        try:
            exec_provider = settings.get("executor_provider", "ollama")
            exec_model_name = settings.get("executor_model", "qwen3-vl:8b")
            win_model = build_model(
                exec_provider,
                exec_model_name,
                settings.get("keep_alive", "30m"),
                role="executor",
                requires_vision=settings.get("windows_vision_permission", "ask") != "never",
                custom_endpoint_url=settings.get("custom_endpoint_url"),
            )
        except Exception:
            win_model = planner_model
        if win_model is None:
            return None
        try:
            policy = ApprovalPolicy()
            computer = WindowsAutomationComputer(
                capture_scope=settings.get("windows_capture_scope", "window"),
                approver_callback=policy.check,
            )
            win_exec = Executor(
                computer=computer,
                model=win_model,
                vision_mode="tree_first",
                executor_name="Windows-Automation",
                vision_permission_provider=lambda: settings.get(
                    "windows_vision_permission", "ask"
                ),
            )
            win_core = AtlasCore(
                computer=computer,
                executor=win_exec,
                model=win_model,
                settings=settings,
                policy=policy,
                verifier=WindowsAutomationVerifier(),
            )
            win_core.start()
            return win_core
        except Exception as exc:
            console.print(f"[yellow]Windows Automation unavailable: {exc}[/yellow]")
            return None

    def _start(self):
        self._ensure_planner(
            needs_browser=True,
            needs_terminal=True,
            needs_windows=True,
            needs_desktop=True,
        )

    def _ensure_backend(self, backend: str) -> None:
        """On-demand backend initializer called when Planner picks a backend dynamically."""
        if backend == "browser":
            self._ensure_planner(
                needs_browser=True,
                needs_terminal=False,
                needs_windows=False,
                needs_desktop=False,
            )
        elif backend == "terminal":
            self._ensure_planner(
                needs_browser=False,
                needs_terminal=True,
                needs_windows=False,
                needs_desktop=False,
            )
        elif backend == "windows_automation":
            self._ensure_planner(
                needs_browser=False,
                needs_terminal=False,
                needs_windows=True,
                needs_desktop=False,
            )
        elif backend == "desktop":
            self._ensure_planner(
                needs_browser=False,
                needs_terminal=False,
                needs_windows=False,
                needs_desktop=True,
            )

    def _ensure_planner(
        self,
        needs_browser: bool = True,
        needs_terminal: bool = True,
        needs_windows: bool = False,
        needs_desktop: bool = False,
    ):
        with self._backend_lock:
            if self._planner is None:
                planner_model = build_model(
                    self._settings.get("planner_provider", "openrouter"),
                    self._settings["model"],
                    self._settings["keep_alive"],
                    role="planner",
                    requires_vision=False,
                    custom_endpoint_url=self._settings.get("custom_endpoint_url"),
                )
                desktop_exec = (
                    self._build_desktop_executor_static(planner_model)
                    if needs_desktop
                    else None
                )
                self._planner = Planner(
                    executor=None,
                    model=planner_model,
                    max_iterations=self._settings["max_iterations"],
                    os_executor=None,
                    desktop_executor=desktop_exec,
                    windows_core=None,
                    backend_ensurer=self._ensure_backend,
                )
                self._planner._schedule_user_id = self._user_id
                self._planner._chat_id = self._chat_id
                if self._history:
                    self._replay_history()

            planner_model = self._planner._model

            if needs_browser and self._core is None:
                # Construct lazily without calling start() yet — AtlasCore.execute_task
                # calls start() on the first real browser step so conversational or
                # non-browser tasks never open Chromium unnecessarily.
                core = AtlasCore(settings=self._settings)
                self._core = core
                self._planner._executor = core
                self._planner._core = core

            if needs_terminal and self._planner._os_executor is None:
                self._planner._os_executor = self._build_os_executor_static(
                    planner_model,
                    sandbox_mount=self._settings.get("sandbox_mount"),
                    allow_local=bool(self._settings.get("allow_local_shell", False)),
                )

            if needs_windows and self._windows_core is None:
                win_core = self._build_windows_core_static(
                    self._settings, planner_model=planner_model
                )
                self._windows_core = win_core
                self._planner._windows_core = win_core

            if needs_desktop and getattr(self._planner, "_desktop_executor", None) is None:
                self._planner._desktop_executor = self._build_desktop_executor_static(
                    planner_model
                )

            self._active = True

    @staticmethod
    def _routing_needs(parsed) -> tuple[bool, bool, bool]:
        kind = parsed.kind
        needs_browser = kind in ("browser", "mixed")
        needs_terminal = kind in ("os", "mixed")
        needs_windows = kind in ("windows_automation", "mixed")
        for a in parsed.step_agents:
            if a in ("os", "terminal"):
                needs_terminal = True
            if a in ("windows_automation", "windows", "cua", "desktop"):
                needs_windows = True
            if a == "browser":
                needs_browser = True
        if (
            not needs_browser
            and not needs_terminal
            and not needs_windows
            and kind != "conversation"
        ):
            needs_browser = True
            needs_terminal = True
            needs_windows = True
        return needs_browser, needs_terminal, needs_windows

    def execute_task(self, task: str, options: TaskOptions | None = None) -> TaskResult:
        """Route a task directly to ATLAS Core (bypasses conversational planner)."""
        from .understanding import understand

        parsed = understand(task)
        needs_browser, needs_terminal, needs_windows = self._routing_needs(parsed)
        if not needs_browser and not needs_terminal and not needs_windows:
            needs_browser = True
        self._ensure_planner(
            needs_browser=needs_browser,
            needs_terminal=needs_terminal,
            needs_windows=needs_windows,
        )
        if parsed.kind == "windows_automation" and self._windows_core is not None:
            return self._windows_core.execute_task(task, options=options)
        if parsed.kind == "os":
            return self._planner.run(task).get("summary", "")
        if self._core is not None and parsed.kind == "browser":
            return self._core.execute_task(task, options=options)
        return self._planner.run(task).get("summary", "")  # fallback

    def chat(self, message: str) -> str:
        """Route a message through the Planner.

        Backends start lazily, so a greeting or a plain question replies without
        opening a browser or a sandbox; the first real browser/terminal/desktop
        step does.
        """
        from .understanding import understand

        parsed = understand(message)
        needs_browser, needs_terminal, needs_windows = self._routing_needs(parsed)
        self._ensure_planner(
            needs_browser=needs_browser,
            needs_terminal=needs_terminal,
            needs_windows=needs_windows,
        )
        reply = self._planner.chat(message)
        self._last_verification = getattr(
            self._planner, "_last_verification", None
        )
        return reply

    @property
    def last_verification(self) -> dict | None:
        """Verdict for the most recent turn: {status, details, backend}."""
        return self._last_verification

    def note(self, text: str) -> bool:
        """Feed a message typed mid-task into the running Planner. False = no planner yet."""
        if self._planner is None:
            return False
        self._planner.inject(text)
        return True

    def take_pending(self) -> str | None:
        """Mid-task notes nobody has consumed yet (joined), or None."""
        if self._planner is None:
            return None
        notes = self._planner.take_pending()
        return "\n".join(notes) if notes else None

    def stop(self) -> None:
        """Cooperatively cancel the in-flight chat; no-op when idle."""
        if self._active:
            if self._planner is not None:
                self._planner.request_stop()
            if self._core is not None:
                self._core.request_stop()
            if self._windows_core is not None:
                self._windows_core.request_stop()

    def clear_stop(self) -> None:
        """Forget a previous stop so the next queued task runs normally."""
        if self._active:
            if self._planner is not None:
                self._planner.clear_stop()
            if self._core is not None:
                self._core.clear_stop()
            if self._windows_core is not None:
                self._windows_core.clear_stop()

    def is_stopped(self) -> bool:
        return self._active and self._planner is not None and self._planner.is_stopped()

    def show_memory(self):
        """Print the current memory file contents."""
        from pathlib import Path

        path = Path("memory/remember.md")
        if path.exists():
            console.print(
                Panel(
                    path.read_text(encoding="utf-8"),
                    title="[bold]memory/remember.md[/bold]",
                    border_style="dim",
                )
            )
        else:
            console.print("[dim]Memory file not found.[/dim]")

    def clear_conversation(self):
        if self._planner is not None and hasattr(self._planner, '_conversation'):
            self._planner._conversation = []
        if self._planner is not None and hasattr(self._planner, 'clear_stop'):
            self._planner.clear_stop()
        if self._core is not None and hasattr(self._core, 'clear_stop'):
            self._core.clear_stop()

    def add_to_conversation(self, role: str, content: str):
        if self._planner is None:
            return
        try:
            from langchain_core.messages import HumanMessage, AIMessage
            if role == 'user':
                if hasattr(self._planner, '_conversation'):
                    self._planner._conversation.append(HumanMessage(content=content))
            elif role == 'assistant':
                if hasattr(self._planner, '_conversation'):
                    self._planner._conversation.append(AIMessage(content=content))
        except Exception:
            pass

    def close(self):
        if self._planner is not None:
            self._planner.close()
        if self._core is not None:
            self._core.close()
        if self._windows_core is not None:
            self._windows_core.close()
        self._active = False
        self._planner = None
        self._core = None
        self._windows_core = None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main():
    settings = load_settings()
    show_banner(settings)

    session = Session(settings)

    # Plain prompts go here; the worker runs them one at a time. While a task
    # is running, prompts are injected into it instead (see Session.note).
    tasks: queue.Queue = queue.Queue()
    busy = threading.Event()  # True while the worker is inside session.chat()
    stopping = threading.Event()  # set on exit so teardown noise stays quiet

    def run_tasks():
        while True:
            msg = tasks.get()
            if msg is None:
                return
            busy.set()
            try:
                while True:
                    response = session.chat(msg)
                    console.print(f"\n[bold white]Assistant:[/bold white] {response}\n")
                    # From here on the input loop queues instead of injecting,
                    # so sweep anything that arrived during the last step.
                    busy.clear()
                    msg = session.take_pending()
                    if msg is None:
                        break
                    busy.set()
                    console.print("[dim]↳ handling your note…[/dim]")
            except Exception as exc:
                if not stopping.is_set():
                    console.print_exception()
                    console.print(f"\n[red]Error:[/red] {exc}\n")
            finally:
                busy.clear()

    threading.Thread(target=run_tasks, daemon=True, name="agent-worker").start()

    try:
        while True:
            prompt = "[bold bright_blue]>[/bold bright_blue]"
            if busy.is_set():
                prompt += " [dim](task running)[/dim]"
            try:
                raw = console.input(prompt + " ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Exiting…[/dim]")
                break

            if not raw:
                continue

            cmd = raw.lower()

            if cmd in ("exit", "quit", "/exit", "/quit"):
                console.print("[dim]Closing session…[/dim]")
                break

            elif cmd in ("/help", "help"):
                show_help()

            elif cmd == "/status":
                show_status(settings, session.is_active)

            elif cmd == "/memory":
                session.show_memory()

            elif cmd in ("/options", "/reset"):
                if busy.is_set():
                    console.print(
                        "[yellow]A task is running — wait for it to finish first.[/yellow]"
                    )
                    continue

                if cmd == "/options":
                    if session.is_active:
                        console.print(
                            Panel(
                                "[yellow]Some changes (model, env, profile) only take effect after [bold]/reset[/bold].[/yellow]",
                                border_style="yellow",
                            )
                        )
                    settings = run_options_menu(settings)
                else:
                    if session.is_active:
                        console.print("[dim]Closing current browser session…[/dim]")
                        session.close()
                    session = Session(settings)
                    console.print(
                        "[green]Session reset. The browser will reopen on your next query.[/green]\n"
                    )

            elif busy.is_set() and session.note(raw):
                console.print("[dim]↳ added to the running task[/dim]")

            else:
                tasks.put(raw)

    finally:
        stopping.set()
        tasks.put(None)
        try:
            session.close()
        except Exception:
            pass  # worker may be mid-call on the same browser

    return 0


if __name__ == "__main__":
    sys.exit(main())
