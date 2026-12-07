"""
understanding.py — F01: turn a raw user instruction into a clear actionable task.

Deterministic, stdlib-only parsing (no model call) so it is cheap, offline-testable,
and gives weak local models a structured pre-parse to build on:

    understand("please go to youtube and search for cats, then play the first video")
    -> Understanding(kind="browser", site="youtube.com", steps=[...], goal="...")

The Planner appends format_understanding(...) under the user's message when the
instruction is a browser task.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------

# Leading filler stripped before anything else is analysed.
_POLITE = re.compile(
    r"^(?:(?:hi|hello|hey|please|pls|kindly|just|could you|can you|would you|"
    r"will you|i want you to|i'd like you to|i would like you to|help me)\s+)+",
    re.IGNORECASE,
)

# Explicit URLs plus common bare domains (guards against "e.g" style false hits).
_URL = re.compile(
    r"(?:https?://|www\.)[^\s,;]+"
    r"|\b[\w-]+\.(?:com|org|net|io|ai|gov|edu|co\.uk|in|uk|de|app|dev|xyz|info|"
    r"me|tv|us|ca|au|jp|ru|br|cn|nl|es|it|ch|se|no|pl|kr|mx|za|sg|hk|tw|"
    r"online|site|tech|store|wiki)(?:/[^\s,;]*)?",
    re.IGNORECASE,
)

# Order matters: specific aliases before their prefixes.
_SITES: list[tuple[str, str]] = [
    ("youtube music", "music.youtube.com"),
    ("yt music", "music.youtube.com"),
    ("google maps", "maps.google.com"),
    ("whatsapp web", "web.whatsapp.com"),
    ("stack overflow", "stackoverflow.com"),
    ("facebook messenger", "messenger.com"),
    ("openai", "chat.openai.com"),
    ("youtube", "youtube.com"),
    ("yt", "youtube.com"),
    ("gmail", "mail.google.com"),
    ("google", "google.com"),
    ("amazon", "amazon.com"),
    ("wikipedia", "wikipedia.org"),
    ("github", "github.com"),
    ("stackoverflow", "stackoverflow.com"),
    ("reddit", "reddit.com"),
    ("netflix", "netflix.com"),
    ("spotify", "open.spotify.com"),
    ("instagram", "instagram.com"),
    ("facebook", "facebook.com"),
    ("whatsapp", "web.whatsapp.com"),
    ("twitter", "x.com"),
    ("linkedin", "linkedin.com"),
    ("chatgpt", "chatgpt.com"),
    ("duckduckgo", "duckduckgo.com"),
    ("bing", "bing.com"),
    ("discord", "discord.com"),
    ("telegram", "web.telegram.org"),
    ("notion", "notion.so"),
    ("figma", "figma.com"),
]

# Verbs that mark a message as an instruction to act in the browser.
_ACTION_START = frozenset("""
open go search find play watch buy book sign log click type navigate visit scroll
download upload add send check read look create submit choose select filter compare
save copy paste show list install launch login logout switch close start stop pause resume
order pay reply post share follow unfollow delete remove rename update edit write
enter press drag drop hover refresh reload print export import subscribe like comment
rate review reserve schedule set apply clear resume re open reopen pull push
""".split())

_CONJUNCTIONS = frozenset({"and", "then", "also", "after", "now"})

# Canonical web portals that always route to Browser-Executor unless an app is
# explicitly requested ("open <portal> app"). Apps like ChatGPT/Spotify/Discord
# can live on desktop too, so an installed Windows app takes precedence on
# "open/launch/start <name>" when no URL or browser keyword is present.
_WEB_ONLY_SITES = frozenset({
    "youtube", "yt", "youtube music", "yt music", "gmail", "google", "google maps",
    "amazon", "wikipedia", "github", "stackoverflow", "stack overflow", "reddit",
    "openai", "duckduckgo", "bing", "facebook",
})

_WEB_ONLY_SITE_URLS = frozenset({
    url for alias, url in _SITES if alias in _WEB_ONLY_SITES
})

_BROWSER_EXPLICIT_RE = re.compile(
    r"\b(?:website|web\s?site|web\s?page|web\s*app|browser|chrome|edge|msedge|tab|online|on\s+the\s+web)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# OS vs browser routing
# ---------------------------------------------------------------------------
#
# The planner routes by asking one question per sub-goal: does this need a web
# page, or does it need the machine? A site mention means browser; a shell verb
# means OS. "Download the CSV then summarise it" is both, and the two halves go
# to different executors — so classification is per step, never per message.

# Verbs that only make sense against a shell.
_OS_VERBS = frozenset("""
install uninstall update upgrade remove purge delete move copy rename
apt apt-get dnf yum pacman apk zypper emerge brew port snap flatpak pip pip3
npm yarn cargo
chmod chown chgrp mkdir rmdir touch cp mv ln rm truncate
tar gzip gunzip zip unzip bzip xz curl wget ssh scp rsync
kill killall pkill systemctl service journalctl crontab
mount umount lsblk fdisk parted mkfs
docker podman kubectl git lsof lsmod dmesg top htop
clone pull push checkout commit
""".split())

# Verbs that only make sense against a page.
_BROWSER_VERBS = frozenset("""
browse website webpage site url link page
""".split())

# Windows desktop automation patterns (UIA, window layout, safe hardware toggles).
_WINDOWS_PATTERN = re.compile(
    r"\b(?:"
    r"split[\s-]?screen|swap\s+(?:the\s+)?(?:split|windows?|sides?)|"
    r"snap\s+(?:left|right)|move\s+.+?\s+to\s+(?:the\s+)?(?:left|right)\s+(?:half|side)|"
    r"(?:un)?mute\b|volume|brightness|battery|"
    r"task\s*manager|system\s+usage|cpu\s+usage|ram\s+usage|"
    r"(?:take|capture)\s+(?:a\s+)?screenshot|screenshot|"
    r"taskbar|notepad|calculator|lm\s*studio|file\s+explorer|"
    r"minimize|maximize|focus\s+window|switch\s+window|"
    r"(?:open|launch|start)\s+(?:the\s+)?(?:[a-z0-9._-]+\s+){0,4}app"
    r")\b",
    re.IGNORECASE,
)

# Nouns that imply a shell even when the verb is generic.
_OS_NOUNS = frozenset("""
terminal shell console command cli bash script package repo repository
filesystem disk partition process service daemon kernel cron
directory folder file log permission
memory ram cpu gpu port space
""".split())


def _mentions_os_noun(words: list[str]) -> bool:
    """True when any word is an OS noun, tolerating a plural 's'."""
    for word in words:
        bare = word.strip(".,;:!?'\"")
        if bare in _OS_NOUNS or bare.rstrip("s") in _OS_NOUNS:
            return True
    return False


# An OS noun counts as routing evidence only when it is attached to a
# filesystem-ish context. "the file I just downloaded" is about a file, but "file
# a bug report" is not, and neither is "the weather service". These are the
# contexts that turn a bare noun into an unambiguous OS signal.
# XDG user directories are standard on every desktop Linux, so "the largest
# file in Downloads" is filesystem work without anyone naming a path.
_OS_CONTEXT = re.compile(
    r"\b(?:in|inside|under|within|from)\s+(?:the\s+|my\s+|this\s+|~|\.{0,2}/)?"
    r"(?:home|root|usr|etc|var|tmp|opt|srv|mnt|media|proc|sys|boot|"
    r"downloads?|documents?|pictures|desktop|music|videos|projects?|workspace|"
    r"repositor(?:y|ies)|src)\b",
    re.IGNORECASE,
)
_FILE_PATH = re.compile(r"(?:~|\.{0,2}/|/)[\w./-]*|\b[\w-]+\.[a-z]{1,5}\b")


def route_clause(clause: str, site_hint: str | None = None) -> str:
    """Return "os", "browser", or "" for one clause of a request.

    `site_hint` is a URL detected elsewhere in the request. It stops a clause
    that merely says "disk" from being pulled off to the OS when the user is
    obviously talking about a website.

    Ordering is the design. OS evidence is checked first and, when
    unambiguous, ends the question — because verbs like `install`, `check`,
    `list`, `find`, `delete` and `rename` also appear in the browser action
    list, so voting on both sides at once classified most OS work as a false
    "mixed". Eight of sixteen routing cases failed before this ordering existed.

    "" means no clear signal: say nothing and let the planner's prompt decide.
    """
    words = clause.lower().split()
    if not words:
        return ""

    first = _first_word(clause)
    if first in _OS_VERBS:
        return "os"
    if first in _BROWSER_VERBS:
        return "browser"

    if _URL.search(clause):
        return "browser"

    if _WINDOWS_PATTERN.search(clause) and not re.search(
        r"\b(?:website|web\s?site|web\s?page|web\s*app)\b", clause, re.I
    ):
        return "windows_automation"

    if _BROWSER_EXPLICIT_RE.search(clause):
        return "browser"

    if site_hint and site_hint in _WEB_ONLY_SITE_URLS:
        return "browser"

    if first in ("open", "launch", "start") and _matches_installed_app(clause):
        return "windows_automation"

    # An explicit URL/site is the strongest signal there is, and it outranks a bare
    # OS noun. Without this, "go to github.com/foo/bar and star the repo" routed
    # to the OS executor because "repo" is in the noun list — that repo is on a
    # website. An OS *verb* is checked above and still wins, though: "delete the
    # file from example.com/x.tar.gz" is genuinely shell work.
    if site_hint:
        return "browser"

    # "check disk space", "how much memory is free" — a health question about
    # the machine. Handled before the generic shared-verb rule below, because
    # "check" alone means nothing.
    if first in ("check", "free", "show") and _mentions_os_noun(words):
        # A site mention anywhere wins: "check the disk space usage on my
        # website" is web work, and "website" is not a resolvable site alias.
        if site_hint or re.search(
            r"\b(?:website|web\s?site|web\s?page|online|dashboard|app)\b", clause, re.I
        ):
            return "browser"
        if first != "show" or _OS_CONTEXT.search(clause):
            return "os"

    # A verb shared by both worlds ("find", "list", "show") resolves on the
    # object: a path or a filename is filesystem work.
    if first in ("find", "list", "show", "check", "open", "read", "search"):
        if _FILE_PATH.search(clause):
            return "os"
        if _mentions_os_noun(words):
            return "os" if _OS_CONTEXT.search(clause) else "browser"
        return "browser"

    if first in _OS_NOUNS or _mentions_os_noun(words):
        return "os"
    return ""


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class Understanding:
    raw: str
    goal: str  # cleaned, actionable instruction
    kind: str  # "browser" | "os" | "windows_automation" | "mixed" | "conversation"
    site: str | None = None
    steps: list[str] = field(default_factory=list)  # sub-goals when compound
    #: Which executor a sub-goal belongs to, parallel to `steps`. Only filled
    #: when kind == "mixed", so routing is decided here rather than guessed
    #: again by the planner.
    step_agents: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def understand(text: str) -> Understanding:
    """Parse a raw user instruction into a structured, actionable task."""
    raw = text
    cleaned = _POLITE.sub("", text.strip()).strip(" ,.!?\n")
    if not cleaned:
        cleaned = text.strip()

    site = _detect_site(cleaned)
    steps = _split_subgoals(cleaned)

    # Route every clause, then let the parts decide the whole. Two independent
    # votes (does it look OS? does it look browser?) cannot work, because the
    # shared verbs make both true at once.
    routes = (
        [route_clause(step, _detect_site(step)) for step in steps]
        if steps
        else []
    )
    overall = route_clause(cleaned, site)
    if not routes:
        routes = [overall]
    else:
        # A site mention anywhere makes undecided clauses browser-ish.
        if site:
            routes = [r if r else "browser" for r in routes]
        if not any(routes):
            routes = [overall or ("browser" if site else "")]

    saw_os = any(r == "os" for r in routes)
    saw_windows = any(r == "windows_automation" for r in routes)
    saw_browser = any(r == "browser" for r in routes) or (
        bool(site) and not saw_windows
    )

    active_backends = sum([saw_os, saw_windows, saw_browser])
    if active_backends >= 2:
        kind = "mixed"
    elif saw_windows:
        kind = "windows_automation"
    elif saw_os:
        kind = "os"
    elif saw_browser or _first_word(cleaned) in _ACTION_START:
        kind = "browser"
    else:
        kind = "conversation"

    # Per-step routing is only worth carrying when it changes something.
    step_agents = [r if r else "browser" for r in routes] if len(steps) > 1 else []

    if kind == "windows_automation":
        site = None

    return Understanding(
        raw=raw,
        goal=cleaned,
        kind=kind,
        site=site,
        steps=steps,
        step_agents=step_agents,
    )


def format_understanding(u: Understanding) -> str:
    """Render the understanding as a short block for the Planner's prompt.

    For a mixed task this is the routing table: it tells the planner which
    executor each sub-goal belongs to, so it does not have to work that out
    again from the wording.
    """
    type_label = {
        "browser": "browser task",
        "os": "operating-system task",
        "windows_automation": "Windows Automation task",
        "mixed": "mixed task — needs multiple executors",
        "conversation": "conversation",
    }
    lines = ["[Task understanding]"]
    lines.append(f"- Instruction: {u.goal}")
    lines.append(f"- Type: {type_label.get(u.kind, u.kind)}")
    if u.site:
        lines.append(f"- Site: {u.site}")
    if len(u.steps) > 1:
        rendered = []
        for i, step in enumerate(u.steps, 1):
            if i - 1 < len(u.step_agents):
                rendered.append(f"{i}) [{u.step_agents[i - 1]}] {step}")
            else:
                rendered.append(f"{i}) {step}")
        lines.append("- Sub-goals: " + "; ".join(rendered))
        if u.step_agents:
            lines.append(
                "- Routing: browser steps go to run_browser_task, [os] steps to "
                "run_os_task, [windows_automation] steps to run_windows_task. "
                "Delegate in order; a later step often needs what an earlier one produced."
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _detect_site(text: str) -> str | None:
    m = _URL.search(text)
    if m:
        return m.group(0).strip(".,;:)/")

    lower = text.lower()
    for alias, url in _SITES:
        if re.search(rf"\b{re.escape(alias)}\b", lower):
            return url
    return None


def _split_subgoals(text: str) -> list[str]:
    if re.search(r"\n\s*\d+[.)]", text):
        parts = re.split(r"\n\s*\d+[.)]\s*", text)
    else:
        parts = re.split(r"\bthen\b|\band then\b|;", text, flags=re.IGNORECASE)

    if len(parts) == 1:
        # Clause splitting only when every part starts with an action verb:
        # "Go to YouTube, search for cats, and play the first result"
        clauses = [
            p.strip()
            for p in re.split(r",|\band\b", parts[0], flags=re.IGNORECASE)
            if p.strip()
        ]
        if len(clauses) > 1 and all(_starts_action(p) for p in clauses):
            parts = clauses

    parts = [p.strip() for p in parts if p and p.strip()]
    # Single clause = no sub-goals; steps only describe compound instructions.
    return parts if len(parts) > 1 else []


def _starts_action(clause: str) -> bool:
    return _first_word(clause) in _ACTION_START


def _first_word(clause: str) -> str:
    words = clause.split()
    while words and words[0].lower().strip(".,;:!?") in _CONJUNCTIONS:
        words = words[1:]
    return words[0].lower().strip(".,;:!?") if words else ""


def _extract_launch_target(clause: str) -> str:
    """Extract the application name following 'open/launch/start ...'."""
    words = clause.strip().split()
    while words and words[0].lower().strip(".,;:!?") in _CONJUNCTIONS:
        words = words[1:]
    if words and words[0].lower().strip(".,;:!?") in ("open", "launch", "start"):
        words = words[1:]
    while words and words[0].lower().strip(".,;:!?") in ("the", "my", "app"):
        words = words[1:]
    rest = " ".join(words).strip(" .,;:!?")
    rest = re.sub(
        r"\b(?:app|application|program|game|please|now|for me|on my (?:laptop|pc|computer|desktop))\b",
        "",
        rest,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", rest).strip(" .,;:!?")


def _matches_installed_app(clause: str) -> bool:
    """True when an 'open/launch/start <name>' clause matches an installed Windows app."""
    target = _extract_launch_target(clause)
    if not target or target.lower() in _WEB_ONLY_SITES:
        return False
    try:
        from .computers.windows_automation import system_controls

        apps = system_controls.list_installed_apps_cached()
        if not apps:
            return False
        return bool(system_controls.match_installed_apps(target, apps, strict=True))
    except Exception:
        return False
