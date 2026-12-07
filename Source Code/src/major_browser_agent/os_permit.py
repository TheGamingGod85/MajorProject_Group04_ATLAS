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
"""Decides whether a shell command may run, and who has to say yes.

Three verdicts, and the whole permission model lives here:

    auto    run it; it is read-only and in the allow list
    ask     show the user the exact command and wait
    refuse  never; these are unrecoverable and a human clicking "yes" too
             fast is not a control

The deny patterns win over everything, including an allow-listed name. That
ordering is deliberate: `find` is allow-listed as a read, and `find ... -exec
rm` is not, so a name alone can never buy permission.

The invariant everything else serves: a command that can change state never
gets `auto`. Anything the classifier cannot read -- an unlisted name, an
interpreter running a string or a script, a wrapper around another command --
asks as `unknown`.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
from dataclasses import dataclass

# Read-only commands that may run without asking. Everything a shell agent
# does constantly and harmlessly: looking, searching, reading, git inspection.
# Deliberately no mutators here -- `git` is only here in its reading forms,
# listed per subcommand below rather than as a whole. A name that writes lives
# in MUTATING_COMMANDS or MUTATING_FLAGS, and one that runs unreadable code
# lives in INLINE_CODE_FLAGS; an entry here means "cannot change state".
ALLOWED: frozenset[str] = frozenset(
    {
        # filesystem inspection
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "stat",
        "file",
        "du",
        "df",
        "tree",
        "pwd",
        "realpath",
        "readlink",
        "basename",
        "dirname",
        "find",
        "locate",
        # search
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "sort",  # writes to stdout only; `sort -o file` is caught below
        "tr",
        "cut",
        "column",
        "jq",
        "which",
        "type",
        "command",
        # system information
        "uname",
        "whoami",
        "id",
        "groups",
        "uptime",
        "date",
        "cal",
        "env",
        "printenv",
        "echo",
        "printf",
        "who",
        "w",
        "last",
        "ps",
        "free",
        "lscpu",
        "lsblk",
        "lsusb",
        "lspci",
        "lsmod",
        "dmidecode",
        "journalctl",
        "dmesg",
        "systemctl",
        "ping",
        "ss",
        "netstat",
        "dig",
        "nslookup",
        "host",
        "curl",  # stdout-only reads; any output-flag is caught below
    }
)

# Some commands are only safe in their reading forms, so the subcommand decides.
# `git log` needs no prompt; `git push --force` should never get one for free.
# Only unconditionally-reading subcommands are listed: `git branch -D`,
# `git remote add` and `git config user.email x` all write, so they ask.
ALLOWED_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "git": frozenset(
        {
            "status",
            "log",
            "show",
            "diff",
            "blame",
            "describe",
            "ls-files",
            "ls-tree",
            "ls-remote",
            "shortlog",
            "rev-parse",
        }
    ),
    "systemctl": frozenset(
        {
            "status",
            "show",
            "cat",
            "list-units",
            "list-unit-files",
            "is-active",
            "is-enabled",
            "is-failed",
            "get-default",
        }
    ),
}

# Flags that make an allow-listed command write. A name on the allow list buys
# the *read*; these name the ones where it does not. `find` and `curl` are the
# two that matter: both are routine reads that silently become destructive with
# the right argument.
MUTATING_FLAGS: dict[str, frozenset[str]] = {
    "find": frozenset(
        {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fls"}
    ),
    "curl": frozenset(
        {"-o", "--output", "-O", "--remote-name", "--remote-header-name"}
    ),
    "sort": frozenset({"-o", "--output"}),
    # These are reads until the flag that writes: a log dump that gets cleared,
    # a clock that gets set, a pager that logs to a file, a tree that gets
    # written out.
    "journalctl": frozenset(
        {
            "--vacuum-size",
            "--vacuum-time",
            "--vacuum-files",
            "--rotate",
            "--flush",
            "--sync",
            "--setup-keys",
        }
    ),
    "dmesg": frozenset({"-c", "-C", "--clear", "--read-clear"}),
    "date": frozenset({"-s", "--set"}),
    "tree": frozenset({"-o"}),
}

# Flags that make an allow-listed read run another program. `sort` will run
# `--compress-program`, `rg` will run `--pre` on every file, and `git -c` can
# point a pager or external diff at any executable. The program is not in the
# command string, so the grant is scoped to this exact command.
EXEC_FLAGS: dict[str, frozenset[str]] = {
    "sort": frozenset({"--compress-program"}),
    "rg": frozenset({"--pre", "--pre-glob"}),
    "git": frozenset({"-c", "--config-env", "--ext-diff"}),
    "file": frozenset({"-z", "--uncompress"}),
    "ag": frozenset({"--pager"}),
}

# Commands that cannot be classified by argument: they take an action, not a
# path. `service nginx stop` and `ip link set eth0 down` are the same shape as
# `systemctl restart`, so they ask instead of riding on a name.
MUTATING_COMMANDS: frozenset[str] = frozenset(
    {"tee", "service", "ip", "ifconfig", "hostname"}
)

#: Commands we recognise as writers but do not allow-list. Not "unknown": the
#: classifier knows exactly what they do, it just will not do it for you.
WRITE_COMMANDS: frozenset[str] = frozenset(
    {
        "rm",
        "mv",
        "cp",
        "mkdir",
        "rmdir",
        "touch",
        "truncate",
        "chmod",
        "chown",
        "ln",
    }
)

# Commands that execute a string or a script. The classifier cannot read the
# code, so the only honest verdict is "ask" with a label that says why. Removing
# `python` from ALLOWED without this would have made `python -c '...'` an
# unlisted name -- still an ask, but with a reason that hides the real risk.
INLINE_CODE_FLAGS: dict[str, frozenset[str]] = {
    "python": frozenset({"-c"}),
    "python3": frozenset({"-c"}),
    "node": frozenset({"-e", "--eval", "-p", "--print"}),
    "bun": frozenset({"-e", "--eval"}),
    "deno": frozenset({"eval", "-e"}),
    "perl": frozenset({"-e", "-E"}),
    "ruby": frozenset({"-e"}),
    "php": frozenset({"-r"}),
    "sh": frozenset({"-c"}),
    "bash": frozenset({"-c"}),
    "zsh": frozenset({"-c"}),
}
#: `python3 --version` is a read; everything else an interpreter is told to do
#: needs a human, because the code it runs is not in the command string.
INTERPRETER_INFO_FLAGS = frozenset({"-V", "--version", "-h", "--help", "--usage"})

# Commands that run whatever they are handed. `xargs rm` is `rm` with a list
# nobody can see, so it always asks.
OPAQUE_COMMANDS: frozenset[str] = frozenset({"xargs"})

# Reads that only work by taking over the terminal -- which is exactly where
# they can run something else: `less`/`more` shell out with `!` and honour
# LESSOPEN filters, `top` has `!` and a kill menu, `htop` sends signals and
# changes priority. `top -b` is the one batch form that only prints.
INTERACTIVE_ONLY: frozenset[str] = frozenset({"top", "htop", "less", "more"})

#: Leading words that say *how* to run the next command, not what runs.
_PRIVILEGE_PREFIXES = frozenset({"sudo", "doas", "pkexec", "command", "exec"})
_SHELL_NAMES = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash", "fish"})
_RECURSIVE_DELETE = frozenset({"rm", "rmdir"})
_RECURSIVE_PERMS = frozenset({"chmod", "chown"})
#: Targets that mean the whole machine (or somebody's whole home), not a
#: workspace path. Exact matches only: `rm -rf /tmp/build` is still allowed.
_ROOT_TARGETS = frozenset(
    {
        "/",
        "/*",
        "//",
        "~",
        "~/",
        "$HOME",
        "${HOME}",
        "/etc",
        "/usr",
        "/var",
        "/boot",
        "/dev",
        "/home",
        "/root",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/opt",
        "/srv",
        "/sys",
        "/proc",
    }
)

# Wrappers: the first word is not what runs, so the classifier looks through to
# the command underneath. -> (flags that consume a value, bare args before the
# command). `sudo` is absent on purpose -- it must stay a `privileged` ask, not
# be unwrapped into the command it elevates.
WRAPPERS: dict[str, tuple[frozenset[str], int]] = {
    "env": ({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}, 0),
    "timeout": ({"-s", "--signal", "-k", "--kill-after"}, 1),
    "nice": ({"-n", "--adjustment"}, 0),
    "ionice": ({"-c", "--class", "-n", "--classdata", "-p", "--pid"}, 0),
    "nohup": (frozenset(), 0),
    "setsid": (frozenset(), 0),
    "stdbuf": ({"-i", "-o", "-e"}, 0),
    "time": ({"-f", "--format", "-o", "--output"}, 0),
    "exec": ({"-a"}, 0),
    "command": (frozenset(), 0),
    "chronic": (frozenset(), 0),
    "unbuffer": (frozenset(), 0),
}

# Unrecoverable. No approval path, because a confirmation dialog does not make
# `mkfs` on the wrong disk survivable and asking twice is theatre.
REFUSE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bmkfs\b",
        r"\bmke2fs\b",
        r"\bdd\b[^|;&]*\bof=/dev/(sd|nvme|hd|vd|xvd)",
        r">\s*/dev/(sd|nvme|hd|vd|xvd)",
        r"\bshred\b[^|;&]*/dev/",
        r":\(\)\s*\{.*\};\s*:",  # fork bomb
        r"\brm\b[^|;&]*(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)[^|;&]*\s/\s*$",
        r"\bchmod\b[^|;&]*(-R|777)[^|;&]*\s/\s*$",
        r"\bchown\b[^|;&]*-R[^|;&]*\s/\s*$",
        r"\bgit\b[^|;&]*\bpush\b[^|;&]*(--force|-f)\b",
        r"\bhistory\s+-c\b",
        r">\s*/etc/(passwd|shadow|sudoers)",
        r"\bkillall\b[^|;&]*-9\s*(1|init)\b",
        r"\bshutdown\b|\breboot\b|\bhalt\b|\bpoweroff\b",
        r"\binsmod\b[^|;&]*\brmmod\b",
        r"\bwipefs\b",
        r"\bfdisk\b|\bparted\b|\bmkswap\b[^|;&]*/dev/",
    )
)

# Shell metacharacters. A command containing any of these is not a single
# name, so it cannot be classified by its first word alone and loses
# auto-approval even when that word is allow-listed. Pipes and redirects are
# common and still usable -- they just cost one prompt.
METACHARACTERS = frozenset(";|&`$><\n")

# Programs that want a terminal and would otherwise sit until the timeout,
# burning an iteration to tell us nothing. Each has a non-interactive form we
# can point at instead.
INTERACTIVE: dict[str, str] = {
    "top": "top -bn1, or ps aux",
    "htop": "ps aux",
    "vim": "a write_file / read_file pair, or sed -i",
    "vi": "a write_file / read_file pair, or sed -i",
    "nano": "a write_file / read_file pair, or sed -i",
    "less": "read_file, or cat",
    "more": "read_file, or cat",
    "man": "man -P cat <page>",
    "watch": "run it once and read the output",
    "tail": "tail -n 200 <file> for a bounded tail, or read_file",
}

# Commands that prompt unless told not to. The confirmation is exactly the
# thing a non-interactive agent cannot answer, so the prompt silently eats the
# timeout. Handing back the flag is kinder than a timeout message.
WANTS_NONINTERACTIVE: dict[str, str] = {
    "apt-get": "apt-get -y",
    "apt": "apt-get -y",
    "dnf": "dnf -y",
    "yum": "yum -y",
    "zypper": "zypper --non-interactive",
    "emerge": "emerge --ask",
    "xbps-install": "xbps-install -y",
    "pacman": "pacman --noconfirm",
    "apk": "apk add",
    "reboot": "systemctl reboot",
    "shutdown": "systemctl poweroff",
}

AUTO = "auto"
ASK = "ask"
REFUSE = "refuse"

# What kind of power a command asks for. The verdict says *whether* to prompt;
# the risk says *what for*, so the orchestrator can explain it and the UI can
# scope a grant to it. Ordered from least to most dangerous.
READ = "read"
INSTALL = "install"
WRITE = "write"
UNKNOWN = "unknown"
NETWORK = "network"
SECRET = "secret"
DESTRUCTIVE = "destructive"
PRIVILEGED = "privileged"

_RISK_ORDER = {
    READ: 0,
    INSTALL: 1,
    WRITE: 2,
    UNKNOWN: 3,
    NETWORK: 4,
    SECRET: 5,
    DESTRUCTIVE: 6,
    PRIVILEGED: 7,
}

# Privileges. There is no legitimate reason for the shell agent to escalate:
# the sandbox already runs with the container's own user.
PRIVILEGED_COMMANDS = frozenset(
    {
        "sudo",
        "su",
        "doas",
        "pkexec",
        "setcap",
        "mount",
        "umount",
        "chattr",
        "nsenter",
        "unshare",
    }
)

# Anything that can move bytes off this machine (or fetch them in).
NETWORK_COMMANDS = frozenset(
    {"ssh", "scp", "sftp", "rsync", "nc", "netcat", "ncat", "socat", "telnet", "ftp", "smbclient"}
)
_NETWORK_SUBCOMMANDS = {
    "git": frozenset({"push", "fetch", "pull", "clone", "submodule"}),
}
NETWORK_FLAGS = {
    "curl": frozenset(
        {
            "-d",
            "--data",
            "--data-raw",
            "--data-binary",
            "-F",
            "--form",
            "-T",
            "--upload-file",
            "-X",
            "--request",
        }
    ),
    "wget": frozenset({"--post-data", "--post-file", "--method"}),
}

INSTALL_COMMANDS = frozenset(
    {
        "apt",
        "apt-get",
        "dnf",
        "yum",
        "zypper",
        "pacman",
        "apk",
        "emerge",
        "xbps-install",
        "pip",
        "pip3",
        "npm",
        "pnpm",
        "yarn",
        "gem",
        "cargo",
        "uv",
        "snap",
        "flatpak",
    }
)

#: Filenames that hold credentials or machine config, wherever they live.
SECRET_FILES = frozenset(
    {
        ".env",
        ".netrc",
        ".pgpass",
        ".git-credentials",
        "credentials",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "database.json",
    }
)
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
#: Directory fragments (slashed) that are off limits without explicit approval.
SECRET_MARKERS = (
    "/.ssh/",
    "/.gnupg/",
    "/.aws/",
    "/.azure/",
    "/.kube/",
    "/.config/",
    "/.password-store/",
    "/etc/ssh/",
    "/etc/sudoers",
    "/etc/shadow",
    "/etc/gshadow",
    "/root/",
    "/proc/",
    "/sys/",
)
#: Device nodes every shell command is allowed to touch.
DEV_EXEMPT = frozenset(
    {"/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/tty"}
)

#: Flags whose next word is a path (`curl -o out`, `tar -C dir`).
PATH_FLAGS = frozenset(
    {
        "-o",
        "--output",
        "--output-document",
        "--output-file",
        "-O",
        "--remote-name",
        "-T",
        "--upload-file",
        "-C",
        "--directory",
        "--prefix",
        "--file",
        "--config",
    }
)
_WRITE_REDIRECTS = frozenset({">", ">>", "1>", "1>>", "2>", "2>>", "&>", ">|"})
_READ_REDIRECTS = frozenset({"<", "<<"})


@dataclass(frozen=True)
class Verdict:
    """What to do with a command, why, and how far a grant for it may reach."""

    kind: str
    reason: str
    #: Set when the command is safe but asked for something a non-interactive
    #: agent cannot give it. The executor runs it anyway and appends the hint.
    hint: str = ""
    #: One of READ / INSTALL / WRITE / UNKNOWN / NETWORK / SECRET /
    #: DESTRUCTIVE / PRIVILEGED.
    risk: str = READ
    #: Paths the command names as arguments or redirect targets (best effort).
    paths: tuple[str, ...] = ()
    #: Narrow grant key: `<command>` or `<command>:<path root>`.
    scope: str = ""
    #: What to do instead when the command is refused or too broad.
    safer: str = ""


def _base_name(command: str) -> str:
    """First word of the command, ignoring leading env assignments."""
    for word in command.strip().split():
        if "=" in word and not word.startswith("-"):
            continue  # `FOO=bar cmd` is an assignment, not the command
        return word.rsplit("/", 1)[-1]
    return ""


def _flags_used(text: str, flags: frozenset[str]) -> list[str]:
    """Flags present in `text`, matching both `--flag` and `--flag=value`.

    Token equality alone missed `curl --data=@f` and
    `journalctl --vacuum-time=1s`, which are the same writes as their spaced
    forms. Returned in command order so the reason reads like the command.
    """
    found: list[str] = []
    for token in text.split():
        base = token.split("=", 1)[0]
        if base in flags and base not in found:
            found.append(base)
    return found


def _unwrap(command: str) -> str | None:
    """The command a wrapper actually runs, or None when there is none.

    `env FOO=1 timeout 5 rm x` is classified as `rm x`, so a wrapper cannot
    launder a refused command into an ask. Unparseable input is handed back
    unchanged: the strict path then asks on the wrapper's own name.
    """
    text = command.strip()
    if any(ch in METACHARACTERS for ch in text):
        # A chained command is its own unit; the metacharacter branch below
        # asks, and the refuse patterns already saw the whole string.
        return text
    for _ in range(4):
        name = _base_name(text)
        spec = WRAPPERS.get(name)
        if spec is None:
            return text
        value_flags, bare_args = spec
        try:
            tokens = shlex.split(text)
        except ValueError:
            return text
        index = 1
        skipped = 0
        while index < len(tokens):
            token = tokens[index]
            if token.startswith("-"):
                # `--signal=KILL` carries its value; `-s KILL` uses the next word.
                index += 2 if token in value_flags else 1
                continue
            if "=" in token:
                index += 1  # `FOO=bar cmd`
                continue
            if skipped < bare_args:
                skipped += 1  # `timeout 5 cmd`: the duration is not the command
                index += 1
                continue
            break
        if index >= len(tokens):
            return None
        text = " ".join(tokens[index:])
    return None


def _exact_scope(name: str, command: str) -> str:
    """A grant key that covers one interpreter command, not every script.

    Approving `python3 a.py` must not approve `python3 b.py`, and `xargs` runs
    whatever it is handed, so those grants are keyed by the command text.
    """
    digest = hashlib.sha1(command.encode("utf-8")).hexdigest()[:12]
    return f"{name}#{digest}"


def _has_batch_flag(text: str) -> bool:
    """True for `top -b` / `top -bn1`: the form that only prints and exits."""
    for token in text.split()[1:]:
        if token == "--batch":
            return True
        if token.startswith("-") and not token.startswith("--") and "b" in token[1:]:
            return True
    return False


def _is_root_target(word: str) -> bool:
    clean = word.strip("'\"")
    return clean in _ROOT_TARGETS or clean.rstrip("/") in _ROOT_TARGETS


def _recursive_flag(words: list[str]) -> bool:
    for word in words:
        if word in ("-R", "-r", "--recursive"):
            return True
        if (
            word.startswith("-")
            and not word.startswith("--")
            and ("r" in word[1:] or "R" in word[1:])
        ):
            return True
    return False


def _privilege_value_flags() -> frozenset[str]:
    return frozenset(
        {
            "-u",
            "-g",
            "-p",
            "-C",
            "-T",
            "-U",
            "--user",
            "--group",
            "--prompt",
            "--chdir",
            "--close-from",
        }
    )


def _head_and_args(command: str) -> tuple[str, list[str]]:
    """The command that will actually run, after wrappers and `sudo`."""
    text = (_unwrap(command) or "").strip()
    try:
        words = shlex.split(text)
    except ValueError:
        words = text.split()
    value_flags = _privilege_value_flags()
    while words and words[0].rsplit("/", 1)[-1] in _PRIVILEGE_PREFIXES:
        words = words[1:]
        while words and words[0].startswith("-"):
            if "=" in words[0]:
                words = words[1:]
            elif words[0] in value_flags:
                words = words[2:]
            else:
                words = words[1:]
    if not words:
        return "", []
    return words[0].rsplit("/", 1)[-1], words[1:]


def _destructive_target(command: str, depth: int = 0) -> bool:
    """True when a recursive delete or permission change names a root path.

    Reads tokens rather than the raw string, so quoting cannot hide the target:
    `rm -rf "/"` and `sh -c 'rm -rf /'` are the same command. Only positively
    identified destruction returns True; code the classifier cannot read is
    left to the interpreter's ask.
    """
    if depth > 4:
        return False
    name, rest = _head_and_args(command)
    if not name:
        return False
    if name in _SHELL_NAMES:
        if "-c" in rest:
            index = rest.index("-c")
            if index + 1 < len(rest):
                return _destructive_target(rest[index + 1], depth + 1)
        return False
    if name in _RECURSIVE_DELETE or name in _RECURSIVE_PERMS:
        recursive = _recursive_flag(rest) or "--no-preserve-root" in rest
        return recursive and any(_is_root_target(word) for word in rest)
    return False


def _expand_path(path: str) -> str:
    text = path.strip().strip("'\"")
    home = os.path.expanduser("~")
    if text.startswith("${HOME}"):
        return home + text[len("${HOME}") :]
    if text.startswith("$HOME"):
        return home + text[len("$HOME") :]
    if text == "~":
        return home
    if text.startswith("~/"):
        return home + text[1:]
    return text


def _is_protected(path: str) -> bool:
    """True when `path` holds credentials, machine config, or a system area."""
    expanded = _expand_path(path).replace("\\", "/")
    if expanded in DEV_EXEMPT:
        return False
    if expanded.startswith("/dev/") and path.startswith("/dev/"):
        return True
    base = expanded.rstrip("/").rsplit("/", 1)[-1]
    if base in SECRET_FILES or base.startswith(".env"):
        return True
    if base.endswith(SECRET_SUFFIXES):
        return True
    slashed = "/" + expanded.strip("/") + "/"
    if any(marker in slashed for marker in SECRET_MARKERS):
        return True
    if expanded.endswith("/config/database.json"):
        return True
    if "/config/settings" in expanded and expanded.endswith(".json"):
        return True
    return False


def _path_tokens(command: str) -> tuple[str, ...]:
    """Best-effort path extraction: arguments, redirect targets, flag values.

    Not a shell parser. It exists so policy can name the path an approval is
    scoped to; the command string is still what actually runs.
    """
    normalised = re.sub(r"(\d?>>?|\d?>\||&>|<<?)", r" \1 ", command)
    try:
        tokens = shlex.split(normalised, posix=True)
    except ValueError:
        tokens = normalised.split()
    found: list[str] = []
    expect_path = False
    for raw in tokens:
        token = raw.strip()
        if not token:
            continue
        if token in _WRITE_REDIRECTS or token in _READ_REDIRECTS:
            expect_path = True
            continue
        if token in PATH_FLAGS:
            expect_path = True
            continue
        if expect_path:
            found.append(token)
            expect_path = False
            continue
        if token.startswith("--") and "=" in token:
            key, _, value = token.partition("=")
            if key in PATH_FLAGS:
                found.append(value)
            continue
        if token.startswith("-"):
            continue
        looks_like_path = (
            token.startswith(("/", "~", "./", "../", "${HOME}", "$HOME"))
            or "/" in token
            or token in SECRET_FILES
            or token.startswith(".env")
        )
        if looks_like_path:
            found.append(token)
    return tuple(dict.fromkeys(found))


def _scope_root(path: str) -> str:
    """The narrowest sensible grant root for one path.

    A dotted basename looks like a file, so the grant covers its directory;
    anything else is treated as the directory itself.
    """
    text = _expand_path(path).replace("\\", "/").rstrip("/") or "/"
    base = text.rsplit("/", 1)[-1]
    if "." in base and not base.startswith("."):
        parent = text.rsplit("/", 1)[0]
        return parent or "/"
    return text


def _scope_for(name: str, paths: tuple[str, ...]) -> str:
    return f"{name}:{_scope_root(paths[0])}" if paths else name


def _risk_for(
    name: str, paths: tuple[str, ...], base: str = READ
) -> str:
    risks = [base]
    if name in PRIVILEGED_COMMANDS:
        risks.append(PRIVILEGED)
    if name in NETWORK_COMMANDS:
        risks.append(NETWORK)
    if name in INSTALL_COMMANDS:
        risks.append(INSTALL)
    if any(_is_protected(p) for p in paths):
        risks.append(SECRET)
    return max(risks, key=lambda risk: _RISK_ORDER.get(risk, 0))


def _safer_for(risk: str, name: str) -> str:
    if risk == PRIVILEGED:
        return (
            "Drop the privilege escalation: the sandbox already has the access "
            "it needs, and the host must not be changed."
        )
    if risk == SECRET:
        return (
            "Do not print or copy credential files. Describe what you need from "
            "them, or read a non-secret file instead."
        )
    if risk == NETWORK:
        return (
            "Use a read-only form (no upload flags) if you only need content, "
            "or report what needs to be sent and let the user do it."
        )
    if risk == DESTRUCTIVE:
        return (
            "Name one specific path under the workspace or home and delete only "
            "that, and say what will be removed before doing it."
        )
    if risk == UNKNOWN:
        return (
            "The classifier does not recognise this command. Use a structured "
            "tool or an allow-listed command if one fits, otherwise say what it "
            "does before anyone runs it."
        )
    return ""


def _verdict(
    kind: str,
    reason: str,
    name: str,
    paths: tuple[str, ...] = (),
    hint: str = "",
    risk: str = READ,
    scope: str = "",
) -> Verdict:
    effective = DESTRUCTIVE if kind == REFUSE else _risk_for(name, paths, risk)
    if effective == SECRET and kind == AUTO:
        kind = ASK
    return Verdict(
        kind,
        reason,
        hint,
        effective,
        paths,
        scope or _scope_for(name, paths),
        _safer_for(effective, name),
    )


def grant_covers(grant: str, scope: str) -> bool:
    """True when a granted scope covers a new request's scope."""
    grant_cmd, _, grant_path = grant.partition(":")
    scope_cmd, _, scope_path = scope.partition(":")
    if grant_cmd != scope_cmd:
        return False
    if not grant_path:
        return True
    if not scope_path:
        return False
    root = grant_path.rstrip("/")
    return scope_path == root or scope_path.startswith(root + "/")


def inspect_path(path: str, *, write: bool = False) -> Verdict:
    """Policy for the direct file tools (`read_file`, `list_dir`, `write_file`)."""
    name = "write_file" if write else "read_file"
    if write:
        protected = _is_protected(path)
        return _verdict(
            ASK,
            f"Writing {path} needs explicit approval."
            if not protected
            else f"Writing {path} touches a protected path.",
            name,
            (path,),
            risk=SECRET if protected else WRITE,
        )
    if _is_protected(path):
        return _verdict(
            ASK,
            f"{path} holds credentials or machine config.",
            name,
            (path,),
            risk=SECRET,
        )
    return _verdict(AUTO, f"{path} is a normal path.", name, (path,), risk=READ)


def classify(command: str, *, sandbox: bool = False) -> Verdict:
    """Decide whether `command` runs, asks, or is refused.

    Inside an isolated OpenShell sandbox only *installs* are auto-approved:
    they write to the disposable container, never to a host mount. Writes,
    network sends, secret reads, destructive commands and privilege escalation
    still ask — the sandbox limits where a command can reach, not what it is
    allowed to do.
    """
    verdict = _classify(command)
    if sandbox and verdict.kind == ASK and verdict.risk == INSTALL:
        return Verdict(
            AUTO,
            f"{verdict.reason} (isolated sandbox: installs stay in the container)",
            verdict.hint,
            verdict.risk,
            verdict.paths,
            verdict.scope,
            verdict.safer,
        )
    return verdict


def _classify(command: str) -> Verdict:
    """The strict model: auto / ask / refuse, with no sandbox shortcuts."""
    text = command.strip()
    if not text:
        return _verdict(ASK, "Empty command.", "", risk=WRITE)

    for pattern in REFUSE_PATTERNS:
        if pattern.search(text):
            return _verdict(
                REFUSE,
                f"Matches a destructive pattern ({pattern.pattern}). Not "
                "runnable, and not approvable.",
                _base_name(text),
                _path_tokens(text),
                risk=DESTRUCTIVE,
            )

    if _destructive_target(text):
        return _verdict(
            REFUSE,
            "A recursive delete or permission change points at a root path. "
            "Not runnable, and not approvable.",
            _base_name(text),
            _path_tokens(text),
            risk=DESTRUCTIVE,
        )

    name = _base_name(text)
    if not name:
        return _verdict(ASK, "No command word found.", "", risk=UNKNOWN)

    inner = _unwrap(text)
    if inner is None:
        return _verdict(
            ASK,
            f"`{name}` runs no command (or nests wrappers too deeply).",
            name,
            risk=UNKNOWN,
        )
    if inner != text:
        # Look through the wrapper before anything else: `timeout 5 rm -rf /`
        # is still `rm -rf /`, and must still be refused.
        wrapped = _classify(inner)
        return Verdict(
            wrapped.kind,
            f"`{name}` wraps `{_base_name(inner) or inner}`: {wrapped.reason}",
            wrapped.hint,
            wrapped.risk,
            wrapped.paths,
            wrapped.scope,
            wrapped.safer,
        )

    paths = _path_tokens(text)

    hint = ""
    if name in INTERACTIVE:
        hint = f"Use the non-interactive form instead: {INTERACTIVE[name]}."
    elif name in WANTS_NONINTERACTIVE:
        hinted = WANTS_NONINTERACTIVE[name]
        if not any(flag in text for flag in hinted.split()[1:]) and not any(
            ch in METACHARACTERS for ch in text
        ):
            hint = f"This may prompt and wait forever; try `{hinted} {command}`."

    if name in INLINE_CODE_FLAGS:
        parts = text.split()[1:]
        inline = INLINE_CODE_FLAGS[name] & set(parts)
        if inline:
            reason = (
                f"`{name} {'/'.join(sorted(inline))}` runs code the classifier "
                "cannot read, so it could do anything."
            )
        elif parts and all(part in INTERPRETER_INFO_FLAGS for part in parts):
            return _verdict(
                AUTO,
                f"`{name} {' '.join(parts)}` only prints version or help.",
                name,
                paths,
                hint,
                READ,
            )
        else:
            reason = (
                f"`{name}` runs a program or script whose contents the "
                "classifier cannot read."
            )
        return _verdict(ASK, reason, name, paths, hint, WRITE, _exact_scope(name, text))

    if name in INTERACTIVE_ONLY:
        if name == "top" and _has_batch_flag(text):
            return _verdict(
                AUTO,
                "`top` in batch mode only prints and exits.",
                name,
                paths,
                hint,
                READ,
            )
        return _verdict(
            ASK,
            f"`{name}` takes over the terminal, where it can run a shell or "
            "change process state.",
            name,
            paths,
            hint,
            WRITE,
        )

    if name in PRIVILEGED_COMMANDS:
        return _verdict(
            ASK,
            f"`{name}` asks for privileges this agent must not take.",
            name,
            paths,
            hint,
            risk=PRIVILEGED,
        )

    if name in NETWORK_COMMANDS:
        return _verdict(
            ASK,
            f"`{name}` moves data between machines.",
            name,
            paths,
            hint,
            risk=NETWORK,
        )

    if name in INSTALL_COMMANDS:
        return _verdict(
            ASK,
            f"`{name}` installs or upgrades software.",
            name,
            paths,
            hint,
            risk=INSTALL,
        )

    if name in OPAQUE_COMMANDS:
        return _verdict(
            ASK,
            f"`{name}` runs the arguments it is handed, which the classifier "
            "cannot see.",
            name,
            paths,
            hint,
            WRITE,
            _exact_scope(name, text),
        )

    if name in MUTATING_COMMANDS:
        return _verdict(
            ASK,
            f"`{name}` changes machine state and cannot be classified by its "
            "arguments.",
            name,
            paths,
            hint,
            WRITE,
        )

    exec_flags = EXEC_FLAGS.get(name)
    if exec_flags is not None:
        used = _flags_used(text, exec_flags)
        if used:
            return _verdict(
                ASK,
                f"`{name}` with {'/'.join(used)} runs another program the "
                "classifier cannot read.",
                name,
                paths,
                hint,
                WRITE,
                _exact_scope(name, text),
            )

    if any(ch in METACHARACTERS for ch in text):
        return _verdict(
            ASK,
            f"`{name}` is allow-listed but the command chains or redirects, "
            "so its effect is not limited to a read.",
            name,
            paths,
            hint,
            risk=WRITE,
        )

    subcommands = ALLOWED_SUBCOMMANDS.get(name)
    if subcommands is not None:
        parts = text.split()
        if len(parts) < 2:
            return _verdict(ASK, f"No {name} subcommand.", name, paths, hint, WRITE)
        sub = parts[1].rsplit("/", 1)[-1]
        if name in _NETWORK_SUBCOMMANDS and sub in _NETWORK_SUBCOMMANDS[name]:
            return _verdict(
                ASK,
                f"`{name} {sub}` talks to a remote repository.",
                name,
                paths,
                hint,
                NETWORK,
            )
        if sub not in subcommands:
            return _verdict(
                ASK, f"`{name} {sub}` can change state.", name, paths, hint, WRITE
            )
        return _verdict(AUTO, f"`{name} {sub}` is a read.", name, paths, hint, READ)

    network_flags = NETWORK_FLAGS.get(name)
    if network_flags is not None:
        used = _flags_used(text, network_flags)
        if used:
            return _verdict(
                ASK,
                f"`{name}` with {'/'.join(used)} sends data off this machine.",
                name,
                paths,
                hint,
                NETWORK,
            )

    mutating = MUTATING_FLAGS.get(name)
    if mutating is not None:
        used = _flags_used(text, mutating)
        if used:
            return _verdict(
                ASK,
                f"`{name}` is allow-listed as a read, but {'/'.join(used)} "
                "writes.",
                name,
                paths,
                hint,
                WRITE,
            )

    if name in ALLOWED:
        return _verdict(AUTO, f"`{name}` is an allow-listed read.", name, paths, hint, READ)

    if name in WRITE_COMMANDS:
        return _verdict(ASK, f"`{name}` changes files.", name, paths, hint, WRITE)

    return _verdict(ASK, f"`{name}` is not on the allow list.", name, paths, hint, UNKNOWN)
