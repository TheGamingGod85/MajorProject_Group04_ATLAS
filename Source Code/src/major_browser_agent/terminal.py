"""
terminal.py — the OS/terminal executor: a tool-calling loop over a real,
persistent terminal backend.

This replaces the old ``os_executor.py``. The agent loop, prompt, approval
gating and result shape are unchanged; what changed is *where commands run*.

Production substrate: an **OpenShell sandbox** (https://docs.nvidia.com/openshell).
ATLAS creates one long-lived, isolated sandbox per session, bind-mounts the
project workspace into it read-write, and routes every command and file tool
through it. Packages, processes and files persist for the life of the sandbox,
and it is deleted on `close()`, so nothing is orphaned.

`LocalBackend` is the pre-OpenShell behaviour (host `subprocess`/`open`). It is
used only when OpenShell is unreachable, so ATLAS stays usable on a plain Linux
box. That is a documented degradation, not a substitute — `backend.kind` says
which one is live.

Two things still make this safer than "a shell tool":

  * `os_permit.classify()` decides auto / ask / refuse before anything runs, and
    `refuse` has no approval path at all.
  * `os_detect.detect()` runs once for the local backend, so its prompt states
    the host's actual package manager instead of the model guessing `apt-get`.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from . import approval, events
from .os_detect import detect
from .os_permit import (
    ASK,
    REFUSE,
    classify,
    grant_covers,
    inspect_path,
)

console = Console()

# Output beyond this is trimmed. A shell command can emit megabytes, and that
# would blow the context window rather than inform the model.
MAX_OUTPUT_CHARS = 8000

DEFAULT_TIMEOUT = 60

#: OpenShell namespace that stores sandboxes (not a filesystem path).
OPENSHELL_WORKSPACE = "default"

#: Where the project workspace is bind-mounted inside the sandbox.
SANDBOX_WORKSPACE = "/sandbox/work"

#: Host directories mounted read-only into the sandbox by default.
READ_ONLY_DIRS = ("Downloads", "Documents", "Desktop")
SANDBOX_READ_ROOT = "/sandbox/read"


def _repo_root() -> str:
    """The ATLAS project root — the directory mounted into the sandbox."""
    return str(Path(__file__).resolve().parents[2])


def _trim(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cap output, saying how much was dropped rather than silently cutting."""
    if len(text) <= limit:
        return text
    dropped = len(text) - limit
    return text[:limit] + f"\n... [{dropped} more characters truncated]"


def _as_text(value) -> str:
    """OpenShell returns bytes; local returns str. Normalise either."""
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    return str(value)


OS_EXECUTOR_SYSTEM_PROMPT = """\
You are an OS-Executor running on a Linux machine. You receive ONE self-contained \
task and execute it using shell commands.

You have no browser and no screen. Everything you can do is a command, a file, \
or a directory.

{profile}

Routing commands:
- Detect, do not assume. The block above describes your environment; if it \
names a package manager, use it exactly as written. If it says "unknown", or \
describes a sandbox, find the package manager yourself (look for apt-get, dnf, \
pacman, apk, zypper) before installing anything.
- Read before you write. When a task involves a config file, service, or package, \
run a read first (systemctl status, cat, --version) so your next command is \
informed by reality instead of your assumptions.
- Prefer one command that does the whole job over a chain. `cp -r a b` is one \
command and needs one approval; `cd a && cp -r . ../b` is two effects to reason about.
- Never invent a flag. Check --help or a man page if unsure.

Permissions:
- Read-only commands run on their own. Inside an isolated sandbox (see your \
environment block) package installs also run unattended; everything else that \
changes files, moves data off the machine, or touches credentials asks the user \
first — that is normal, not an error. Do not rephrase a command to dodge a \
prompt, and do not retry a blocked command.
- The user can allow one action, allow that command for this chat, or block it. \
A blocked command is final for this task: do not return to it by another route. \
Say what was blocked and what you would need instead.
- Some commands are refused outright (disk or repository destruction, privilege \
or power operations). Never try `sudo`, `su`, `doas`, `pkexec` or mount helpers: \
the sandbox already gives you the access you need. If the task genuinely needs \
one, finish everything else and report the blocker.
- Credential files (`.ssh`, `.env`, `config/database.json`, keys, certificates) \
are off limits unless the user explicitly approves reading them. Never paste \
their contents back into a command line or an upload.
- Shell writes ask before they run because the workspace is a real host \
directory. Prefer `write_file` over `>` or `sed -i` — one approval instead of a \
shell redirect.

Writing files:
- Only write when the target is explicit. If the user asks to create a file and \
does not say where, do not guess: call needs_clarification("Where should I save \
it?") and wait.
- Use an absolute path. Before creating anything, check whether it already \
exists (`read_file` or `list_dir`) so an overwrite is a decision you make, not \
an accident.

Non-interactive by design: there is no terminal for a command to prompt on. If a \
result carries a HINT — "this may prompt and wait forever", or a TUI wanting a \
terminal — take the suggested form instead. Packages need their non-interactive \
flag (`-y`, `--noconfirm`); editors have no place here, use read_file and \
write_file.

Output:
- Read command output carefully before your next command. It is your only view.
- If a command fails, the error names the reason. Fix the cause, do not repeat it.

When the task is fully done, call task_complete(summary="…") with a concise \
human-readable summary of what you accomplished and what the end state is \
(for example: file written to ~/report.csv, service restarted).

If you genuinely cannot proceed without user input (a password, an ambiguous \
target, a destructive action the user refused), call \
needs_clarification(question="…") with a specific question.\
"""


# ---------------------------------------------------------------------------
# Pydantic argument schemas
# ---------------------------------------------------------------------------


class RunCommandArgs(BaseModel):
    command: str = Field(
        ...,
        description="The exact shell command to run, e.g. 'ls -la ~/Downloads'",
    )
    timeout: int = Field(
        default=DEFAULT_TIMEOUT,
        description="Seconds to wait before giving up (default 60)",
    )


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Absolute path to the file to read")
    max_lines: int = Field(
        default=400, description="Maximum number of lines to return (default 400)"
    )


class ListDirArgs(BaseModel):
    path: str = Field(..., description="Absolute path to the directory to list")
    show_hidden: bool = Field(
        default=False, description="Include dotfiles (default false)"
    )


class WriteFileArgs(BaseModel):
    path: str = Field(..., description="Absolute path to write to")
    content: str = Field(..., description="Full contents to write")


class TaskCompleteArgs(BaseModel):
    summary: str = Field(..., description="What was accomplished and the end state")


class NeedsClarificationArgs(BaseModel):
    question: str = Field(..., description="The specific question for the user")


# ---------------------------------------------------------------------------
# Backends — the command/file substrate
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: str = ""


@dataclass
class FileInfo:
    """What a write needs to know about its target before touching it."""

    exists: bool
    is_dir: bool = False
    size: int = 0
    modified: str = ""

    def describe(self) -> str:
        if not self.exists:
            return "new file"
        if self.is_dir:
            return "an existing directory"
        human = f"{self.size} B"
        if self.size >= 1024 * 1024:
            human = f"{self.size / (1024 * 1024):.1f} MB"
        elif self.size >= 1024:
            human = f"{self.size / 1024:.1f} KB"
        stamp = f", modified {self.modified}" if self.modified else ""
        return f"an existing file ({human}{stamp})"


class TerminalBackend:
    """Execution substrate contract. ``kind`` is ``"local"`` or ``"openshell"``."""

    kind = "local"

    def describe_environment(self) -> str:
        raise NotImplementedError

    def stat(self, path: str) -> FileInfo:
        """Target metadata, or ``FileInfo(exists=False)``. Never raises."""
        return FileInfo(exists=False)

    def run(
        self,
        command: str,
        *,
        timeout: int = DEFAULT_TIMEOUT,
        workdir: str | None = None,
        stdin: bytes | None = None,
    ) -> RunResult:
        raise NotImplementedError

    def read_file(self, path: str, max_lines: int = 400) -> str:
        raise NotImplementedError

    def write_file(self, path: str, content: str) -> str:
        raise NotImplementedError

    def list_dir(self, path: str, show_hidden: bool = False) -> str:
        raise NotImplementedError

    def close(self) -> None:
        """Release any resources (sandbox, sockets). Idempotent."""

    def request_stop(self) -> None:  # pragma: no cover - optional hook
        """Ask the backend to abandon in-flight work, if it can."""


class LocalBackend(TerminalBackend):
    """Run on the host. The pre-OpenShell behaviour, kept as a fallback."""

    kind = "local"

    def __init__(self, cwd: str | None = None):
        self._cwd = cwd
        self._profile = None

    def describe_environment(self) -> str:
        if self._profile is None:
            self._profile = detect()
        return self._profile.as_text()

    def run(self, command, *, timeout=DEFAULT_TIMEOUT, workdir=None, stdin=None):
        try:
            completed = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=max(1, int(timeout)),
                cwd=workdir or self._cwd,
                # stdin only when the caller supplies content. A command that
                # asks a question must fail fast rather than wait for an answer
                # that will never arrive; a read run interactively would
                # otherwise burn the whole timeout to say nothing.
                input=stdin.decode("utf-8", "replace") if stdin is not None else None,
                stdin=subprocess.DEVNULL if stdin is None else None,
            )
        except subprocess.TimeoutExpired:
            return RunResult(timed_out=True)
        except OSError as exc:
            return RunResult(error=str(exc))
        return RunResult(
            exit_code=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )

    def read_file(self, path: str, max_lines: int = 400) -> str:
        try:
            limit = max(1, min(int(max_lines), 5000))
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                lines = []
                for index, line in enumerate(handle):
                    if index >= limit:
                        lines.append(f"... [stopped at {limit} lines]")
                        break
                    lines.append(line.rstrip("\n"))
        except OSError as exc:
            return f"Error reading {path}: {exc}"
        if not lines:
            return f"{path} is empty."
        return _trim("\n".join(lines))

    def stat(self, path: str) -> FileInfo:
        try:
            info = os.stat(path)
        except OSError:
            return FileInfo(exists=False)
        return FileInfo(
            exists=True,
            is_dir=os.path.isdir(path),
            size=info.st_size,
            modified=time.strftime("%Y-%m-%d %H:%M", time.localtime(info.st_mtime)),
        )

    def list_dir(self, path: str, show_hidden: bool = False) -> str:
        try:
            entries = sorted(
                (e.name + ("/" if e.is_dir() else "") for e in os.scandir(path)),
                key=str.lower,
            )
        except OSError as exc:
            return f"Error listing {path}: {exc}"
        if not entries:
            return f"{path} is empty."
        if not show_hidden:
            entries = [e for e in entries if not e.startswith(".")]
        if not entries:
            return f"{path} has no visible entries."
        return _trim(f"{path}:\n" + "\n".join(entries))

    def write_file(self, path: str, content: str) -> str:
        # Write beside the target, then rename: a crash or a full disk can
        # never leave a half-written file in place of the original.
        tmp = f"{path}.atlas-tmp"
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.replace(tmp, path)
        except OSError as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return f"Error writing {path}: {exc}"
        return f"Wrote {content.count(chr(10)) + 1 if content else 0} lines to {path}."


class OpenShellBackend(TerminalBackend):
    """Run inside a persistent OpenShell sandbox with the workspace mounted.

    One sandbox per ATLAS session. Construction never touches the network;
    ``ensure()`` is lazy, so the first command starts the sandbox.
    """

    kind = "openshell"

    def __init__(
        self,
        workspace_host: str | None = None,
        name: str | None = None,
        image: str = "docker.io/library/ubuntu:24.04",
        sandbox_mount: str | None = None,
        **kwargs,
    ):
        self._workspace_host = os.path.abspath(
            workspace_host or sandbox_mount or kwargs.get("mount") or _repo_root()
        )
        home = os.path.expanduser("~")
        # Read-only by default: the agent can look at these, never change them.
        self._read_mounts = [
            (os.path.join(home, name), f"{SANDBOX_READ_ROOT}/{name}")
            for name in READ_ONLY_DIRS
            if os.path.isdir(os.path.join(home, name))
        ]
        # OpenShell caps sandbox names at 19 chars.
        self._name = name or f"atlas-{uuid.uuid4().hex[:10]}"
        self._image = image
        self._client = None
        self._ready = False
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def available(self) -> bool:
        """True when a gateway is reachable. Does not create a sandbox."""
        try:
            self._connect().health()
            return True
        except Exception:
            return False

    def _connect(self):
        if self._client is None:
            from openshell import SandboxClient

            self._client = SandboxClient.from_active_cluster()
        return self._client

    def ensure(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            client = self._connect()
            from google.protobuf import json_format
            from openshell._proto import openshell_pb2

            # Image and driver config live on the inline SandboxTemplate, not on
            # SandboxSpec itself (this is the same shape the CLI's --from and
            # --driver-config-json populate).
            spec = openshell_pb2.SandboxSpec()
            spec.template.image = self._image
            mounts = [
                {
                    "type": "bind",
                    "source": self._workspace_host,
                    "target": SANDBOX_WORKSPACE,
                    "read_only": False,
                }
            ]
            mounts.extend(
                {
                    "type": "bind",
                    "source": host,
                    "target": target,
                    "read_only": True,
                }
                for host, target in self._read_mounts
            )
            json_format.ParseDict(
                {"docker": {"mounts": mounts}},
                spec.template.driver_config,
            )
            try:
                self._client.create(
                    workspace=OPENSHELL_WORKSPACE, name=self._name, spec=spec
                )
            except Exception as exc:  # reuse an existing sandbox of the same name
                if "already" not in str(exc).lower():
                    raise
            self._client.wait_ready(self._name, workspace=OPENSHELL_WORKSPACE)
            self._ready = True

    def close(self) -> None:
        if self._client is None or not self._ready:
            return
        try:
            self._client.delete(self._name, workspace=OPENSHELL_WORKSPACE)
        except Exception as exc:  # cleanup must never mask a task result
            console.print(f"[yellow]OpenShell sandbox cleanup failed: {exc}[/yellow]")
        self._ready = False

    # -- execution ---------------------------------------------------------

    def describe_environment(self) -> str:
        read_list = "\n".join(
            f"  - {target} (read-only copy of the host's {os.path.basename(host)})"
            for host, target in self._read_mounts
        )
        read_block = (
            f"\nRead-only host folders are mounted:\n{read_list}" if read_list else ""
        )
        return (
            "You run inside an isolated OpenShell Linux sandbox.\n"
            f"- The project workspace is mounted read-write at {SANDBOX_WORKSPACE}; "
            "files you write there land on the real project (they need approval)."
            f"{read_block}\n"
            "- The rest of the filesystem (installed packages, /tmp, your home) "
            "lives only in the sandbox and is deleted when the session ends.\n"
            "- Do not use sudo or mount helpers; you already have the access the "
            "task needs.\n"
            "- Detect the sandbox's package manager before installing anything; "
            "do not assume the host's."
        )

    def _sandbox_path(self, path: str) -> str:
        """Map a host path into the matching sandbox mount (workspace or read-only)."""
        for host, target in self._read_mounts:
            root = host.rstrip("/")
            if path == root:
                return target
            if path.startswith(root + "/"):
                return target + path[len(root) :]
        root = self._workspace_host.rstrip("/")
        if path == root:
            return SANDBOX_WORKSPACE
        if path.startswith(root + "/"):
            return SANDBOX_WORKSPACE + path[len(root) :]
        return path

    def run(
        self,
        command: str,
        *,
        timeout: int = DEFAULT_TIMEOUT,
        workdir: str | None = None,
        stdin: bytes | None = None,
    ) -> RunResult:
        try:
            self.ensure()
            result = self._client.exec(
                self._name,
                ["bash", "-lc", command],
                workspace=OPENSHELL_WORKSPACE,
                workdir=workdir or SANDBOX_WORKSPACE,
                env=None,
                stdin=stdin,
                timeout_seconds=max(1, int(timeout)),
            )
        except Exception as exc:
            if "timeout" in str(exc).lower():
                return RunResult(timed_out=True)
            return RunResult(error=f"{type(exc).__name__}: {exc}")
        return RunResult(
            exit_code=getattr(result, "exit_code", None),
            stdout=_as_text(getattr(result, "stdout", "")),
            stderr=_as_text(getattr(result, "stderr", "")),
        )

    def read_file(self, path: str, max_lines: int = 400) -> str:
        limit = max(1, min(int(max_lines), 5000))
        sandbox_path = self._sandbox_path(path)
        quoted = shlex.quote(sandbox_path)
        command = (
            f"p={quoted}; "
            'if [ -d "$p" ]; then echo "Error reading $p: is a directory"; exit 0; fi; '
            'if [ ! -e "$p" ]; then echo "Error reading $p: does not exist"; exit 0; fi; '
            f'head -n {limit} -- "$p"; '
            f'n=$(wc -l < "$p"); if [ "$n" -gt {limit} ]; then '
            f'echo "... [stopped at {limit} lines]"; fi'
        )
        result = self.run(command)
        if result.error:
            return f"Error reading {path}: {result.error}"
        output = result.stdout.rstrip("\n")
        if not output:
            return f"{path} is empty."
        return _trim(output)

    def list_dir(self, path: str, show_hidden: bool = False) -> str:
        sandbox_path = self._sandbox_path(path)
        quoted = shlex.quote(sandbox_path)
        result = self.run(
            f'if [ ! -d {quoted} ]; then echo "Error listing {path}: not a directory"; '
            f"exit 0; fi; ls -1Ap -- {quoted}"
        )
        if result.error:
            return f"Error listing {path}: {result.error}"
        entries = [line for line in result.stdout.splitlines() if line]
        if not entries:
            return f"{path} is empty."
        if not show_hidden:
            entries = [e for e in entries if not e.startswith(".")]
        if not entries:
            return f"{path} has no visible entries."
        return _trim(f"{path}:\n" + "\n".join(entries))

    def stat(self, path: str) -> FileInfo:
        quoted = shlex.quote(self._sandbox_path(path))
        result = self.run(
            f'if [ -e {quoted} ]; then stat -c "%F|%s|%y" -- {quoted}; '
            "else echo MISSING; fi"
        )
        if result.error:
            return FileInfo(exists=False)
        out = result.stdout.strip()
        if not out or out == "MISSING":
            return FileInfo(exists=False)
        kind, _, rest = out.partition("|")
        size, _, modified = rest.partition("|")
        try:
            count = int(size)
        except ValueError:
            count = 0
        return FileInfo(
            exists=True,
            is_dir=kind.startswith("directory"),
            size=count,
            modified=modified.strip(),
        )

    def write_file(self, path: str, content: str) -> str:
        sandbox_path = self._sandbox_path(path)
        quoted = shlex.quote(sandbox_path)
        tmp = shlex.quote(sandbox_path + ".atlas-tmp")
        # Write beside the target, then rename: never leave a half file behind.
        result = self.run(
            f'mkdir -p -- "$(dirname -- {quoted})" && cat > {tmp} && mv -f -- {tmp} {quoted}',
            stdin=content.encode("utf-8"),
        )
        if result.error:
            self.run(f"rm -f -- {tmp}")
            return f"Error writing {path}: {result.error}"
        if result.exit_code not in (0, None):
            self.run(f"rm -f -- {tmp}")
            detail = result.stderr.strip() or f"exit code {result.exit_code}"
            return f"Error writing {path}: {detail}"
        return f"Wrote {content.count(chr(10)) + 1 if content else 0} lines to {path}."


def build_default_backend(
    sandbox_mount: str | None = None, *, allow_local: bool = False
) -> TerminalBackend:
    """OpenShell when a gateway is reachable; otherwise local only if allowed.

    The local fallback runs commands directly on the host, outside any sandbox.
    It is off by default: an unavailable sandbox disables the terminal agent
    instead of silently dropping the isolation the user asked for.
    """
    try:
        backend = OpenShellBackend(sandbox_mount=sandbox_mount)
        if backend.available():
            return backend
    except Exception:
        pass
    if not allow_local:
        raise RuntimeError(
            "OpenShell is unavailable and the local shell fallback is disabled "
            "(enable 'Allow local shell' in settings if you accept no sandbox)."
        )
    console.print(
        "[yellow]OpenShell unavailable; falling back to the local shell "
        "(no sandbox isolation).[/yellow]"
    )
    return LocalBackend()


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


class TerminalExecutor:
    """Executes one OS task per call, through a persistent terminal backend."""

    #: Class-level defaults so a half-built executor (tests, and any future
    #: embedding) cannot trip over a missing attribute mid-command.
    _cwd: str | None = None
    _backend: TerminalBackend = LocalBackend()
    _environment_text: str = ""
    #: True when commands run in the isolated OpenShell sandbox. There the
    #: permission model auto-approves installs (container-only) but still asks
    #: for host writes, network, secrets and privilege escalation.
    _sandboxed: bool = False
    #: When set, this approver handles the terminal's yes/no prompts instead of
    #: the process-wide events approver. The task graph sets it per run, so a
    #: browser task running in parallel cannot hijack the terminal's approvals.
    _approver = None
    #: Scopes the user allowed "for this chat". Cleared when the sandbox is
    #: restarted (new chat) so a grant never outlives the chat it was given in.
    _grants: set[str] = set()
    _sandbox_mount: str | None = None
    _allow_local: bool = False

    def __init__(
        self,
        model: BaseChatModel,
        cwd: str | None = None,
        backend: TerminalBackend | None = None,
        approver=None,
        sandbox_mount: str | None = None,
        allow_local: bool = False,
        **kwargs,
    ):
        self._model = model
        self._cwd = cwd
        self._sandbox_mount = (
            sandbox_mount or kwargs.get("workspace_host") or kwargs.get("mount")
        )
        self._allow_local = allow_local
        self._grants = set()
        self._owns_backend = backend is None
        self._backend = backend or build_default_backend(
            self._sandbox_mount, allow_local=allow_local
        )
        self._sandboxed = self._backend.kind == "openshell"
        self._stop = threading.Event()
        self._approver = approver
        self._verification_checks: list[dict] = []
        self._environment_text = self._backend.describe_environment()
        self._tools = self._build_tools()
        self._model_with_tools = self._model.bind_tools(self._tools)

    def _ensure_backend(self) -> TerminalBackend:
        """Build the backend on first use after a restart."""
        if "_grants" not in self.__dict__:
            self._grants = set()
        if self._backend is None:
            self._backend = build_default_backend(
                self._sandbox_mount, allow_local=self._allow_local
            )
            self._sandboxed = self._backend.kind == "openshell"
            self._environment_text = self._backend.describe_environment()
        return self._backend

    def restart_sandbox(self) -> None:
        """Drop the sandbox and every chat-scoped grant with it.

        Called when the active chat changes, so two chats can never share
        shell state, files, or approvals. An injected backend is reused (the
        test/embedding seam owns its lifecycle); only grants are cleared.
        """
        self._grants.clear()
        if not getattr(self, "_owns_backend", False):
            return
        try:
            if self._backend is not None:
                self._backend.close()
        except Exception as exc:  # teardown must not raise on shutdown
            console.print(f"[yellow]Sandbox restart failed: {exc}[/yellow]")
        self._backend = None

    def request_approval(self, action: str, detail: str) -> bool:
        """Ask before a gated terminal action. Instance approver wins if set."""
        approver = getattr(self, "_approver", None)
        if approver is not None:
            try:
                return bool(approver(action, detail))
            except Exception:
                return False
        return events.require_approval(action, detail)

    def request_decision(
        self,
        action: str,
        detail: str,
        *,
        risk: str = "",
        scope: str = "",
        explanation: str = "",
    ) -> str:
        """Return `once`, `chat`, or `block` for one action.

        Falls back to an interactive CLI prompt when nothing else is installed,
        and blocks (never allows) when there is no interactive terminal.
        """
        decision_approver = events.get_decision_approver()
        if decision_approver is not None:
            return events.require_decision(
                action, detail, risk=risk, scope=scope, explanation=explanation
            )
        approver = getattr(self, "_approver", None)
        if approver is not None:
            try:
                return "once" if approver(action, detail) else "block"
            except Exception:
                return "block"
        return self._ask_cli(action, detail, risk=risk, explanation=explanation)

    def _ask_cli(
        self, action: str, detail: str, *, risk: str = "", explanation: str = ""
    ) -> str:
        return approval.ask_console(action, detail, risk=risk, explanation=explanation)

    def _authorize(
        self,
        action: str,
        detail: str,
        *,
        risk: str,
        scope: str,
        explanation: str = "",
    ) -> tuple[bool, str]:
        """Allow if a chat grant covers `scope`, else ask once for a decision."""
        for grant in self._grants:
            if grant_covers(grant, scope):
                return True, "granted"
        decision = self.request_decision(
            action,
            approval.redact(detail),
            risk=risk,
            scope=scope,
            explanation=explanation,
        )
        if decision == "chat" and scope and not approval.ungrantable(risk):
            self._grants.add(scope)
        return decision in ("once", "chat"), decision

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def request_stop(self) -> None:
        self._stop.set()

    def clear_stop(self) -> None:
        self._stop.clear()

    def close(self) -> None:
        """Release the backend — deletes an OpenShell sandbox, if any."""
        try:
            if self._backend is not None:
                self._backend.close()
        except Exception as exc:  # teardown must not raise on shutdown
            console.print(f"[yellow]Terminal backend close failed: {exc}[/yellow]")
        self._backend = None

    def run_task(self, task: str, max_iterations: int = 10) -> dict:
        """Run one task to completion and return a structured result.

        Mirrors `BrowserExecutor.run_task`'s shape so the planner can format
        either one the same way.
        """
        self._verification_checks = []
        try:
            self._ensure_backend()
        except Exception as exc:
            events.status("failed", str(exc))
            return {
                "status": "failed",
                "summary": str(exc),
                "milestones": [],
                "clarification_question": None,
                "error": "TerminalBackendUnavailable",
                "verification": {
                    "kind": "terminal",
                    "checks": self._verification_checks,
                },
            }
        messages: list[BaseMessage] = [
            SystemMessage(
                content=OS_EXECUTOR_SYSTEM_PROMPT.format(
                    profile=self._environment_text
                )
            ),
            HumanMessage(content=task),
        ]
        tool_map = {t.name: t for t in self._tools}
        milestones: list[str] = []

        events.status("running", task)

        for _ in range(max_iterations):
            if self._stop.is_set():
                return self._stopped_result(milestones)
            with console.status("OS-Executor: thinking…", spinner="dots"):
                response = self._model_with_tools.invoke(messages)
            if self._stop.is_set():
                return self._stopped_result(milestones)
            messages.append(response)

            if not response.tool_calls:
                events.status("failed", "Stopped without completing the task.")
                return {
                    "status": "failed",
                    "summary": response.content
                    or "OS-Executor stopped without completing the task.",
                    "milestones": milestones,
                    "clarification_question": None,
                    "verification": {
                        "kind": "terminal",
                        "checks": self._verification_checks,
                    },
                }

            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"]

                arg_str = ", ".join(f"{k}={v}" for k, v in args.items())
                table = Table(expand=True, show_header=True, header_style="bold")
                table.add_column("OS-Executor", style="dim", ratio=1)
                table.add_column("Tool", style="cyan", ratio=1)
                table.add_row(response.content or "", f"{name}({arg_str})")
                console.print(table)
                if response.content:
                    events.activity(f"OS-Executor: {response.content}")
                events.activity(f"OS-Executor → {name}({arg_str})")
                events.status("step", f"{name}({arg_str})")

                if name in ("task_complete", "needs_clarification"):
                    messages.append(
                        ToolMessage(
                            content=str(args.get("summary") or args.get("question")),
                            tool_call_id=tc["id"],
                        )
                    )
                    milestones.append(name)
                    if name == "task_complete":
                        events.status(
                            "completed", args.get("summary", "Task completed.")
                        )
                        return {
                            "status": "success",
                            "summary": args.get("summary", "Task completed."),
                            "milestones": milestones,
                            "clarification_question": None,
                            "verification": {
                                "kind": "terminal",
                                "checks": self._verification_checks,
                            },
                        }
                    events.status("clarification", args.get("question", ""))
                    return {
                        "status": "needs_clarification",
                        "summary": args.get("question", ""),
                        "milestones": milestones,
                        "clarification_question": args.get("question"),
                        "verification": {
                            "kind": "terminal",
                            "checks": self._verification_checks,
                        },
                    }

                result = tool_map[name].invoke(args)
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        events.status("failed", f"Reached max iterations ({max_iterations}).")
        return {
            "status": "failed",
            "summary": f"Reached max iterations ({max_iterations}) without completing the task.",
            "milestones": milestones,
            "clarification_question": None,
            "verification": {"kind": "terminal", "checks": self._verification_checks},
        }

    def _stopped_result(self, milestones: list[str]) -> dict:
        events.status("stopped", "Stopped by the user.")
        return {
            "status": "stopped",
            "summary": "Stopped by the user.",
            "milestones": milestones,
            "clarification_question": None,
            "verification": {"kind": "terminal", "checks": self._verification_checks},
        }

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _build_tools(self) -> list:
        executor = self

        @tool(args_schema=RunCommandArgs)
        def run_command(command: str, timeout: int = DEFAULT_TIMEOUT) -> str:
            """Run one shell command and return its output and exit code.

            Read-only commands run unattended. In an isolated sandbox package
            installs run unattended too; writes, network sends, credential
            reads and privilege escalation are shown to the user for approval
            first. Destructive commands are refused outright. Prefer structured
            tools (read_file, list_dir) over cat/ls when one fits.
            """
            return executor._execute(command, timeout)

        @tool(args_schema=ReadFileArgs)
        def read_file(path: str, max_lines: int = 400) -> str:
            """Read a file's contents as text. Better than `cat` — no shell
            parsing, a length cap, and credential files ask first."""
            return executor._read_file(path, max_lines)

        @tool(args_schema=ListDirArgs)
        def list_dir(path: str, show_hidden: bool = False) -> str:
            """List a directory's entries. Better than `ls`, and dotfiles are
            opt-in so the listing stays readable."""
            return executor._list_dir(path, show_hidden)

        @tool(args_schema=WriteFileArgs)
        def write_file(path: str, content: str) -> str:
            """Write a file's contents as text. Better than shell redirection —
            the content is passed verbatim, with no shell parsing of `$` or quotes.
            Needs an absolute path and explicit approval; overwrites are called out."""
            return executor._write_file(path, content)

        @tool(args_schema=TaskCompleteArgs)
        def task_complete(summary: str) -> str:
            """Finish the task successfully and report the end state."""
            return summary

        @tool(args_schema=NeedsClarificationArgs)
        def needs_clarification(question: str) -> str:
            """Stop and ask the user a question you cannot answer yourself."""
            return question

        return [
            run_command,
            read_file,
            list_dir,
            write_file,
            task_complete,
            needs_clarification,
        ]

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _resolve_target(self, path: str) -> tuple[str | None, str]:
        """A write target must be an absolute file path, or the agent must ask."""
        raw = (path or "").strip().strip("'\"")
        if not raw:
            return None, (
                "NEED CLARIFICATION: no destination was given. Ask the user where "
                "the file should be saved (a full absolute path) before creating it."
            )
        if raw.startswith("~"):
            raw = os.path.expanduser(raw)
        if not os.path.isabs(raw):
            return None, (
                f"NEED CLARIFICATION: {path!r} is a relative path. Ask the user "
                "which absolute directory the file belongs in, or resolve it under "
                "the workspace and say where."
            )
        target = os.path.normpath(raw)
        if target.endswith(os.sep) or not os.path.basename(target):
            return None, (
                f"{target} is a directory, not a file. Give the file name the user "
                "asked for."
            )
        return target, ""

    def _read_file(self, path: str, max_lines: int = 400) -> str:
        verdict = inspect_path(path)
        decision = "auto"
        if verdict.kind == ASK:
            allowed, decision = self._authorize(
                "read_file",
                f"read_file({path!r})",
                risk=verdict.risk,
                scope=verdict.scope,
                explanation=verdict.reason,
            )
            events.activity(f"shell review · {verdict.risk} · {decision} · {verdict.scope}")
            if not allowed:
                return (
                    f"The user BLOCKED reading {path}. Do not retry it or read it "
                    "through another command. Say what you needed and why, or continue "
                    "without it."
                )
        return self._ensure_backend().read_file(path, max_lines)

    def _list_dir(self, path: str, show_hidden: bool = False) -> str:
        verdict = inspect_path(path)
        if verdict.kind == ASK:
            allowed, decision = self._authorize(
                "list_dir",
                f"list_dir({path!r})",
                risk=verdict.risk,
                scope=verdict.scope,
                explanation=verdict.reason,
            )
            events.activity(f"shell review · {verdict.risk} · {decision} · {verdict.scope}")
            if not allowed:
                return (
                    f"The user BLOCKED listing {path}. Do not retry it or list it "
                    "through another command."
                )
        return self._ensure_backend().list_dir(path, show_hidden)

    def _record_check(self, action: str, kind: str, status: str, detail: str) -> None:
        # Tests build executors via __new__, so the list may not exist yet.
        checks = getattr(self, "_verification_checks", None)
        if checks is None:
            checks = self._verification_checks = []
        checks.append(
            {
                "action": action,
                "kind": kind,
                "status": status,
                "detail": detail,
            }
        )

    def _write_file(self, path: str, content: str) -> str:
        target, complaint = self._resolve_target(path)
        if complaint:
            return complaint
        backend = self._ensure_backend()
        info = backend.stat(target)
        if info.is_dir:
            return f"Error: {target} is a directory. Ask which file to write."
        verdict = inspect_path(target, write=True)
        allowed, decision = self._authorize(
            "write_file",
            f"write_file({target!r}) → {info.describe()}",
            risk=verdict.risk,
            scope=verdict.scope,
            explanation=(
                f"{verdict.reason} The target is {info.describe()}"
                + (
                    "; writing will replace it."
                    if info.exists and not info.is_dir
                    else "."
                )
            ),
        )
        events.activity(f"shell review · {verdict.risk} · {decision} · {verdict.scope}")
        if not allowed:
            return (
                f"The user BLOCKED writing {target}. Do not retry it. Choose "
                "another approach or stop and report."
            )
        message = backend.write_file(target, content)
        # Re-stat: the write must be visible on the filesystem, not just claimed.
        after = backend.stat(target)
        raw = len(content.encode("utf-8"))
        crlf = len(content.replace("\n", "\r\n").encode("utf-8"))
        if message.startswith("Wrote") and after.exists and after.size in (raw, crlf):
            self._record_check(
                "write_file", "write", "verified", f"{target} is {after.size} B"
            )
        else:
            self._record_check(
                "write_file",
                "write",
                "failed",
                f"{message} (size={after.size}, expected={raw})",
            )
        return message

    def _execute(self, command: str, timeout: int) -> str:
        """Classify, gate, run. The permission model decides before we run."""
        self._ensure_backend()
        verdict = classify(command, sandbox=self._sandboxed)
        decision = "auto"

        if verdict.kind == REFUSE:
            # Not approvable. There is no prompt here on purpose.
            events.activity(f"shell review · {verdict.risk} · refused · {command}")
            lines = [
                "REFUSED: this command is not runnable.",
                f"Command: {command}",
                f"Reason: {verdict.reason}",
                "Do not retry it or find another route to the same effect. "
                "Finish whatever else the task needs and report what is blocked.",
            ]
            if verdict.safer:
                lines.append(f"Safer alternative: {verdict.safer}")
            self._record_check(command, "command", "failed", "refused by policy")
            return "\n".join(lines)

        if verdict.kind == ASK:
            allowed, decision = self._authorize(
                "run_command",
                command,
                risk=verdict.risk,
                scope=verdict.scope,
                explanation=verdict.reason,
            )
            events.activity(
                f"shell review · {verdict.risk} · {decision} · {verdict.scope} · {command}"
            )
            if not allowed:
                message = (
                    "The user BLOCKED this command. Do not retry it. "
                    "Choose a different approach or stop and report."
                )
                if verdict.safer:
                    message += f"\nSafer alternative: {verdict.safer}"
                self._record_check(command, "command", "failed", "blocked by user")
                return message
        else:
            events.activity(
                f"shell review · {verdict.risk} · {decision} · {verdict.scope} · {command}"
            )

        result = self._ensure_backend().run(
            command,
            timeout=max(1, int(timeout)),
            workdir=self._cwd,
        )

        if result.timed_out:
            self._record_check(command, "command", "failed", "timed out")
            return f"TIMEOUT: `{command}` did not finish in {timeout}s."
        if result.error:
            self._record_check(command, "command", "failed", result.error)
            return f"Error running command: {result.error}"

        if result.exit_code == 0:
            self._record_check(command, "command", "verified", "exit code 0")
        elif result.exit_code is None:
            self._record_check(
                command, "command", "inconclusive", "exit code unavailable"
            )
        else:
            self._record_check(
                command, "command", "failed", f"exit code {result.exit_code}"
            )

        parts = []
        if verdict.hint:
            parts.append(f"HINT: {verdict.hint}")
        if result.stdout.strip():
            parts.append(result.stdout.strip())
        if result.stderr.strip():
            parts.append(f"[stderr]\n{result.stderr.strip()}")
        if result.exit_code not in (0, None):
            parts.append(f"[exit code: {result.exit_code}]")
        body = _trim("\n".join(parts)) if parts else "(no output)"
        return f"{verdict.reason}\n\n{body}"


# Backwards-compatible alias while the rest of the tree migrates to the new name.
OsExecutor = TerminalExecutor

__all__ = [
    "MAX_OUTPUT_CHARS",
    "DEFAULT_TIMEOUT",
    "OPENSHELL_WORKSPACE",
    "SANDBOX_WORKSPACE",
    "RunResult",
    "TerminalBackend",
    "LocalBackend",
    "OpenShellBackend",
    "build_default_backend",
    "TerminalExecutor",
    "OsExecutor",
]
