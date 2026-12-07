"""`uv run atlas-setup` — check or install the host side of the shell agent.

The `openshell` wheel in `pyproject.toml` is a client SDK: it reaches a gateway
but never installs one. The real bootstrap lives in
``scripts/install-openshell.sh`` so it works without uv; this entry point just
runs it from the repository and gives a clear answer on non-Linux hosts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .os_detect import is_linux

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install-openshell.sh"

MANUAL = (
    "curl -LsSf https://raw.githubusercontent.com/NVIDIA/OpenShell/main/install.sh | sh"
)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not is_linux():
        print("The terminal agent runs on Linux only, so there is nothing to set up here.")
        print("The browser agent works without OpenShell.")
        return 0
    if not SCRIPT.is_file():
        print(f"Bootstrap script not found: {SCRIPT}")
        print(f"Install OpenShell manually: {MANUAL}")
        return 2
    return subprocess.run(["/bin/sh", str(SCRIPT), *args]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
