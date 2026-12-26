#!/usr/bin/env python3
"""Build ATLAS for the current OS (needs only bun + uv, no Node/npm).

    uv run python build.py               # Windows -> NSIS installer into release/
    uv run python build.py               # Linux   -> AppImage + .deb into release/
    uv run python build.py --with-env    # also pack .env (contains API keys —
                                         # personal builds only, never share)

Steps:
  1. bun install + frontend build (tsc + vite)
  2. PyInstaller  -> build/bridge/major-bridge[.exe]   (frozen agent bridge)
  3. playwright install chromium -> build/browsers/    (shipped in the package,
     the app points PLAYWRIGHT_BROWSERS_PATH at it so target machines need no
     browser download)
  4. electron-builder -> release/

Runs natively: PyInstaller/electron-builder cannot cross-compile, so build
once on Windows and once on Linux to get both packages.

If the frozen bridge ever complains about a missing Python module at runtime,
add --hidden-import <module> to the pyinstaller step below.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
BUILD = ROOT / "build"
RELEASE = ROOT / "release"


def need(name: str) -> str:
    found = shutil.which(name)
    if not found:
        sys.exit(f"build: '{name}' is not on PATH — install it first.")
    return found


def sh(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    print(f"\n== {' '.join(cmd)}   [{cwd.name}]", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the ATLAS Electron app + frozen agent bridge."
    )
    parser.add_argument(
        "--with-env",
        action="store_true",
        help="bundle .env (contains API keys — personal builds only)",
    )
    args = parser.parse_args()

    system = platform.system()
    if system == "Windows":
        target = "--win"
    elif system == "Linux":
        target = "--linux"
    else:
        sys.exit(f"build: unsupported OS {system!r} — build on Windows or Linux.")

    bun = need("bun")
    uv = need("uv")

    # 1) Frontend
    sh([bun, "install"], APP)
    sh([bun, "run", "build"], APP)

    # 2) Frozen agent bridge
    bridge_dir = BUILD / "bridge"
    if bridge_dir.exists():
        shutil.rmtree(bridge_dir)
    sh(
        [
            uv,
            "run",
            "--with",
            "pyinstaller",
            "pyinstaller",
            "--noconfirm",
            "--onefile",
            "--name",
            "major-bridge",
            "--paths",
            "src",
            "--collect-all",
            "playwright",
            "--collect-all",
            "cua_driver",
            "--collect-all",
            "onnx_asr",
            "--collect-all",
            "onnxruntime",
            "--hidden-import",
            "huggingface_hub",
            "--distpath",
            str(bridge_dir),
            "--workpath",
            str(BUILD / "pyi"),
            "--specpath",
            str(BUILD),
            "tools/bridge_entry.py",
        ],
        ROOT,
    )

    # 3) Chromium for the packaged app (PLAYWRIGHT_BROWSERS_PATH is pointed
    #    here by electron/main.cjs when app.isPackaged).
    browsers_dir = BUILD / "browsers"
    browsers_dir.mkdir(parents=True, exist_ok=True)
    sh(
        [uv, "run", "playwright", "install", "chromium"],
        ROOT,
        env={**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(browsers_dir)},
    )

    # 4) .env staging (opt-in — it holds API keys)
    staged_env = bridge_dir / ".env"
    if args.with_env:
        source_env = ROOT / ".env"
        if not source_env.exists():
            sys.exit("build: --with-env given but there is no .env at the repo root")
        shutil.copy(source_env, staged_env)
    elif staged_env.exists():
        staged_env.unlink()  # leftover from an earlier --with-env run

    # 5) Electron package
    sh([bun, "x", "electron-builder", target, "--publish", "never"], APP)

    print(f"\nDone — installers in {RELEASE}:")
    for item in sorted(RELEASE.glob("*")):
        if item.is_file():
            print(f"  {item.name}  ({item.stat().st_size // (1024 * 1024)} MB)")
    if target == "--linux":
        print(
            "\nnote: chromium needs system libraries on Linux "
            "(libnss3, libatk, …) — once, as root:\n"
            "      uv run playwright install-deps chromium"
        )
    if not args.with_env:
        print(
            "\nnote: .env was NOT bundled. The packaged app reads .env from its "
            "data dir\n      (Electron userData) if you drop one there; "
            "otherwise built-in defaults apply."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"build: step failed with exit code {exc.returncode}")
