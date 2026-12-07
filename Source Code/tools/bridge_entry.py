"""PyInstaller entry point: builds the standalone major-bridge executable."""

import os

from dotenv import load_dotenv

# Packaged app runs with cwd = Electron userData. Load .env from there BEFORE
# the package imports (its own load_dotenv() walks from the bundle dir and
# won't find it).
load_dotenv(os.path.join(os.getcwd(), ".env"))

from major_browser_agent.bridge import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
