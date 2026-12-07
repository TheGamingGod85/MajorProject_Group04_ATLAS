"""Shim so `python main.py` keeps working; the real entry point lives in src/."""

from major_browser_agent.main import main

if __name__ == "__main__":
    raise SystemExit(main())
