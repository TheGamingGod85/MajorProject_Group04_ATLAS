# ATLAS Desktop UI

Electron + React + TypeScript frontend for ATLAS. It provides the chat workspace, live
browser pane, history sidebar, schedules, settings, voice controls and approval prompts.

The Python agent runtime lives one level up in `src/major_browser_agent/`.

## Run

```bash
bun install
bun start
```

`bun start` builds the frontend and launches Electron.

## Develop

```bash
bun run dev        # Vite dev server
bun run build      # type-check and production bundle
bun run lint       # oxlint
bun run check:markdown
```

The Electron main process is in `electron/main.cjs`; the bridge to the Python runtime is
started from there.

See the repository root `README.md` and `Installation Guide/INSTALLATION.md` for the full
setup, including Python, PostgreSQL and model providers.
