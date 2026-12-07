# ATLAS — Installation Guide

This guide installs and runs the complete ATLAS project from this repository.

## 1. Prerequisites

| Requirement | Version / notes |
|---|---|
| Python | 3.14 (minimum 3.13). The project is pinned in `Source Code/.python-version`. |
| uv | Python package and environment manager: <https://docs.astral.sh/uv/> |
| bun | Frontend package manager: <https://bun.sh/> |
| Node.js | Installed automatically with bun or Electron tooling; needed for the UI build |
| PostgreSQL | Optional but recommended for history, schedules and login |
| Ollama | Optional local model server: <https://ollama.com/> |
| Model API key | Optional; any supported provider can be configured in `.env` or Settings |
| Playwright Chrome | Installed in step 3 |
| OpenShell | Linux only, optional; required for the isolated terminal sandbox |
| CUA Driver | Installed as a Python dependency by `uv sync`; no separate install |

**Supported platforms:** Windows 10/11 and Linux. Native desktop automation is verified
on Windows. On Linux, X11/XWayland gets the full toolset; native Wayland has accessibility
limits described in the main README.

## 2. Get the project

```bash
git clone https://github.com/TheGamingGod85/MajorProject_Group04_ATLAS.git
cd MajorProject_Group04_ATLAS
```

All source code is inside the `Source Code` folder.

```bash
cd "Source Code"
```

## 3. Install Python dependencies

```bash
uv sync
uv run playwright install chrome
```

`uv sync` creates `.venv`, installs every Python dependency and installs the project in
editable mode. `playwright install chrome` downloads the browser binary used by the
browser agent.

If you prefer pip instead of uv:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r ..\Requirements.txt
playwright install chrome
```

`Requirements.txt` at the repository root contains the Python dependencies generated
from `Source Code/pyproject.toml`. The UI dependencies are in
`Source Code/app/package.json`.

## 4. Configure environment variables

```bash
# Windows
copy .env.example .env
# Linux / macOS
cp .env.example .env
```

Open `.env` and set at least one model provider. The defaults can work with local Ollama;
API keys are only needed for cloud providers.

Common settings:

| Variable | Purpose |
|---|---|
| `PLANNER_PROVIDER` | Planner provider: `ollama`, `openrouter`, etc. |
| `PLANNER_MODEL` | Planner model name |
| `OPENROUTER_API_KEY` | OpenRouter key, if used |
| `EXECUTOR_PROVIDER` | Browser executor provider |
| `OLLAMA_EXECUTOR_MODEL` | Vision-capable model used by the browser executor |
| `OLLAMA_MODEL` | Local fallback model |
| `BROWSER_ENV` | `playwright`, `edge` or `browserbase` |
| `PLAYWRIGHT_HEADLESS` | `true` to hide the browser window |
| `CHROME_PROFILE_PATH` | Optional persistent Chrome profile |
| `BROWSERBASE_API_KEY` / `BROWSERBASE_PROJECT_ID` | Browserbase credentials, if used |
| `GROQ_API_KEY` | Optional speech-to-text provider |
| `AZURE_SPEECH_KEY` / `AZURE_SPEECH_REGION` | Optional Azure text-to-speech |
| `GOOGLE_API_KEY` | Optional Gemini key |

Never commit `.env`; it is ignored by Git.

## 5. Set up PostgreSQL (optional but recommended)

Create a database:

```bash
createdb atlas
```

Apply the schema from the repository root:

```bash
psql -d atlas -f "Database/ATLAS_PostgreSQL_Schema.sql"
```

Or start the app and use the **Database Setup** screen, which can apply the same schema
automatically. Without PostgreSQL the app still starts, but chat history, schedules and
per-user isolation are unavailable.

## 6. Run the desktop app

```bash
cd app
bun install
bun start
```

`bun start` builds the React frontend and launches Electron. The first run shows the
database gate, then login. An unknown username creates a local account.

For frontend development:

```bash
bun run dev
```

## 7. Run the CLI (optional)

From `Source Code`:

```bash
uv run major-browser-agent
```

## 8. Run the MCP server (optional)

```bash
uv run major-browser-mcp
```

This exposes the high-level `atlas_run` tool to external MCP clients. Low-level browser
actions stay private.

## 9. OpenShell sandbox (Linux only, optional)

`uv sync` installs the Python client SDK. The sandbox itself needs the OpenShell CLI and
gateway on the host:

```bash
uv run atlas-setup            # check CLI, gateway and container runtime
uv run atlas-setup --install  # install the official gateway, then verify
```

Without a reachable gateway the terminal agent is disabled; browser automation keeps
working. The **Allow local shell fallback** setting runs commands directly on the host
without a sandbox and should only be enabled deliberately.

## 10. Run tests

```bash
uv run pytest
cd app
bun run build
bun run check:markdown
```

## 11. Build a distributable (optional)

```bash
uv run python build.py
```

On Windows this produces an NSIS installer in `release/`. On Linux it produces AppImage
and `.deb` packages. Build on each target OS; PyInstaller and electron-builder do not
cross-compile.

## Troubleshooting

| Problem | Check |
|---|---|
| `uv` not found | Install uv and restart the terminal |
| Python version error | `uv python install 3.14`, then `uv sync` again |
| Browser does not open | Run `uv run playwright install chrome` |
| Model calls fail | Check provider settings and keys in `.env` or Settings; make sure Ollama is running if selected |
| No chat history or schedules | PostgreSQL is not connected; complete the database setup |
| Terminal agent unavailable | OpenShell gateway is not reachable; use the local fallback setting deliberately |
| Desktop tools fail on Linux Wayland | Use an X11/XWayland session, or use the accessibility-token route |
| Electron build fails | Delete `app/node_modules`, run `bun install` again |

## Repository layout reminder

- `Source Code/` — Python agent runtime and Electron UI
- `Database/` — PostgreSQL schema
- `Documentation/` — synopsis, log report and patent
- `Diagrams/` — ER, DFD, UML and architecture diagrams
- `Screenshots/` — interface screenshots
- `Research Paper/` — paper and certificates
- `Presentation/` — PPT and poster
- `Requirements.txt` — Python dependencies
- `README.md` — project overview
