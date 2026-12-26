# ATLAS — Autonomous Task & Localized Action System

**Major Project — Group 04 (Team ID: G4)**

Department of Computer Science and Engineering
Acropolis Institute of Technology & Research, Indore
Affiliated to Rajiv Gandhi Proudyogiki Vishwavidyalaya, Bhopal
Semester 7, Section CS1 — July–December 2026

ATLAS is an AI-powered autonomous computer-use agent. It accepts natural-language
instructions from a desktop chat interface, plans the work, routes each step to the
right specialist agent, and carries out the task through controlled browser, terminal
and native desktop automation. Risky actions pause for explicit user approval, and
every action is logged and verified.

---

## Abstract

Modern computer workflows involve many repetitive, multi-step operations across
applications, browsers and operating systems. ATLAS provides a single natural-language
interface for these tasks. A planner decomposes the request, a browser agent handles
web interaction, a terminal agent handles shell operations, and a desktop agent controls
native application windows.

The system is built as an Electron + React desktop application with a Python agent
runtime and optional PostgreSQL persistence. It includes an approval gate for privileged
or sensitive operations, independent verification of observed results, failure recovery,
scheduled tasks, per-user chat history, voice input, and an MCP server for external
orchestrators. The design keeps autonomous execution useful without hiding what the
agent is doing or giving it unrestricted access.

## Objectives

- Understand natural-language task instructions and produce an executable plan.
- Coordinate specialized browser, terminal and native desktop agents.
- Provide a chat-based desktop interface for input, monitoring and approvals.
- Execute multi-step computer tasks under controlled permissions.
- Require explicit approval for privileged, destructive or sensitive operations.
- Verify results from observed state instead of trusting an action's return value.
- Recover from failures where possible, and stop safely when recovery is not possible.
- Persist tasks, approvals, execution logs, results and schedules in PostgreSQL.
- Support text and voice input, scheduled tasks and external MCP clients.
- Keep the complete project, documentation and evidence reproducible in one repository.

## Key Features

| Area | What it does |
|---|---|
| Planner | Decomposes a request, keeps conversation memory, routes each step to the correct backend |
| Browser Agent | Playwright/Edge/Browserbase automation with DOM-aware reading, clicking, typing, navigation, tabs and media control |
| Terminal Agent | Shell tools over the local backend or an isolated OpenShell sandbox, with distro detection and `os_permit` risk verdicts |
| Desktop Agent | Native Windows/Linux window control through the official CUA Driver MCP: accessibility tree, screenshots, click, type, hotkey, drag and app launch |
| Approval Policy | One argument-aware approval gate for every backend, credential redaction, Block / This Chat / Once choices |
| Verification | URL/DOM fingerprints, exit codes and post-write checks, driver effects; results are `verified`, `failed` or `inconclusive` |
| Scheduling | Create recurring tasks in the UI or chat; schedules survive restart and fire while the app runs |
| Persistence | PostgreSQL tables for users, tasks, approvals, execution logs, task results and schedules |
| Desktop UI | Electron + React chat workspace, live browser pane, history sidebar, schedules, settings and approval prompts |
| Voice | Speech-to-text and text-to-speech pipeline configurable in Settings |
| MCP | One high-level `atlas_run` tool for external orchestrators such as Claude Desktop or Cursor |

## System Architecture

![ATLAS system architecture](Diagrams/System%20Arch.jpeg)

| Layer | Component | Responsibility |
|---|---|---|
| Interface | Electron + React (`Source Code/app/`) | Chat, browser pane, schedules, settings, approvals |
| Coordination | `planner.py` | Conversation, memory, plan-then-delegate, backend routing |
| Runtime | `core/` | Shared computer-use runtime, approval policy and verifier |
| Specialists | `executor.py`, `terminal.py`, `desktop/` | Browser, terminal and native desktop execution |
| Integration | `mcp/` | MCP server exposing the high-level `atlas_run` tool |
| Storage | `db/` + PostgreSQL | Schema, users, tasks, approvals, logs, results and schedules |

More views are available in the [Diagrams](Diagrams/README.md) folder: ER diagram, data-flow
diagram, use-case diagram, class diagram, sequence diagram, state-transition diagram,
activity diagram, component-deployment diagram, Gantt chart and architecture views.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Planner, agents, runtime, verification, database access |
| Electron + React + TypeScript | Desktop application and chat interface |
| Vite + Tailwind CSS | UI build and styling |
| PostgreSQL | Persistent users, tasks, approvals, execution logs and results |
| Playwright / Browserbase | Browser automation |
| CUA Driver MCP | Native desktop window and accessibility control |
| OpenShell | Optional isolated Linux sandbox for terminal tasks |
| Ollama / OpenRouter / Gemini / Groq / Azure | Configurable model, speech and voice providers |
| MCP | Standard tool interface for external AI clients |
| uv | Python dependency and environment management |
| bun | Frontend dependency management and build |

## Repository Structure

```text
MajorProject_Group04_ATLAS/
├── README.md
├── Requirements.txt
├── Installation Guide/
│   └── INSTALLATION.md
├── Documentation/
│   ├── Synopsis/
│   ├── Report/
│   └── Patent/
├── Source Code/
│   ├── app/                      # Electron + React desktop UI
│   ├── src/major_browser_agent/  # Planner, agents, core, MCP and database
│   ├── tests/                    # Python test suite
│   ├── scripts/
│   ├── tools/
│   ├── static/
│   ├── main.py
│   ├── build.py
│   ├── pyproject.toml
│   ├── uv.lock
│   └── .env.example
├── Database/
│   ├── ATLAS_PostgreSQL_Schema.sql
│   └── README.md
├── Screenshots/
├── Diagrams/
├── Research Paper/
│   ├── G4_ATLAS_ResearchPaper.pdf
│   └── Certificates/
└── Presentation/
    ├── G4_ATLAS_PPT.pptx
    └── G4_ATLAS_Poster.pdf
```

## Getting Started

Full prerequisites and platform notes are in the
[Installation Guide](Installation%20Guide/INSTALLATION.md).

Quick start after installing Python 3.14, uv, bun and (optionally) PostgreSQL:

```bash
cd "Source Code"
uv sync
uv run playwright install chrome

cp .env.example .env      # then fill in your model / API keys

cd app
bun install
bun start
```

The app opens to a database setup gate, then username/password login, then the chat
workspace. The CLI is available with `uv run major-browser-agent` from the
`Source Code` folder.

## Database

The PostgreSQL schema is in
[Database/ATLAS_PostgreSQL_Schema.sql](Database/ATLAS_PostgreSQL_Schema.sql). It creates
the `users`, `tasks`, `approvals`, `execution_logs`, `task_results` and
`scheduled_tasks` tables. The app can apply the schema automatically from the database
setup screen, or it can be applied manually:

```bash
createdb atlas
psql -d atlas -f "Database/ATLAS_PostgreSQL_Schema.sql"
```

The database is optional for a first run; history, schedules and multi-user isolation
need it.

## Screenshots

| Main workspace | Task execution |
|---|---|
| ![Main workspace](Screenshots/01-main-workspace.png) | ![Task execution](Screenshots/03-task-execution.png) |

| Verification results | Scheduled tasks |
|---|---|
| ![Verification results](Screenshots/04-verification-results.png) | ![Scheduled tasks](Screenshots/05-scheduled-tasks.png) |

More screens are in the [Screenshots](Screenshots) folder.

## Documentation

| Document | File |
|---|---|
| Project synopsis | [G4_ATLAS_Synopsis.pdf](Documentation/Synopsis/G4_ATLAS_Synopsis.pdf) |
| Project log report | [G4_ATLAS_LogReport.pdf](Documentation/Report/G4_ATLAS_LogReport.pdf) |
| Patent document | [G4_ATLAS_Patent.pdf](Documentation/Patent/G4_ATLAS_Patent.pdf) |
| Research paper | [G4_ATLAS_ResearchPaper.pdf](Research%20Paper/G4_ATLAS_ResearchPaper.pdf) |
| Research paper certificates | [Certificates](Research%20Paper/Certificates) |
| Project presentation | [G4_ATLAS_PPT.pptx](Presentation/G4_ATLAS_PPT.pptx) |
| Project poster | [G4_ATLAS_Poster.pdf](Presentation/G4_ATLAS_Poster.pdf) |
| Installation guide | [INSTALLATION.md](Installation%20Guide/INSTALLATION.md) |
| All diagrams | [Diagrams](Diagrams) |

The research paper, **“A Comparative Study of Architectures for LLM-Based Computer-Use
Agents: Planning, Grounding, Safety and Evaluation”**, was published in the
*International Journal of Scientific Research in Engineering and Management (IJSREM)*,
Volume 10, Issue 12, December 2026 (DOI: 10.55041/IJSREM69856).

## Testing

From the `Source Code` folder:

```bash
uv run pytest
cd app
bun run build
bun run check:markdown
```

The Python suite covers the planner, browser/DOM tools, terminal and desktop agents,
approval policy, scheduling, chat isolation, MCP, core runtime and verification.

## Team

| Member | Enrollment | Role |
|---|---|---|
| Akshat Khandelwal | 0827CS231028 | Project Lead, Frontend Developer, Documentation |
| Aayushya Lakkadwala | 0827CS231008 | Backend Developer, Documentation |
| Aharnish Bagchi | 0827CS231022 | AI/ML Developer, Documentation |

**Project Guide:** Prof. Kavita Namdev, Assistant Professor, Department of Computer Science and Engineering, Acropolis Institute of Technology and Research, Indore

**Assistant Professor of Practice:** Mr. Pawan Parmar, Accenture

## Repository Monitoring

This repository is the single maintained submission for Group 04. All group members
are collaborators. The repository link has been shared with the project guide for
monitoring; the guide has been granted access as required by the department.

---

*Academic major project, Acropolis Institute of Technology & Research, Indore (2026).*
