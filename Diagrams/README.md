# ATLAS — Project Diagrams

This folder contains the design and documentation diagrams for ATLAS. Each section
shows the diagram and a short description of what it represents. Click an image to open
it at full size.

## System Architecture

![System Architecture](System%20Arch.jpeg)

High-level view of ATLAS showing the Electron/React desktop UI, Python planner,
specialized browser/terminal/desktop agents, MCP layer and PostgreSQL storage.

## Component Deployment Diagram

![Component Deployment Diagram](Component%20Deployment%20Diagram.png)

Shows how the desktop UI, Python bridge, agent runtime, external tools and database are
deployed and connected at runtime.

## Data Flow Diagram

![Data Flow Diagram](Data%20Flow%20Diagram.png)

Traces a user task from input through planning, agent selection, permission checks,
execution and verification, including the data written to PostgreSQL.

## ER Diagram

![ER Diagram](ER%20Diagram.png)

Database entities — `users`, `tasks`, `approvals`, `execution_logs`, `task_results` and
`scheduled_tasks` — and their primary/foreign-key relationships.

## Use Case Diagram

![Use Case Diagram](Use%20Case.png)

Actors and the main tasks they perform: submit instructions, monitor execution, approve
sensitive actions and review task results.

## Activity Diagram

![Activity Diagram](Activity%20Diagram.png)

End-to-end control flow for a task, including planning, routing, approval, execution,
verification and failure recovery.

## Sequence Diagram

![Sequence Diagram](Sequence%20Diagram.png)

Time-ordered interaction between the user, desktop UI, planner, specialist agents,
approval gate and database.

## State Transition Diagram

![State Transition Diagram](State%20Transition.png)

Lifecycle of a task through pending, running, awaiting approval, completed, failed and
recovery states.

## Class Diagram

![Class Diagram](class%20diagram.png)

Main runtime classes and their relationships, including the planner, core runtime,
executors, approval policy, verifiers and database services.

## Batch Sequential Architecture

![Batch Sequential Architecture](Batch%20Sequential%20Architecture.png)

Pipeline architecture where a request passes through ordered stages such as planning,
execution and verification.

## Pipe-and-Filter Architecture

![Pipe and Filter Architecture](Pipe%20%26%20Filter%20Arch.png)

Architectural view of ATLAS as a sequence of processing filters connected by data flow
between the user, agents and verifier.

## Graphical View

![Graphical View](Graphical%20View.png)

Graphical overview of the ATLAS system and its main components in a single presentation
view.

## Gantt Chart

![Gantt Chart](Gantt%20Chart.jpeg)

Project timeline and milestone schedule, from team formation and synopsis through
implementation, research paper, poster, report and video submission.
