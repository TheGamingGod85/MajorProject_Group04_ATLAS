# ATLAS Database

`ATLAS_PostgreSQL_Schema.sql` is the schema used by the application. It is generated from
`Source Code/src/major_browser_agent/db/schema.py`, which is the single source of truth
for both the automatic setup path and the manual SQL path.

## Apply the schema

```bash
createdb atlas
psql -d atlas -f "ATLAS_PostgreSQL_Schema.sql"
```

From the repository root:

```bash
psql -d atlas -f "Database/ATLAS_PostgreSQL_Schema.sql"
```

The script uses `CREATE TABLE IF NOT EXISTS`, so it is safe to run more than once.

## Tables

| Table | Purpose |
|---|---|
| `users` | Local accounts and password hashes |
| `tasks` | Submitted tasks and their status |
| `approvals` | Approval requests and responses |
| `execution_logs` | Per-action execution history |
| `task_results` | Final result and verification verdict |
| `scheduled_tasks` | Recurring tasks and next run time |

PostgreSQL is optional for a first run, but history, schedules and per-user isolation
require it. The app can also create the schema from its Database Setup screen.
