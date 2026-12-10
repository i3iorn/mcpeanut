# mcpeanut — Architecture Remediation Plan

**Purpose:** Fix the architectural issues found during review of the current
daemon/IPC implementation. Goal: converge the CLI into a thin client over a
single background agent process that can actually execute coding work (not just
validate it), with clean async task lifecycle, safe concurrency, and a working
watcher/scheduler disturbance loop.

**Status:** Phases A–F implemented (F: `runtime.reload_config()` +
`DaemonConfig.load()` + daemon `reload` IPC / `mcpeanut daemon reload`,
applying watch paths/intervals/ntfy live; socket/db/versionsdir changes
reported as restart-required).

---

## How mcpeanut fits together today

```
FOREGROUND CLIENT (mcpeanut)                    BACKGROUND DAEMON (mcpeand)
─────────────────────                           ─────────────────────────
mcpeanut coding "fix bug"                       ┌─────────────────────┐
mcpeanut validate <id>                          │ Command router      │
mcpeanut tasks                                  │   (IPC dispatch)    │
mcpeanut logs --follow                          └──────────┬──────────┘
                                                         │ IPC (socket/TCP)
                              ┌──────────────────────────┴──────────────────────────┐
                              │                 Task Orchestrator (CodingEngine)    │
                              │   snapshot → patch → diff-validate → accuracy suite │
                              │   → persist (TaskStateStore)                        │
                              └──────────────────────────┬──────────────────────────┘
                                                         │
                              ┌──────────────────────────┴──────────────────────────┐
                              │  Persistence: TaskStateStore (SQLite) + VersionStore│
                              │  (git snapshots). Resumable across restarts.        │
                              └──────────────────────────┬──────────────────────────┘
                                                         │
                              ┌──────────────────────────┴──────────────────────────┐
                              │  Observability: JSONL logs + findings + alerts      │
                              │  (logs/mcpeanut.jsonl, optional Ntfy/push)          │
                              └─────────────────────────────────────────────────────┘
```

The *pieces* exist, but they are not yet integrated into a coherent background agent.

---

## Issues

### I-1 — Forked runtime: two implementations of `coding`/`validate`

**Problem.** `mcpeanut coding` and `mcpeanut validate` each have two code paths:

| Daemon state | Code path |
|--------------|-----------|
| Running | IPC handlers in `daemon.py` (`_handle_run_task`, `_handle_validate_task`) |
| Stopped | Direct CLI modules `coding_command.py`, `validate_command.py` |

Same command, different implementation, different behavior depending on whether the daemon happens to be up. This violates the plan's "thin client" principle — the client isn't thin; it carries full agent logic that is duplicated inside the daemon. The two paths can and will diverge.

**Desired state.** One implementation of task execution and validation. When the daemon is running, the CLI is a thin client that sends an IPC request and waits for the response. When the daemon is stopped, the CLI fails fast with exit code 2 and a clear message ("daemon not running: `mcpeanut daemon start`"). Standalone direct-execution entry points remain available for users who choose not to run a daemon, but they call the same shared core logic.

---

### I-2 — IPC task creation bypasses the engine

**Problem.** `_handle_run_task` in `daemon.py:321` constructs `TaskState` and `TaskRequirements` inline instead of calling `CodingEngine.start_task`. Consequences:

- It skips `extract_requirements()`, so `relevant_files` is empty and `build_plan()` produces an empty plan — the task does nothing useful.
- It uses `TaskStatus.CREATED` while `start_task()` uses `TaskStatus.PENDING` — inconsistent status vocabulary across the same system.
- Patch validation, snapshot, and finding logic in the engine is never reached.

**Desired state.** `_handle_run_task` delegates to `engine.start_task(prompt, workspace)` then `engine.run(task_id)`. Status values (`PENDING`/`IN_PROGRESS`/`COMPLETED`/`FAILED`) and requirement extraction are identical whether the task was submitted via IPC or directly.

---

### I-3 — Synchronous blocking execution with no async mode

**Problem.** `_handle_run_task` calls `self._engine.run(task_id)` **synchronously** inside the IPC handler thread. With `ThreadingMixIn`, each running task ties up a request-handler thread for the entire duration of the task. There is no:

- `--nowait` — return a task-id immediately and let the daemon finish in the background
- `--wait` / polling — block until the task reaches a terminal state
- task queue or worker pool — unbounded thread growth is possible

**Desired state.** Task submission is non-blocking. The daemon accepts the task, persists it as `CREATED`, returns the `task_id` immediately, and hands execution to a bounded background worker pool. The client can poll `task_status` or block with `--wait` until the task reaches `COMPLETED`/`FAILED`.

---

### I-4 — The daemon cannot do real agent work

**Problem.** The daemon's `CodingEngine` uses `NullPatchHandler`, which records intent without touching files. There is no LLM provider, no MCP tool execution, no tool executor inside the daemon. All real agent machinery — MCP servers, LLM provider, tool executor, orchestrator — lives only in `cli.py`'s one-shot/interactive foreground path. The daemon is currently a validation and record-keeping process, not an agent.

**Desired state.** The daemon can execute a full coding task end-to-end: plan → LLM-generated tool calls → MCP tool execution → patch application → diff validation → accuracy suite → persist. The daemon owns `MCPServerManager`, `ToolRegistry`, and the LLM provider as singletons, just as the foreground client does today.

---

### I-5 — Shared SQLite connection across threads

**Problem.** `TaskStateStore` opens a single `sqlite3.Connection` without `check_same_thread=False` (initially); the daemon's `ThreadingMixIn` IPC server runs each request on a separate thread. A `check_same_thread=False` band-aid was added, but concurrent reads/writes from multiple handler threads against one unserialized connection can still hit `database is locked`. The engine's worker threads (added in Phase B) make this worse.

**Desired state.** SQLite access is serialized with a `threading.Lock` around the shared connection, or connections are opened per operation. `stop()` closes the store connection cleanly on the daemon thread. No `database is locked` under concurrent IPC handler + worker load.

---

### I-6 — Watcher and scheduler are disconnected

**Problem.** `McPeanutDaemon.start()` spins up `FileWatcher` and `TaskScheduler`, but:

- The watcher's `_on_file_changed` callback routes to `_validate_pending_tasks` — vague, with no mapping from a changed file to the tasks whose patches touch that file.
- The scheduler runs `_validate_pending_tasks` on an interval, but "pending" is not clearly tied to task results, disturbance findings, or re-validation of completed work.

**Desired state.** A file change in a watched workspace looks up tasks whose patches touch that file, enqueues a re-validation job for each, and logs a `file_changed` event to JSONL. The scheduler periodically sweeps `FAILED`/`IN_PROGRESS` tasks older than a threshold, re-runs `validate_task`, and records `InvestigationFinding` records for mismatches and regressions. Every finding surfaces to JSONL plus optional Ntfy alert.

---

### I-7 — Config loaded once at import time

**Problem.** `DaemonConfig()` and `LoggingConfig()` read `mcpeanut.yaml` at module import. A running daemon never picks up config changes without a restart. There is no reload mechanism.

**Desired state.** `DaemonConfig.reload()` re-reads `mcpeanut.yaml` and updates `watch_paths`, `poll_interval`, `validation_interval`, and `ntfy_topic` at runtime. A `daemon reload` IPC command (or SIGHUP on POSIX) triggers it. Optionally, a watcher on `mcpeanut.yaml`'s mtime triggers reload automatically.

---

## Remediation plan (six phases)

### Phase A — Unify coding/validate into a single IPC route

**Objective:** Eliminate the forked runtime. One implementation of task execution and validation, shared by IPC and direct CLI entry points.

**Steps:**

1. **`mcpeanut/coding/service.py`** — New module exposing `execute_task(prompt, workspace, state_store, version_store, engine)` that:
   - calls `engine.start_task(prompt, workspace)`
   - calls `engine.run(task_id)`
   - returns the final `TaskState`
   Both `run_coding_command` and the daemon's `_handle_run_task` call this function.

2. **`cli/cli.py`** — Change the `coding` and `validate` dispatch:
   - If the daemon is running → parse args, build a `DaemonRequest`, send via IPC, print the response, return the daemon's exit code.
   - If the daemon is stopped → `output.error("Daemon is not running. Start it with: mcpeanut daemon start")`, return `2`.
   - Remove the inline `run_coding_command` / `run_validate_command` fallback bodies (keep the modules as thin wrappers that call `service.execute_task` for users without a daemon).

3. **`daemon/daemon.py` `_handle_run_task`** — Replace inline `TaskState` construction with `service.execute_task(args["prompt"], workspace)`. Use `TaskStatus.PENDING` (matching `start_task`).

**Exit criteria (M1):**
- `mcpeanut coding` / `mcpeanut validate` behave identically whether invoked through the daemon or directly.
- No behavioral divergence between IPC and direct paths.

---

### Phase B — Async task lifecycle (`--nowait` / `--wait`)

**Objective:** Task submission never blocks the client or an IPC handler thread indefinitely.

**Steps:**

1. **Daemon worker pool** — `McPeanutDaemon` owns a bounded `ThreadPoolExecutor` (default 2 workers) created in `_open_services()` and shut down in `stop()`.

2. **Non-blocking submission** — `_handle_run_task` validates input, persists the task as `CREATED`, submits `engine.run(task_id)` to the worker pool, and returns immediately with `task_id` and status `CREATED`.

3. **Client flags** — Add `--nowait` (return task-id immediately, default when daemon is running) and `--wait` (block, polling `task_status` over IPC until terminal state) to `mcpeanut coding`.

4. **`mcpeanut task <id> --wait`** — Poll `task_status` until `COMPLETED`/`FAILED`, then print the full task detail.

**Exit criteria (M2):**
- `--nowait` returns a `task_id` immediately without waiting for execution.
- `--wait` blocks until the task reaches `COMPLETED` or `FAILED`.
- Worker pool bounds concurrent task execution; no unbounded thread growth.

---

### Phase C — Real agent execution inside the daemon

**Objective:** The daemon becomes a genuine background agent, not just a validation/record-keeping process.

**Steps:**

1. **`McPeanutPatchHandler`** — New patch handler that accepts a `ToolExecutor` and an LLM provider. For each plan step:
   - runs the planner/tool-matcher/executor loop to generate tool calls
   - executes tool calls through MCP
   - assembles the resulting file changes into a real `PatchRecord`
   - returns the `PatchRecord` to `CodingEngine` for validation

2. **`_open_services()` expansion** — The daemon initializes:
   - `MCPServerManager` + `ToolRegistry` (from configured MCP servers)
   - LLM provider (default from `mcpeanut.yaml` `llm.default`)
   - `CodingEngine` wired with `McPeanutPatchHandler` + `ToolExecutor` + `VersionStore` + `AccuracySuite`

3. **`stop()` cleanup** — Shut down MCP servers, the worker pool, watcher, scheduler, and close the task store.

4. **Interactive shell stays additive** — The foreground interactive shell remains a client option; it and the daemon share `CodingEngine`/`TaskStateStore` logic but run in separate processes.

**Exit criteria (M3):**
- Daemon applies a real LLM-produced patch to a file through the MCP tool executor end-to-end.
- `NullPatchHandler` is no longer the daemon's only patch path.

---

### Phase D — Thread-safe task store

**Objective:** Safe concurrent access to SQLite from IPC handlers and background workers.

**Steps:**

1. Serialize all `TaskStateStore` connection access behind a `threading.Lock` (one lock per store instance).
2. Ensure `stop()` closes the store connection on the daemon's own thread.
3. Keep `check_same_thread=False` removed or kept only as a safety net behind the lock.

**Exit criteria (M4):**
- No `database is locked` under concurrent IPC handler + worker load.
- Repeated `run_task` + `task_status` interleaving succeeds reliably.

---

### Phase E — Wire watcher + scheduler to disturbance findings

**Objective:** File changes and periodic sweeps produce actionable disturbance findings.

**Steps:**

1. **File watcher → affected tasks** — `FileWatcher._on_file_changed(path)` queries `TaskStateStore` for tasks whose patch records touch `path`, enqueues a re-validation job for each, and logs a `file_changed` JSONL event.

2. **Scheduler → periodic sweep** — `TaskScheduler` interval callback:
   - sweeps `FAILED`/`IN_PROGRESS` tasks older than a threshold
   - re-runs `validate_task` on eligible tasks
   - records `InvestigationFinding` records for mismatches and regressions

3. **Disturbance surfacing** — Every finding from watcher or scheduler is written to JSONL and, when `ntfy_topic` is set, sent via `DisturbanceAlerter`.

**Exit criteria (M5):**
- A file modification in a watched workspace triggers a re-validation finding in JSONL within the poll interval.

---

### Phase F — Config reload at runtime

**Objective:** A running daemon picks up `mcpeanut.yaml` changes without restart.

**Steps:**

1. **`DaemonConfig.reload()`** — Re-reads `mcpeanut.yaml` and updates `watch_paths`, `poll_interval`, `validation_interval`, `ntfy_topic` in place.

2. **`daemon reload` IPC command** — New `reload` handler calls `config.reload()` and reconfigures the watcher (new paths, new poll interval) and scheduler (new interval) without stopping the daemon.

3. **SIGHUP (POSIX)** — Optional: `SIGHUP` triggers the same reload path.

4. **Config mtime watcher (optional)** — Watch `mcpeanut.yaml`'s modification time; trigger `reload()` when it changes.

**Exit criteria (M6):**
- `daemon reload` (or SIGHUP) picks up changed `mcpeanut.yaml` without restarting the daemon.

---

## Milestones & exit criteria

| Milestone | Phase | Exit criteria |
|-----------|-------|---------------|
| M1 Unified route | A | `coding`/`validate` always IPC-routed when daemon up; no behavioral divergence |
| M2 Async lifecycle | B | `--nowait` returns `task_id` immediately; `--wait` blocks to terminal state |
| M3 Agent daemon | C | Daemon applies a real LLM-produced patch via MCP tool executor end-to-end |
| M4 Thread safety | D | No `database is locked` under concurrent IPC + worker load |
| M5 Disturbance loop | E | File change in watched workspace → re-validation finding in JSONL |
| M6 Config reload | F | `daemon reload` / SIGHUP picks up config changes without restart |

---

## Non-goals (deferred)

- **HTTP/WebSocket API** (original plan 4.2) — socket IPC is sufficient; revisit after M1–M6.
- **Systemd / launchd / Windows service unit files** (original plan 4.3) — stubs exist in `deploy/`; finalize after the agent daemon works.
- **Multi-tenancy / multiple daemons** — single daemon per workspace cluster per the original design.

---

## Implementation order

1. Phase A — unify the route (prerequisite for everything else)
2. Phase B — async lifecycle (unblocks responsive clients)
3. Phase D — thread safety (required before adding workers)
4. Phase C — real agent execution (the core value)
5. Phase E — watcher/scheduler disturbance loop
6. Phase F — config reload (polish)

Each phase is independently testable. Do not start Phase C until Phase D's locking is in place; do not start Phase E until Phase A's single source of truth for task state exists.
