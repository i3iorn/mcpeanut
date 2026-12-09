# mcpeanut — Background-Agent Transition Plan

**Vision:** mcpeanut becomes a persistent background agent (Jarvis-style) that watches workspaces, catches disturbances, validates LLM code suggestions before they land, and surfaces issues proactively — while remaining conveniently interactive through a foreground client that talks to the background daemon.

**Authoritative sources:** this document + `AGENTS.md` (vision + operational guidelines). `AGENTS.md` already contains the "Background-agent operational guidelines"; this plan adds the architecture, phases, milestones, and interaction model.

---

## 1. Target architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   FOREGROUND CLIENT  (mcpeanut)             │
│  mcpeanut <cmd>   mcpeanut validate   mcpeanut daemon ...   │
│  (thin client: IPC request -> daemon response, exit code)   │
└────────────────────┬────────────────────────────────────────┘
                     │ IPC (Unix socket / named pipe / TCP localhost)
┌────────────────────▼────────────────────────────────────────┐
│                 BACKGROUND DAEMON  (mcpeand)                │
│  ┌─────────────┐  ┌─────────────┐  ┌───────────────────┐   │
│  │ Command     │  │ Watcher     │  │ Scheduler         │   │
│  │ router      │  │ (fs watch)  │  │ (periodic checks) │   │
│  └──────┬──────┘  └──────┬──────┘  └─────────┬─────────┘   │
│         │                │                   │              │
│         ▼                ▼                   ▼              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │           Task Orchestrator (CodingEngine)          │   │
│  │  snapshot -> patch -> diff-validate -> accuracy     │   │
│  │  suite (items 1-9) -> persist (TaskStateStore)      │   │
│  └─────────────────────────────────────────────────────┘   │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Persistence: TaskStateStore (SQLite) + VersionStore │   │
│  │ (git snapshots). Resumable across restarts.         │   │
│  └─────────────────────────────────────────────────────┘   │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Observability: JSONL logs + findings + alerts       │   │
│  │ (logs/mcpeanut.jsonl, optional Ntfy/push)           │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Interaction model (the non-negotiable requirement)

Moving to a background daemon must **not** make mcpeanut harder to use. The foreground CLI remains the primary user entry point; it becomes a thin client.

| Interaction | How it works in background mode |
|-------------|---------------------------------|
| Run a coding task | `mcpeanut coding "Fix bug" --workspace ./repo` — client sends to daemon, daemon runs it in background, client polls or blocks for result, prints report, exits with code |
| Validate a task | `mcpeanut validate <task-id>` — client queries daemon state, returns report + exit code |
| Check daemon health | `mcpeanut daemon status` — returns running/stopped, PID, active tasks |
| Start/stop daemon | `mcpeanut daemon start [--workspace X]` / `mcpeanut daemon stop` |
| Get notified of disturbances | Ntfy topic (existing `NtfyIO`) + JSONL logs; client can `--watch` to stream live findings |
| Ad-hoc background checks | `mcpeanut watch ./repo` — asks daemon to start filesystem watching + periodic validation on that path |

**Client design rules:**
- The client never does heavy work; it sends an IPC request and waits (with timeout) for the daemon response.
- All commands must work identically whether invoked once or while the daemon is already running (idempotent).
- Exit codes carry semantics: 0 = success/no disturbance, 1 = mismatch/failure found, 2 = daemon unavailable, 3 = invalid input.
- JSON output flag (`--json`) on every command so scripts can consume results.

---

## 3. Gap analysis (current -> target)

| Area | Current state | Required for Jarvis | File(s) |
|------|---------------|---------------------|---------|
| Execution model | One-shot CLI, blocks on stdin | Persistent daemon + IPC client | `cli/cli.py`, `cli/session.py` |
| Output | Terminal-bound (`Terminal`, spinner, `input()`) | Terminal-optional; JSONL-first; TTY degrades gracefully | `output.py`, `presentation/` |
| Scheduling | None (runs only when invoked) | Watcher + scheduler + periodic checks | New: `daemon/watcher.py`, `daemon/scheduler.py` |
| Persistence | SQLite tasks + git snapshots (good foundation) | Keep; add daemon PID/lock file, IPC socket path | `coding/state.py`, `versioning/store.py` |
| Validation | Runs in-engine per step | Run on-demand + continuously via watcher | `validation/` (done) |
| Feedback | Opt-in interactive `input()` | Keep opt-in; degrade silently in background | `feedback/interactive.py` (mostly OK) |
| Error surfacing | Terminal `output.error()` | JSONL log + optional Ntfy alert | `logging`, `feedback/` |

---

## 4. Phase plan

### Phase 0 — Foundation & hygiene (this week)
- [ ] Lock current validation accuracy suite (items 1–9) so it never crashes a background worker (all exception paths already guarded; add tests for daemon-restart resume).
- [ ] Make `Output` / `Terminal` usage non-fatal when no TTY: add `output.is_tty` guard, skip spinners, fall back to plain stderr/stdout or JSONL-only.
- [ ] Add `GIT_TERMINAL_PROMPT=0` / `--no-prompt` to all git subprocess calls in `VersionStore`.
- [ ] Confirm `AGENTS.md` background guidelines are complete (done in prior edit).

### Phase 1 — Daemon skeleton & IPC (weeks 2–3)
- [ ] New package `mcpeanut/daemon/`: `daemon.py` (process lifecycle, PID file, socket server), `ipc.py` (Unix domain socket on POSIX, named pipe/TCP localhost fallback on Windows), `protocol.py` (request/response message schema: `{cmd, args, task_id, workspace}`).
- [ ] `mcpeanut daemon start|stop|status|restart` CLI commands.
- [ ] Existing `mcpeanut <cmd>` becomes a client: if daemon is running, send IPC; if not, either start an ephemeral daemon or fail fast with exit code 2 and a clear message ("daemon not running: `mcpeanut daemon start`").
- [ ] Daemon hosts `CodingEngine` + `TaskStateStore` + `VersionStore` as singletons; exposes `run_task`, `validate_task`, `task_status` over IPC.

### Phase 2 — Watcher & disturbance detection (weeks 4–5)
- [ ] `daemon/watcher.py`: filesystem watch (polling fallback for platforms without inotify) over configured workspace paths; on file change, enqueue a validation job for affected tasks.
- [ ] `daemon/scheduler.py`: periodic re-validation of pending/failed tasks (e.g., every N minutes), plus nightly full sweep.
- [ ] Disturbance classification: diff mismatch, accuracy-check failure, regression (tests pass before/fail after), lint failure -> `InvestigationFinding` + JSONL log entry + optional Ntfy alert.
- [ ] `mcpeanut watch <path>`: register a path with the daemon watcher.

### Phase 3 — Background interaction & resume (weeks 6–7)
- [ ] Client polling / blocking modes: `mcpeanut coding ... --wait` (block until done) vs `--nowait` (return task-id immediately).
- [ ] `mcpeanut tasks` / `mcpeanut task <id>`: list stored tasks and their status/findings from daemon state.
- [ ] `mcpeanut logs [--follow]`: tail the JSONL log (daemon streams it).
- [ ] Daemon crash recovery: on startup, load incomplete tasks from SQLite, resume or mark as `FAILED` with a finding; never lose a snapshot.

### Phase 4 — Polish & hardening (weeks 8+)
- [ ] HTTP/WebSocket API option (alternative to socket IPC) for remote clients.
- [ ] Systemd / launchd / Windows service unit files for auto-start.
- [ ] Config flags in `mcpeanut.yaml`: `daemon.enabled`, `daemon.socket_path`, `daemon.watch_paths`, `daemon.poll_interval`, `daemon.alert_channel`.
- [ ] End-to-end tests: start daemon, modify a file, confirm a disturbance finding appears in JSONL; restart daemon, confirm task state survives.

---

## 5. Key design decisions

1. **One daemon per machine (or per workspace cluster).** Single IPC socket avoids port conflicts; multi-tenancy is via `task_id` namespacing, not multiple daemons.
2. **SQLite is the system of record.** Task state, patches, validation results, and findings live there; the daemon reloads them on start. Git snapshots (`VersionStore`) provide originals for diffing.
3. **IPC is request/response, not pub/sub.** Simpler to implement and test; client blocks for the answer. Ntfy/JSONL handle the async "disturbance detected" channel.
4. **No stdin in daemon.** All user input arrives via IPC client or Ntfy; `input()` is removed from daemon code paths entirely (kept only in the interactive shell client, which is optional).
5. **Graceful TTY degradation.** If `mcpeanut` is invoked with no daemon and no TTY, it prints a JSON error and exits 2 rather than hanging on `input()`.

---

## 6. Milestones & exit criteria

| Milestone | Exit criteria |
|-----------|---------------|
| M1 Foundation | `ruff check --select F` clean; full test suite passes (only pre-existing failures); no TTY crash in `output.py` |
| M2 Daemon + IPC | `mcpeanut daemon start/stop/status` work; `mcpeanut coding` and `mcpeanut validate` route through IPC; exit codes correct |
| M3 Watcher | File modification in a watched workspace triggers a validation finding in JSONL within the poll interval |
| M4 Resume | Daemon restart recovers in-flight tasks from SQLite; no data loss |
| M5 Ship | Systemd/launchd unit; `AGENTS.md` documents daemon commands; end-to-end disturbance->finding->alert flow demonstrated |

---

## 7. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| Daemon holds a file lock on Windows | Use short-lived socket connections; release handles promptly; PID file + stale-lock detection on start |
| IPC message schema drift between client and daemon | Version the protocol (`protocol_version` field); client refuses to talk to mismatched daemon |
| Watcher CPU burn on large repos | Polling with debounce + ignore `.git`, `node_modules`, `__pycache__`; configurable `watch_paths` |
| Background failure goes unnoticed | Every finding writes to JSONL; optional Ntfy alert; `--watch` client streams live |
| Existing interactive shell breaks | Keep `TerminalPromptSource` and `InteractiveSession` intact as a client-mode option; daemon is additive, not replacement |

---

## 8. Immediate next step

Run the existing suite one more time to confirm baseline (done: 410 passed, 5 pre-existing unrelated failures, lint clean), then begin Phase 0: make `output.py`/terminal usage non-fatal without a TTY and add `GIT_TERMINAL_PROMPT=0` to git subprocesses.

Would you like me to start Phase 0 by implementing the no-TTY output fallback and the daemon package skeleton?
