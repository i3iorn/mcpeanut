# AGENTS.md

## Vision: mcpeanut as a background agent (Jarvis-style)

mcpeanut is evolving from a reactive CLI tool into a persistent background agent — think Jarvis in Iron Man, not RoboCop or Terminator:

- **Runs in the background**, not as a one-shot command. It watches workspaces, catches disturbances (file drift, test regressions, lint failures), and improves processes continuously.
- **Proactive validation**: every LLM/code suggestion is validated against its claimed diff (diff match + round-trip + accuracy suite) before it lands.
- **Issue detection first**: findings and failures are recorded persistently and surfaced via structured logs, not just terminal output.
- **Resumable and interrupt-safe**: work is stored in SQLite (task state, version snapshots) so it survives restarts, model failures, or being preempted.
- **No interactive-user assumptions**: avoid blocking stdin, long synchronous holds without progress, or prompts that require a human at the terminal.

## Commands
- Dev install: `uv sync` (recommended; workspace-aware). Plain pip cannot resolve the unpublished `peanut-*` packages from PyPI — use `pip install -e packages/peanut-core -e packages/peanut-logging -e packages/peanut-presentation -e packages/peanut-repository -e packages/peanut-hooks -e packages/peanut-mcp -e packages/peanut-runtime -e packages/peanut-pipeline -e packages/peanut-tools -e packages/peanut-providers -e ".[dev]"` if you must use pip. (src-layout, Python 3.10+; `mcpeanut = mcpeanut:main` console script).
- Tests: `python -m pytest -q` (config in `pyproject.toml`: `testpaths = ["tests"]`, `pythonpath = ["src", "tests", "packages/*/src"]`).
- Lint: `ruff check --select F src tests` — CI gates only on pyflakes and there is **no** `[tool.ruff]` config, so pre-existing rules are not clean. Do not run ungated `ruff check .` and treat the result as meaningful.
- Full CI = tests (3.10–3.12) + that lint + an install smoke test: build, `pip install` into a clean venv, then run `mcpeanut --help` from outside the checkout. The test suite alone cannot catch packaging regressions — it runs from the source tree.

## Config system — the biggest gotcha
- `src/mcpeanut/config/mcpeanut.yaml` is the single source of truth for every shipped default, read **at import time**. New defaults go there; never hardcode one in Python (`config/_loader.py:require` deliberately has no fallback value).
- The only override point is the `MCPEANUT_CONFIG_DIR=<dir>` env var. There is deliberately no `--config-dir` flag.
- Keep `[tool.setuptools.package-data]` (`"mcpeanut.config" = ["mcpeanut.yaml"]`) in sync if you move/add package data — a wheel without that entry dies on every import including `--help`.
- User settings can be persisted via `mcpeanut config set/get/unset/list` (stored at `user_settings_path()`); only predefined keys in `USER_OPTIONS` are allowed.

## Testing quirks
- `tests/conftest.py` sets `MCPEANUT_CONFIG_DIR` to the packaged config and chdirs to a tmp dir; never write tests that depend on the repo cwd.
- The suite is hermetic: `tests/fakes.py` stands in for the ollama SDK, and `test_tcp_transport.py` binds a loopback socket. No running Ollama or network needed — keep it that way.
- `peanut_hooks` package singletons (`HOOKS`/`LISTENERS`/`ENGINE`) are mutable globals; `test_hooks.py` builds fresh `HookEngine(HookRegistry(), ListenerRegistry())` instances instead, so the singletons stay pristine — follow that pattern, don't reach for the globals in tests.

## Architecture notes
- **Monorepo layout**: `packages/peanut-*` are independently installable libraries (uv workspace). `mcpeanut` (repo root, `src/mcpeanut/`) is the application composing them: `cli/` (+ `interactive_shell/`), `agent/`, `coding/`, `daemon/`, `orchestration/`, `config/`, `evaluation/`, `feedback/`, `validation/`, `verification/`, `versioning/`, `console/`. Libraries: `peanut-core` (messages, runtime_context, ToolCall), `peanut-logging` (TRACE, JSONL), `peanut-presentation` (widgets), `peanut-repository` (SQLite FTS5 indexer), `peanut-hooks`, `peanut-mcp` (stdio/tcp/http transports), `peanut-runtime`, `peanut-pipeline`, `peanut-tools` (ToolRegistry/Executor), `peanut-providers` (Ollama/llama.cpp adapters).
- **Provider seam**: `peanut_providers` maps a provider name to a zero-arg loader whose SDK import happens *inside* the loader, so `import mcpeanut` never drags in an SDK for an unselected provider. Adding a provider = one `_LOADERS` dict entry + an adapter; respect the lazy-import rule.
- Cross-package deps go through the library top-level names: `peanut_core`, `peanut_tools`, `peanut_providers`, `peanut_logging`, `peanut_mcp`. Nothing in `packages/` may import `mcpeanut.*` or print through its Output singleton; configuration from `mcpeanut.yaml` became constructor parameters with library defaults matching shipped YAML values. The app's `mcpeanut.config` layer passes its YAML policy explicitly (e.g. `load_logging_config()`). Dependency DAG: core/logging/presentation/repository/runtime (no deps) → hooks/mcp (→logging) → tools (→core,logging,mcp), providers (→core,logging) → mcpeanut app.
- `mcpeanut --help` is authoritative for CLI flags (config defaults load at import time, so it's always current).
- Structured JSONL logs always land in `logs/mcpeanut.jsonl` regardless of `-v`/`--silent` (those only affect terminal output). `--log-level TRACE` is a real level above DEBUG.
- `src/mcpeanut/hooks/README.md` (if present) is stale: its samples import a nonexistent `hook_engine.api.public`. Ignore it; the real API is `from peanut_hooks import HOOKS, LISTENERS, ENGINE, HOOK, HookRequest, HookSpec, ListenerSpec`.

## Background-agent operational guidelines (new with Jarvis vision)
- **Prefer async / non-blocking**: any I/O that could stall (model calls, subprocess checks, file watches) should be cancellable and report progress so a background loop can interleave work.
- **Persist state before mutating**: snapshot files via `VersionStore` before applying patches; record patches and validation results in `TaskStateStore` so a background worker can resume after a restart.
- **Log everything to JSONL**: background work has no terminal observer. Use `peanut_logging` / `logs/mcpeanut.jsonl` for findings, mismatches, rollbacks, and repairs — not `print`.
- **Fail closed, report open**: when a validation check fails, roll back and mark the task `FAILED` rather than silently proceeding; emit a finding so the disturbance is visible.
- **No stdin/stdout assumptions**: `mcpeanut validate`, `--verify`, and background loops must not require an interactive user; they exit with codes and write reports.