# AGENTS.md

## Vision: mcpeanut as a background agent (Jarvis-style)

mcpeanut is evolving from a reactive CLI tool into a persistent background agent — think Jarvis in Iron Man, not RoboCop or Terminator:

- **Runs in the background**, not as a one-shot command. It watches workspaces, catches disturbances (file drift, test regressions, lint failures), and improves processes continuously.
- **Proactive validation**: every LLM/code suggestion is validated against its claimed diff (diff match + round-trip + accuracy suite) before it lands.
- **Issue detection first**: findings and failures are recorded persistently and surfaced via structured logs, not just terminal output.
- **Resumable and interrupt-safe**: work is stored in SQLite (task state, version snapshots) so it survives restarts, model failures, or being preempted.
- **No interactive-user assumptions**: avoid blocking stdin, long synchronous holds without progress, or prompts that require a human at the terminal.

## Commands
- Dev install: `pip install -e ".[dev]"` (src-layout, Python 3.10+; `mcpeanut = mcpeanut:main` console script).
- Tests: `python -m pytest -q` (config in `pyproject.toml`: `testpaths = ["tests"]`, `pythonpath = ["src", "tests"]`).
- Lint: `ruff check --select F src tests` — CI gates only on pyflakes and there is **no** `[tool.ruff]` config, so pre-existing rules are not clean. Do not run ungated `ruff check .` and treat the result as meaningful.
- Full CI = tests (3.10–3.12) + that lint + an install smoke test: build, `pip install` into a clean venv, then run `mcpeanut --help` from outside the checkout. The test suite alone cannot catch packaging regressions — it runs from the source tree.

## Config system — the biggest gotcha
- `src/mcpeanut/config/mcpeanut.yaml` is the single source of truth for every shipped default, read **at import time**. New defaults go there; never hardcode one in Python (`config/_loader.py:require` deliberately has no fallback value).
- The only override point is the `MCPEANUT_CONFIG_DIR=<dir>` env var. There is deliberately no `--config-dir` flag.
- Keep `[tool.setuptools.package-data]` (`"mcpeanut.config" = ["mcpeanut.yaml"]`) in sync if you move/add package data — a wheel without that entry dies on every import including `--help`.

## Testing quirks
- `tests/conftest.py` sets `MCPEANUT_CONFIG_DIR` to the packaged config and chdirs to a tmp dir; never write tests that depend on the repo cwd.
- The suite is hermetic: `tests/fakes.py` stands in for the ollama SDK, and `test_tcp_transport.py` binds a loopback socket. No running Ollama or network needed — keep it that way.
- `mcpeanut.hooks` package singletons (`HOOKS`/`LISTENERS`/`ENGINE`) are mutable globals; `test_hooks.py` builds fresh `HookEngine(HookRegistry(), ListenerRegistry())` instances instead, so the singletons stay pristine — follow that pattern, don't reach for the globals in tests.

## Architecture notes
- **Provider seam**: `providers/__init__.py` maps a provider name to a zero-arg loader whose SDK import happens *inside* the loader, so `import mcpeanut` never drags in an SDK for an unselected provider. Adding a provider = one `_LOADERS` dict entry + an adapter dir; respect the lazy-import rule.
- README's "How it fits together" map is close but omits `evaluation/`, `feedback/`, `hooks/`, `logging/`. Real layout: `cli/` (+ `interactive_shell/`), `agent/`, `tools/`, `providers/` (+ `ollama/`), `messages.py`, `runtime_context.py`, `orchestration/`, `mcp_client/` (+ `transport/` = stdio/http/tcp), `presentation/`, `output.py`, `spinner.py`, `config/`.
- Cross-package deps go through the top-level module/package names: `mcpeanut.messages`, `mcpeanut.tools`, `mcpeanut.providers`, `mcpeanut.output`, `mcpeanut.runtime_context`. Nothing should import deep into another package (`mcpeanut.agent.tools`, `mcpeanut.presentation.output`, etc.). `tools/__init__` re-exports `serialize_mcp_tool_result` and `logging.configure_app_logging` is reached through a lazy (PEP 562) `__getattr__` re-export specifically to keep the config↔logging import cycle intact.
- `mcpeanut --help` is authoritative for CLI flags (config defaults load at import time, so it's always current).
- Structured JSONL logs always land in `logs/mcpeanut.jsonl` regardless of `-v`/`--silent` (those only affect terminal output). `--log-level TRACE` is a real level above DEBUG.
- `src/mcpeanut/hooks/README.md` is stale: its samples import a nonexistent `hook_engine.api.public`. Ignore it; the real API is `from mcpeanut.hooks import HOOKS, LISTENERS, ENGINE, HOOK, HookRequest, HookSpec, ListenerSpec`.

## Background-agent operational guidelines (new with Jarvis vision)
- **Prefer async / non-blocking**: any I/O that could stall (model calls, subprocess checks, file watches) should be cancellable and report progress so a background loop can interleave work.
- **Persist state before mutating**: snapshot files via `VersionStore` before applying patches; record patches and validation results in `TaskStateStore` so a background worker can resume after a restart.
- **Log everything to JSONL**: background work has no terminal observer. Use `mcpeanut.logging` / `logs/mcpeanut.jsonl` for findings, mismatches, rollbacks, and repairs — not `print`.
- **Fail closed, report open**: when a validation check fails, roll back and mark the task `FAILED` rather than silently proceeding; emit a finding so the disturbance is visible.
- **No stdin/stdout assumptions**: `mcpeanut validate`, `--verify`, and background loops must not require an interactive user; they exit with codes and write reports.