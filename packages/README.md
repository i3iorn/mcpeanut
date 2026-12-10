# packages/ — extracted libraries (uv workspace monorepo)

Each directory is an independently installable distribution with its
own `pyproject.toml`. `mcpeanut` (repo root) is the application that
composes them. Any package can be split into its own repo later —
dependencies only point downward in this DAG:

```
peanut-core          messages, stop, runtime_context, ToolCall/ToolDefinition
  ^                  (no dependencies)
peanut-logging       TRACE level, JSONL logging, LoggingConfig
  ^                  (no dependencies)
peanut-presentation  terminal widgets/formatters (Pygments, wcwidth)
peanut-repository    SQLite FTS5 code indexer (no dependencies)
peanut-hooks         hook/listener engine          -> peanut-logging
peanut-mcp           MCP client stdio/tcp/http       -> peanut-logging
peanut-runtime       async inference scheduler/lock  (no dependencies)
peanut-pipeline      agent pipeline scaffold         (PyYAML)
peanut-tools         ToolRegistry/ToolExecutor       -> core, logging, mcp
peanut-providers     Ollama / llama.cpp adapters     -> core, logging
mcpeanut (app)       cli, daemon, coding, orchestration, agent, config
```

## Rules

- Libraries never import `mcpeanut.*` or print through its Output
  singleton; configuration that used to come from `mcpeanut.yaml`
  became constructor parameters with library defaults matching the
  shipped YAML values. The app's `mcpeanut.config` layer passes its
  YAML policy explicitly (e.g. `load_logging_config()`).
- Application defaults that must track `mcpeanut.yaml` are passed by
  the composition root (`cli.py`, `daemon.py`); library defaults exist
  for standalone use.

## Develop

```powershell
uv sync                      # recommended: workspace-aware
```

Plain pip cannot resolve the unpublished `peanut-*` names from
PyPI, so `pip install -e .` alone fails by design. Install the
whole workspace in one command instead (pip resolves the local
directories against each other):

```bash
pip install -e packages/peanut-core -e packages/peanut-logging -e packages/peanut-presentation -e packages/peanut-repository -e packages/peanut-hooks -e packages/peanut-mcp -e packages/peanut-runtime -e packages/peanut-pipeline -e packages/peanut-tools -e packages/peanut-providers -e .
python -m pytest -q          # works via pythonpath in pyproject.toml
```

Tests stay in the repo-root `tests/` for now and import the libraries
by their `peanut_*` names.
