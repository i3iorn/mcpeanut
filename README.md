# mcpeanut

A small command-line agent that connects a local or remote language model to
[MCP](https://modelcontextprotocol.io) tool servers, and lets it use them to answer you.

It runs in two modes: a plain agent loop (model calls tools until it has an answer), and
an `--orchestrate` pipeline that plans a request into steps, matches each step to a tool,
executes independent steps in parallel, and synthesizes a final answer — retrying and
replanning when a step fails.

## Install

```bash
pip install .
```

That gives you the `mcpeanut` console script. For development, install with the test
extras and run from a checkout:

```bash
pip install -e ".[dev]"
python -m pytest -q
```

Requires Python 3.10+. The default provider is [Ollama](https://ollama.com), so you'll
need it running locally with the model named in the config pulled (`ollama pull ...`).

## Quick start

mcpeanut has no built-in tool server — you always point it at at least one. The fastest
way is a local server launched as a subprocess:

```bash
# One-shot: ask a question and exit
mcpeanut --server python --server-arg my_mcp_server.py "what files are in this directory?"

# Interactive shell
mcpeanut --server python --server-arg my_mcp_server.py

# See what tools were discovered, then exit
mcpeanut --server python --server-arg my_mcp_server.py --tools
```

A remote server over HTTP:

```bash
mcpeanut --remote search=https://example.com/mcp "look up the release notes"
```

Several servers at once, from a JSON file:

```json
{
  "servers": [
    {"name": "files", "command": "python", "args": ["server.py"]},
    {"type": "remote", "name": "search", "url": "https://example.com/mcp",
     "headers": {"Authorization": "Bearer ..."}},
    {"type": "tcp", "name": "internal", "host": "localhost", "port": 9000}
  ]
}
```

```bash
mcpeanut --servers-file servers.json "cross-reference the local notes with search"
```

Tired of passing that flag? Persist it:

```bash
mcpeanut config set servers-file /path/to/servers.json
mcpeanut "now this just works"
```

If two servers publish a tool with the same name, the first one registered keeps the bare
name and later ones are exposed as `<server>.<tool>`.

## Interactive shell

Running with no prompt starts a shell. Slash commands:

| Command | Does |
| --- | --- |
| `/help` | List commands |
| `/tools` | List discovered MCP tools |
| `/model [name]` | Show the current model, or switch to another |
| `/feedback [rating] [note]` | Record a rating for the last answer |
| `/clear` | Clear the screen |
| `/quit` | Exit (aliases: `exit`, `q`) |

Anything that isn't a slash command goes to the agent.

### Driving the shell from your phone

`--ntfy-topic` swaps stdin for an [ntfy.sh](https://ntfy.sh) topic: prompts arrive from the
topic and answers are published back to it, so a session can be driven from anywhere ntfy
is subscribed.

```bash
mcpeanut --servers-file servers.json --ntfy-topic my-unguessable-topic-name
```

The topic name is the only thing protecting the conversation on the public ntfy.sh server,
so use something nobody will guess.

## Orchestration mode

```bash
mcpeanut --orchestrate --servers-file servers.json "summarize every config file and flag the odd one out"
```

Three roles are involved, each of which can use a different model (see `llm.planner`,
`llm.tool_matcher` and `llm.synthesizer` in the config):

1. **Planner** — turns the request into an ordered plan of steps with dependencies.
2. **Tool matcher** — turns one step into a concrete tool call, retrying against validation
   errors and the tool's schema.
3. **Synthesizer** — writes the final answer from the completed step results.

When a step exhausts its retries, the harness escalates back to the planner with the
failure and what already succeeded, and tries a revised plan.

## Coding tasks (MC-004 / MC-005 / MC-006)

`mcpeanut coding` runs a dedicated coding workflow that extracts requirements, investigates
the repository, builds a plan, executes patches, verifies output, and reports findings.

```bash
# Run a coding task with repository investigation (MC-003)
mcpeanut coding "Fix the parsing bug in src/utils.py"

# Run against another workspace / reuse a repository index (MC-003)
mcpeanut coding "Refactor the auth module" --workspace /path/to/repo --indexer-db repo-index.db

# Enable verification checks (MC-005)
mcpeanut coding "Implement a quicksort function" --verify

# Run Python syntax checks on patched files (MC-006; enabled by default)
mcpeanut coding "Fix the parsing bug" --check-syntax

# Limit plan steps and findings
mcpeanut coding "Rewrite the config parser" --max-steps 5 --max-findings 10
```

The coding engine uses:

- **Requirements extraction** — turns a plain-language request into a structured
  `TaskRequirements` object.
- **Repository indexer (MC-003)** — a SQLite FTS5 index for fast keyword search across source
  files, used to gather findings before planning.
- **Plan builder** — builds deterministic plan steps from requirements.
- **Patch handler protocol** — swappable per-step execution (null, model-driven, tool-driven).
- **Error guards (MC-006)** — `SyntaxErrorGuard`, `IndentationErrorGuard`, `ImportErrorGuard`,
  `NameErrorGuard`, `TypeErrorGuard`, `LinkerErrorGuard`, produced by `check_python_syntax()`
  and by parsing compiler output via `parse_output()` / `guard_from_exception()`.
- **Verification engine (MC-005)** — runs checks with bounded retries and exponential
  backoff (`RepairPolicy`), producing a `VerificationReport`.

All task state is persisted in a SQLite database via `TaskStateStore`, so a run can be
inspected afterwards.

## Training and evaluating a tool-matching model

The orchestration pipeline uses a separate model for each role, so the
tool-matcher is a narrow, self-contained task you can specialise a small model
for. Two flags close that loop.

**Capture** — every tool-matcher turn that proposed a call is appended as one
JSONL row (the step, the tools that were available, the prompt, and the call
the model chose):

```bash
mcpeanut --orchestrate --training-examples data/matcher.jsonl "..."
```

**Score** — the same file is directly usable as an eval set, no conversion:
the recorded call is the expected answer.

```bash
mcpeanut eval data/matcher.jsonl                      # the configured matcher model
mcpeanut eval data/matcher.jsonl --model my-finetune  # something you trained
mcpeanut eval data/matcher.jsonl --json               # for diffing two runs in CI
```

Two accuracies are reported, because they fail for different reasons: **tool
accuracy** (did it reach for the right tool) and **exact match** (right tool
*and* identical arguments). A model that picks the right tool but fumbles the
arguments is a different — usually easier — problem than one reaching for the
wrong tool entirely.

Curate before you trust it: delete or correct the rows where the matcher was
wrong, and what remains is a frozen regression set. Point
`llm.tool_matcher.model` at a fine-tune and re-run to compare.

## Configuration

Every shipped default lives in `src/mcpeanut/config/mcpeanut.yaml` — model names, context
windows, token limits, timeouts, retry budgets, display width, and logging. It's commented
throughout and is the authoritative reference.

To use your own copy without editing the installed one, point `MCPEANUT_CONFIG_DIR` at a
directory containing a `mcpeanut.yaml` of the same shape:

```bash
MCPEANUT_CONFIG_DIR=~/.config/mcpeanut mcpeanut "..."
```

CLI flags override the config per run. `mcpeanut --help` lists them all.

### Output and logging

- `-v`, `-vv`, `-vvv` progressively show more of what's happening (milestones, per-tool-call
  detail, raw model output). `--silent` suppresses everything but the final answer.
- Structured JSONL logs are written to `logs/mcpeanut.jsonl` regardless of terminal
  verbosity, with secrets redacted. `--log-level DEBUG` captures every JSON-RPC exchange.
  `--log-level TRACE` goes one level further, for the handful of genuinely high-frequency
  spots (e.g. every line read from an MCP server's stdout) that DEBUG deliberately omits —
  use it only when you need that much detail, since it can be noisy on a busy run.

## How it fits together

```
cli/          argument parsing, config assembly, entry point
  interactive_shell/   the REPL, slash commands, ntfy input
agent/        the plain agent loop and conversation state
coding/       coding engine: requirements, plan, patch handling, error guards
verification/ verification engine: checks, repair loop, task review
repository/   repository indexer: SQLite FTS5 source-code search
pipeline/     pipeline stages and agent orchestration
tools/        provider-neutral tool call/definition/executor
providers/    the provider seam — pick a backend with --provider
messages.py   provider-neutral message model and roles
runtime_context.py  injected context rendered into prompts
orchestration/  planner, tool matcher, validation, parallel steps, synthesis
mcp_client/   MCP JSON-RPC client and its stdio / HTTP / TCP transports
presentation/ terminal rendering widgets
output.py     the shared terminal Output singleton
spinner.py    progress spinner
config/       mcpeanut.yaml loading, server configs, persisted user settings
hooks/        event hook engine for extensible lifecycle listeners
evaluation/   tool-matcher evaluation harness
```

The provider seam is the extension point worth knowing about: `providers/__init__.py`
maps a name to a loader, and the SDK import happens inside that loader, so adding a backend
is one dict entry plus one adapter directory — and `import mcpeanut` never pulls in an SDK
you aren't using.

## Natural language routing

The interactive shell routes natural language requests to the orchestration pipeline by
default — no slash command is needed. Every prompt is passed through the planner, tool
matcher, and synthesizer stages, so requests like “fix the parsing bug in src/utils.py” or
“add unit tests for the config loader” are planned and executed automatically.

Additionally, a lightweight intent router detects certain keywords and routes the prompt
directly to the corresponding CLI subcommand. Currently supported intents:

* **coding** – prompts containing words like “fix”, “implement”, “refactor”, “debug”,
  etc. are sent to `mcpeanut coding` with the prompt as the request.
* **eval** – detected but not yet supported via natural language.
* **config** – detected but not yet supported via natural language.

Slash commands (`/help`, `/tools`, `/model`, `/reload`, `/feedback`, `/history`, `/clear`,
`/quit`) are still available for session control.

## Entry points

| Command | Does |
| --- | --- |
| `mcpeanut "<prompt>"` | Plain agent loop (one-shot or interactive) |
| `mcpeanut --orchestrate "<prompt>"` | Multi-role planning pipeline |
| `mcpeanut` (interactive shell) | Natural language chat — **defaults to orchestration mode** and routes prompts to the planner/tool-matcher/synthesizer pipeline. Supports slash commands and ntfy topics. |
| `mcpeanut config ...` | Manage persisted config (servers-file, model, etc.) |
| `mcpeanut eval <dataset.jsonl>` | Score a model on tool-matching |
| `mcpeanut coding "<request>"` | Coding engine: requirements → plan → patch → verify |
| `mcpeanut --tools` | List discovered MCP tools and exit |

## Roadmap status (MC-001 through MC-006)

| Ticket | Area | Implemented |
| --- | --- | --- |
| MC-001 | Llama.cpp provider | `src/mcpeanut/providers/llama_cpp/` — provider seam entry |
| MC-002 | Runtime: scheduler + lock | `src/mcpeanut/runtime/` — inference scheduler, lock, model profiles |
| MC-003 | Repository indexer | `src/mcpeanut/repository/` — SQLite FTS5 source search |
| MC-004 | Coding engine | `src/mcpeanut/coding/engine.py` — requirements → plan → patch |
| MC-005 | Verification engine | `src/mcpeanut/verification/` — checks, repair loop, task review |
| MC-006 | Error guards | `src/mcpeanut/coding/error_guards.py` — guard catalog, parse_output, check_python_syntax |

All six tickets are implemented and wired together through `mcpeanut coding` and the
orchestration pipeline. See `PLAN.md` for the detailed ticket table.

## Contributing

```bash
pip install -e ".[dev]"
python -m pytest -q          # the suite must be green
ruff check --select F src tests
```

CI runs the tests on Python 3.10–3.12, lints, and installs the package into a clean
environment to confirm the console script still works.
