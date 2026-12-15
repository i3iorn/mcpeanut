from __future__ import annotations

import argparse

from .interactive_shell.ntfy import DEFAULT_NTFY_SERVER
from ..config import DEFAULT_MODEL, DEFAULT_MAX_ITERATIONS, \
    CLI_COLUMNS, DEFAULT_PROVIDER, DEFAULT_CONTEXT_LENGTH, \
    DEFAULT_MAX_OUTPUT_TOKENS, OrchestrationConfig, STOP_KEY, load_logging_config

_DEFAULT_ORCHESTRATION = OrchestrationConfig()
_DEFAULT_LOGGING = load_logging_config()


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="mcpeanut",
        description=(
            "Tiny MCP runner with a pluggable model provider. "
            "Run `mcpeanut config --help` to manage persistent "
            "user settings (e.g. a default --servers-file)."
        ),
    )

    _add_model_arguments(parser)
    _add_server_arguments(parser)
    _add_introspection_arguments(parser)
    _add_output_arguments(parser)
    _add_budget_arguments(parser)

    _add_logging_arguments(parser)
    _add_orchestration_arguments(parser)

    return parser


def _add_logging_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """
    Flags for app-wide structured file logging — every component
    (CLI, simple runner loop, orchestrator, MCP client) logs
    through this, for after-the-fact investigation of failures.
    This is separate from -v/-vv/-vvv, which is real-time
    terminal output and never written to a file.
    """

    group = parser.add_argument_group(
        "logging",
        "App-wide structured file logging (for diagnosing failures "
        "after the fact — see -v/-vv/-vvv for real-time output).",
    )

    group.add_argument(
        "--log-file",
        default=_DEFAULT_LOGGING.log_file,
        help=(
            "Path to the structured log file. Pass an empty "
            "string to disable file logging "
            f"(default: {_DEFAULT_LOGGING.log_file})."
        ),
    )

    group.add_argument(
        "--log-format",
        choices=["json", "text"],
        default=_DEFAULT_LOGGING.log_format,
        help=(
            "Log file format "
            f"(default: {_DEFAULT_LOGGING.log_format})."
        ),
    )

    group.add_argument(
        "--log-level",
        choices=["TRACE", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=_DEFAULT_LOGGING.log_level,
        help=(
            "Minimum level written to the log file. Use DEBUG to "
            "capture full tracebacks for every handled exception; "
            "TRACE additionally captures a handful of very "
            "high-frequency spots (e.g. every line read from an "
            "MCP server's stdout) that DEBUG deliberately omits "
            f"(default: {_DEFAULT_LOGGING.log_level})."
        ),
    )


def _add_orchestration_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """
    Flags for the multi-model orchestration pipeline (planner +
    tool-matcher + harness).

    Disabled by default: the simple single-model runner loop
    remains mcpeanut's default behavior. Pass --orchestrate to
    opt in.
    """

    group = parser.add_argument_group(
        "orchestration",
        "Multi-model plan/match/execute pipeline (opt-in).",
    )

    group.add_argument(
        "--orchestrate", "--orchestration",
        action="store_true",
        help=(
            "Use the multi-model orchestration pipeline (planner "
            "+ tool-matcher + validating harness) instead of the "
            "default single-model runner loop."
        ),
    )

    group.add_argument(
        "--planner-model",
        default=None,
        help=(
            "Ollama model used for planning. Defaults to --model "
            "if not given."
        ),
    )

    group.add_argument(
        "--tool-matcher-model",
        default=None,
        help=(
            "Ollama model used to match a plan step to a tool "
            "call. Defaults to --model if not given."
        ),
    )

    group.add_argument(
        "--synthesizer-model",
        default=None,
        help=(
            "Ollama model used to compose the final answer from "
            "completed step results. Defaults to --model if not "
            "given."
        ),
    )

    group.add_argument(
        "--max-plan-steps",
        type=int,
        default=_DEFAULT_ORCHESTRATION.max_plan_steps,
        help=(
            "Maximum steps the planner may propose "
            f"(default: {_DEFAULT_ORCHESTRATION.max_plan_steps})."
        ),
    )

    group.add_argument(
        "--max-planner-retries",
        type=int,
        default=_DEFAULT_ORCHESTRATION.max_planner_retries,
        help=(
            "Retries allowed when the planner returns an invalid "
            "plan "
            f"(default: {_DEFAULT_ORCHESTRATION.max_planner_retries})."
        ),
    )

    group.add_argument(
        "--max-step-retries",
        type=int,
        default=_DEFAULT_ORCHESTRATION.max_step_retries,
        help=(
            "Retries allowed per step before its circuit breaker "
            "trips "
            f"(default: {_DEFAULT_ORCHESTRATION.max_step_retries})."
        ),
    )

    group.add_argument(
        "--max-replans",
        type=int,
        default=_DEFAULT_ORCHESTRATION.max_replans,
        help=(
            "Times the harness may re-invoke the planner after a "
            "step exhausts its retries "
            f"(default: {_DEFAULT_ORCHESTRATION.max_replans})."
        ),
    )

    group.add_argument(
        "--training-examples",
        metavar="FILE",
        default=None,
        help=(
            "Append one JSONL training example per tool-matcher "
            "turn that proposed a tool call, for later fine-tuning "
            "of a dedicated tool-matching model. Each line records "
            "the step, the tools that were available, the prompt, "
            "and the call the model chose. Requires --orchestrate."
        ),
    )

    group.add_argument(
        "--parallel-workers",
        type=int,
        default=_DEFAULT_ORCHESTRATION.parallel_workers,
        help=(
            "Maximum independent steps matched/executed "
            "concurrently "
            f"(default: {_DEFAULT_ORCHESTRATION.parallel_workers})."
        ),
    )

    group.add_argument(
        "--context-max-chars",
        type=int,
        default=_DEFAULT_ORCHESTRATION.context_max_chars,
        help=(
            "Maximum characters of a prior step's output injected "
            "into a dependent step's prompt "
            f"(default: {_DEFAULT_ORCHESTRATION.context_max_chars})."
        ),
    )

    group.add_argument(
        "--feedback-mode",
        action="store_true",
        help=(
            "Enables feedback mode that requests user feedback "
            "after most operations"
        ),
    )


def _add_model_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """The prompt itself, and which model/provider answers it."""

    parser.add_argument(
        "prompt",
        nargs="?",
        help=(
            "Prompt to execute. If omitted, "
            "an interactive shell is started."
        ),
    )

    parser.add_argument(
        "--provider",
        default=None,
        metavar="NAME",
        help=(
            "Model backend to run every model call through. "
            f"Default: {DEFAULT_PROVIDER}, or an auto-discovered "
            "local provider/model."
        ),
    )

    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name, as the selected --provider spells it "
            f"(default: {DEFAULT_MODEL}, or discovered automatically)."
        ),
    )

    parser.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help=(
            "Endpoint URL for an HTTP provider (Ollama or an "
            "OpenAI-compatible local server), e.g. "
            "http://127.0.0.1:8080. Usually auto-discovered or "
            "configured by the setup wizard."
        ),
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        default=False,
        help="List available models for the selected provider and exit.",
    )


def _add_server_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """Where MCP tools come from: a local subprocess, a
    servers-file, or remote entries. See cli/base.py for how these
    combine and which takes precedence. All server flags are
    optional: built-in workspace/system_info tools are always
    available even without an external MCP server."""

    parser.add_argument(
        "--server",
        default=None,
        help=(
            "Executable of a local MCP server to launch, used "
            "when --servers-file is not given, e.g. --server python. "
            "Requires --server-arg/--cwd for anything beyond a "
            "bare command."
        ),
    )

    parser.add_argument(
        "--server-arg",
        action="append",
        dest="server_args",
        help=(
            "Argument passed to the local MCP server started via "
            "--server. Can be specified multiple times. "
            "Ignored when --servers-file is given."
        ),
    )

    parser.add_argument(
        "--cwd",
        default=None,
        help=(
            "Working directory for the local MCP server started "
            "via --server. Ignored when --servers-file is given."
        ),
    )

    parser.add_argument(
        "--servers-file",
        default=None,
        help=(
            "Optional path to a JSON file registering one or more local "
            "and/or remote MCP servers. When omitted, mcpeanut runs with "
            "its built-in workspace/system_info tools (or a persisted "
            "servers-file default, if set). When given, --server/"
            "--server-arg/--cwd are ignored. See config/__init__.py for "
            "the file format."
        ),
    )

    parser.add_argument(
        "--remote",
        action="append",
        dest="remote_servers",
        metavar="NAME=URL",
        help=(
            "Register an additional remote MCP server reached "
            "over HTTP, e.g. --remote search=https://example.com/mcp. "
            "For a server reached over raw TCP instead, use "
            "--servers-file with a 'tcp' entry. Can be specified "
            "multiple times, and combined with either --server or "
            "--servers-file. On its own, one or more --remote flags "
            "are enough to run mcpeanut with no local server at all."
        ),
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=(
            "Maximum runner/tool iterations "
            f"(default: {DEFAULT_MAX_ITERATIONS})."
        ),
    )

    parser.add_argument(
        "--columns",
        type=int,
        default=CLI_COLUMNS,
        help=(
            "CLI output width in columns "
            f"(default: {CLI_COLUMNS})."
        ),
    )

    parser.add_argument(
        "--full-width",
        action="store_true",
        help=(
            "Use the full width of the terminal"
        )
    )


def _add_introspection_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """Flags that report what mcpeanut found and exit without
    running the runner."""

    parser.add_argument(
        "--tools",
        action="store_true",
        help="List MCP tools and exit.",
    )

    parser.add_argument(
        "--tools-json",
        nargs="?",
        const=True,
        default=False,
        metavar="FILE",
        help=(
            "Print a JSON array of every discovered tool's "
            "definition (name, description, input schema) and "
            "exit. With no value, prints to stdout. Given a "
            "FILE path, writes the JSON there instead."
        ),
    )


def _add_output_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """What reaches the terminal, and where prompts come from."""

    parser.add_argument(
        "--no-banner",
        action="store_true",
        help="Disable the interactive banner.",
    )

    ntfy_group = parser.add_argument_group(
        "Ntfy",
        "Used to remote connect with the runner."
    )

    ntfy_group.add_argument(
        "--ntfy-server",
        default=DEFAULT_NTFY_SERVER,
        help=(
            "The ntfy server to connect through."
        )
    )

    ntfy_group.add_argument(
        "--ntfy-topic",
        metavar="TOPIC",
        default=None,
        help=(
            "Listen for prompts on the given ntfy.sh topic instead "
            "of the terminal, and publish answers back to it — lets "
            "an interactive session be driven from a phone or "
            "another machine via push notifications. The topic name "
            "is the only thing protecting it on the public ntfy.sh "
            "server, so use an unguessable string. Ignored with a "
            "one-shot prompt."
        ),
    )

    verbosity_group = parser.add_mutually_exclusive_group()

    verbosity_group.add_argument(
        "-v",
        action="count",
        default=0,
        dest="verbosity",
        help=(
            "Increase progress output. Repeatable: -v for "
            "high-level milestones, -vv to also show per-tool-call/"
            "per-step detail, -vvv for full detail (raw arguments "
            "and raw model output). Cannot be combined with "
            "--silent."
        ),
    )

    verbosity_group.add_argument(
        "--silent",
        action="store_true",
        help=(
            "Suppress all output except the final response: no "
            "banner, no spinner, no progress/status messages. "
            "Cannot be combined with -v."
        ),
    )

    parser.add_argument(
        "--output-format",
        choices=["text", "json"],
        default="text",
        help=(
            "Format for the final answer in one-shot mode. 'json' "
            "outputs a structured object with 'answer', 'model', and "
            "'provider' fields, useful for programmatic use "
            "(default: text)."
        ),
    )

    stop_group = parser.add_argument_group(
        "interactive",
        "How to cancel a running request.",
    )

    stop_group.add_argument(
        "--stop-key",
        default=STOP_KEY,
        help=(
            "Key that cancels the currently running request. A "
            "friendly key name (\'escape\', \'ctrl-c\', \'ctrl-d\', "
            "\'ctrl-g\') or a single character. "
            f"(default: {STOP_KEY!r})."
        ),
    )


def _add_budget_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """Per-request limits handed to the model."""

    parser.add_argument(
        "--context-length",
        type=int,
        default=DEFAULT_CONTEXT_LENGTH,
        help=(
            "Context window in tokens "
            f"(default: {DEFAULT_CONTEXT_LENGTH})."
        ),
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help=(
            "Maximum output tokens "
            f"(default: {DEFAULT_MAX_OUTPUT_TOKENS})."
        ),
    )
