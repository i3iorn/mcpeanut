import json
import os
import sys
from pathlib import Path

from urlps import parse_url

from .config_command import run_config_command
from .daemon_command import run_daemon_command
from .eval_command import run_eval_command
from .finetune_command import run_finetune_command
from .coding_command import build_coding_parser
from .validate_command import build_validate_parser
from .version_command import run_version_command
from .watch_command import run_watch_command
from .task_command import run_task_command
from .log_command import run_log_command
from ..improvement.command import run_improve_command
from .interactive_shell import interactive_shell
from .interactive_shell.stop_control import KeyStopWatcher, _resolve_stop_key
from .parser import build_parser
from mcpeanut.agent import run_agent
from mcpeanut.daemon.ipc import default_socket_path, daemon_is_running, send_request
from mcpeanut.daemon.protocol import DaemonRequest
from mcpeanut.console.output import MAX_VERBOSITY, output
from peanut_providers import available_providers, create_provider, ModelSettings
from peanut_core.stop import StopRequest, StopRequested
from peanut_tools import ToolRegistry, ToolExecutor
from ..config import CLI_COLUMNS, DEFAULT_MODEL, DEFAULT_PROVIDER, MAX_TOOL_RESULT_CHARS, MIN_COLUMNS, get_user_setting
from mcpeanut.feedback import FileFeedbackSink
from mcpeanut.builtin_tools import register_builtin_tools
from mcpeanut.internal_tools import InternalState, register_system_info_tools
from mcpeanut.local_discovery import discover_local_models
from mcpeanut.provider_setup import resolve_provider_selection
from mcpeanut.provider_wizard import run_provider_wizard
from peanut_logging import configure_app_logging, get_logger
from peanut_mcp import MCPServerManager
from ..orchestration import Orchestrator
from .base import _build_logging_config, _build_server_configs, _build_orchestration_config, get_resolved_server_file

_logger = get_logger(__name__)

def _apply_output_settings(args) -> None:
    """Resolve the effective verbosity and spinner state from CLI args.

    mcpeanut.yaml supplies the default; the CLI overrides it. Doing
    this here rather than reading the config constants at each call
    site is what makes -v/-vv/-vvv and --silent take effect at all —
    previously both were parsed and then ignored, so output was
    fixed at whatever `display.verbosity` said.

    `-v` uses argparse's `count` action with default 0, so a value
    above 0 means the user asked for it explicitly; 0 means the flag
    was absent and the config default stands.
    """

    if args.silent:
        output.set_verbosity(0)
        output.show_spinner = False
        return

    if args.verbosity > 0:
        output.set_verbosity(min(args.verbosity, MAX_VERBOSITY))


def _start_and_get_tools(mcp: MCPServerManager) -> ToolRegistry:
    """Start MCP servers and build the tool registry."""
    mcp_tools = mcp.list_tools()
    return ToolRegistry.from_mcp(mcp_tools)


def _build_orchestrator(
    args,
    *,
    mcp,
    tools,
    resolved_provider,
    resolved_model,
    logging_config,
    base_url=None,
) -> Orchestrator:
    """Construct the orchestration pipeline from resolved CLI args.

    One-shot (--orchestrate) and interactive modes both need one;
    the construction was previously duplicated verbatim in both
    branches, so the two could drift apart silently.
    """

    return Orchestrator(
        default_model=resolved_model,
        mcp=mcp,
        tools=tools,
        config=_build_orchestration_config(args, logging_config),
        provider=resolved_provider,
        context_length=args.context_length,
        max_output_tokens=args.max_output_tokens,
        training_examples_path=args.training_examples,
        base_url=base_url,
    )


# ---------------------------------------------------------------------------
# IPC routing (background daemon)
# ---------------------------------------------------------------------------


def _provider_models(provider) -> list[str]:
    """Return available models from a provider, handling both property
    and method styles across provider implementations.

    Returns an empty list if the provider cannot enumerate models."""
    try:
        models = provider.models
        if callable(models):
            return models()
        return list(models)
    except Exception:  # pragma: no cover - defensive
        return []


def _route_through_daemon(request: DaemonRequest) -> int:
    """Send a request to the background daemon and print the response.

    Returns an exit code derived from the daemon's response.
    """
    socket_path = default_socket_path()
    if not daemon_is_running(socket_path):
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    response = send_request(request, socket_path)
    if response.ok:
        if response.result is not None:
            output.json(response.result)
        else:
            output.info("Daemon acknowledged.")
        return 0
    output.error(response.error or "daemon request failed")
    return 1


def _ipc_coding(args) -> int:
    """Route `mcpeanut coding` through the daemon via IPC.

    With --wait, polls task_status until the task reaches a terminal
    state (COMPLETED or FAILED). Without --wait (default), returns the
    task id immediately after submission.
    """
    import time

    request = DaemonRequest(
        cmd="run_task",
        task_id=None,
        workspace=getattr(args, "workspace", "."),
        args={
            "request": args.request,
            "workspace": args.workspace,
            "indexer_db": args.indexer_db,
            "max_steps": args.max_steps,
            "max_findings": args.max_findings,
            "verify": args.verify,
            "check_syntax": args.check_syntax,
            "limit": args.limit,
        },
    )
    response = send_request(request, default_socket_path())
    if not response.ok:
        output.error(response.error or "daemon request failed")
        return 1

    task_id = response.result.get("task_id")
    status = response.result.get("status")
    output.info(f"Task {task_id} submitted (status: {status}).")

    if not getattr(args, "wait", False):
        return 0

    # Poll task_status until terminal.
    deadline = time.time() + 300.0  # 5 minute cap
    while time.time() < deadline:
        time.sleep(2.0)
        status_resp = send_request(
            DaemonRequest(
                cmd="task_status",
                task_id=task_id,
                workspace=args.workspace,
                args={"task_id": task_id},
            ),
            default_socket_path(),
        )
        if not status_resp.ok:
            output.error(
                f"Failed to poll status for {task_id}: {status_resp.error}"
            )
            return 1
        status = status_resp.result.get("status")
        if status in ("completed", "failed"):
            output.info(f"Task {task_id} reached terminal state: {status}")
            return 0 if status == "completed" else 1

    output.error(f"Task {task_id} did not reach terminal state within 5 minutes.")
    return 1


def _ipc_validate(args) -> int:
    """Route `mcpeanut validate` through the daemon via IPC."""
    request = DaemonRequest(
        cmd="validate_task",
        task_id=args.task_id,
        workspace=args.workspace,
        args={
            "task_id": args.task_id,
            "db": args.db,
            "versions_dir": args.versions_dir,
            "json": args.json,
        },
    )
    return _route_through_daemon(request)


def main() -> int:

    argv = sys.argv[1:]

    # `mcpeanut config ...` is dispatched to its own small parser
    # rather than folded into build_parser()'s positional `prompt`
    # argument, which would otherwise conflict with a subcommand
    # occupying the same first positional slot.
    if argv and argv[0] == "config":
        return run_config_command(argv[1:])

    if argv and argv[0] == "improve":
        return run_improve_command(argv[1:])

    if argv and argv[0] == "eval":
        return run_eval_command(argv[1:])

    if argv and argv[0] == "finetune":
        return run_finetune_command(argv[1:])

    if argv and argv[0] == "coding":
        if daemon_is_running(default_socket_path()):
            args = build_coding_parser().parse_args(argv[1:])
            return _ipc_coding(args)
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    if argv and argv[0] == "validate":
        if daemon_is_running(default_socket_path()):
            args = build_validate_parser().parse_args(argv[1:])
            return _ipc_validate(args)
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    if argv and argv[0] == "daemon":
        return run_daemon_command(argv[1:])

    if argv and argv[0] == "watch":
        return run_watch_command(argv[1:])

    if argv and argv[0] in ("tasks", "task"):
        return run_task_command(argv[1:])

    if argv and argv[0] == "logs":
        return run_log_command(argv[1:])

    if argv and argv[0] == "version":
        return run_version_command(argv[1:])

    parser = build_parser()
    args = parser.parse_args(argv)

    os.environ.setdefault(
        "MCPEANUT_FEEDBACK_MODE",
        "enabled" if args.feedback_mode else "disabled"
    )

    if args.max_iterations <= 0:
        parser.error(
            "--max-iterations must be greater than 0."
        )

    if args.full_width:
        args.columns = CLI_COLUMNS

    if args.columns < MIN_COLUMNS:
        parser.error(
            f"--columns must be at least {MIN_COLUMNS}."
        )

    # The writer only exists on the orchestration path, so asking
    # for training examples without --orchestrate would silently
    # capture nothing at all.
    if args.training_examples and not args.orchestrate:
        parser.error(
            "--training-examples requires --orchestrate: tool-matcher "
            "examples are only produced by the orchestration pipeline."
        )

    if args.ntfy_topic and args.prompt:
        parser.error(
            "--ntfy-topic has no effect with a one-shot prompt; "
            "it only applies to interactive mode."
        )

    _apply_output_settings(args)

    # Reject an unusable --stop-key now with a clear message rather
    # than at the first Escape press mid-run.
    try:
        _resolve_stop_key(args.stop_key)
    except ValueError as exc:
        parser.error(str(exc))

    # Checked here rather than with argparse `choices`, which
    # would force the provider registry to be built while the
    # parser is being constructed. An omitted --provider is resolved
    # later from persisted settings or local discovery.
    if (
        args.provider is not None
        and args.provider.strip().lower() not in available_providers()
    ):
        parser.error(
            f"Unknown --provider {args.provider!r}. Available: "
            + ", ".join(available_providers())
        )

    if args.base_url is not None:
        stripped_url = args.base_url.strip()
        if not stripped_url.lower().startswith(("http://", "https://")):
            parser.error(
                "--base-url must be an http:// or https:// URL."
            )

    # Resolve static provider/model: CLI flag > user setting > mcpeanut.yaml
    # default. Auto-discovery / the setup wizard runs after introspection
    # flags (--tools, --tools-json) have had their chance to exit.
    user_provider = get_user_setting("llm.provider")
    user_model = get_user_setting("llm.model")
    user_base_url = get_user_setting("llm.base_url")
    resolved_provider = args.provider or user_provider or DEFAULT_PROVIDER
    resolved_model = args.model or user_model or DEFAULT_MODEL
    resolved_base_url = args.base_url or user_base_url

    # --list-models: list available models from the provider and exit.
    if args.list_models:
        if (
            args.provider
            or args.model
            or args.base_url
            or user_provider
            or user_base_url
        ):
            try:
                client = create_provider(
                    resolved_provider,
                    ModelSettings(
                        model=resolved_model,
                        base_url=resolved_base_url,
                    ),
                )
                models = _provider_models(client)
            except Exception as exc:  # pragma: no cover - defensive
                output.error(
                    f"Could not list models for provider "
                    f"{resolved_provider!r}: {exc}"
                )
                return 1
            output.info(
                f"Available models for provider {resolved_provider}:"
            )
            for m in models:
                output.info(f"  {m}")
            return 0

        discovered = discover_local_models()
        if not discovered:
            output.info(
                "No local model servers were found. Run mcpeanut in "
                "an interactive terminal to configure a provider."
            )
            return 1
        for endpoint in discovered:
            output.info(
                f"{endpoint.label} ({endpoint.provider}, "
                f"{endpoint.base_url}):"
            )
            for m in endpoint.models:
                output.info(f"  {m}")
        return 0

    logging_config = _build_logging_config(args)
    configure_app_logging(logging_config)

    _logger.info(
        "mcpeanut starting: mode=%s orchestrate=%s model=%s",
        "one-shot" if args.prompt else "interactive",
        args.orchestrate,
        resolved_model,
    )

    server_configs = _build_server_configs(
        args,
        parser,
    )

    mcp = MCPServerManager()
    if server_configs:
        mcp.load_servers(server_configs)

    # Built-in workspace tools and self-knowledge tools (workspace.*,
    # system_info.*): registered before startup so they are part of
    # the very first tool listing and survive /reload. They make
    # mcpeanut usable with no external MCP servers at all.
    register_builtin_tools(mcp)
    internal_state = InternalState(
        provider=resolved_provider,
        model=resolved_model,
        servers_file=get_resolved_server_file(),
        base_url=resolved_base_url,
    )
    register_system_info_tools(mcp, internal_state)

    try:

        # ----------------------------------------------------
        # Start MCP and get tools
        # ----------------------------------------------------
        mcp.start()
        tools = _start_and_get_tools(mcp)

        # ----------------------------------------------------
        # List tools and exit
        # ----------------------------------------------------

        if args.tools:

            output.tools(
                tools,
                width=args.columns,
            )

            return 0

        if args.tools_json:

            # The neutral view of what MCP advertised, not any one
            # provider's tool schema: this is an introspection flag
            # and should not depend on which provider is selected,
            # or on that provider's SDK being installed.
            payload = json.dumps(
                tools.to_dicts(),
                indent=2,
            )

            if args.tools_json is True:
                output.json(tools.to_dicts())
            else:

                try:
                    Path(args.tools_json).write_text(
                        payload,
                        encoding="utf-8",
                    )
                except OSError as exc:
                    output.error(
                        f"Unable to write tool definitions to "
                        f"'{args.tools_json}': {exc}"
                    )
                    return 1

                output.verbosity(
                    1,
                    f"Wrote tool definitions to {args.tools_json}",
                )

            return 0


        # ----------------------------------------------------
        # Provider resolution: explicit flags > saved config >
        # local model discovery > interactive setup wizard.
        # ----------------------------------------------------

        selection = resolve_provider_selection(
            explicit_provider=args.provider,
            explicit_model=args.model,
            explicit_base_url=args.base_url,
            user_provider=user_provider,
            user_model=user_model,
            user_base_url=user_base_url,
            discover_fn=discover_local_models,
            wizard_fn=(
                (lambda: run_provider_wizard())
                if sys.stdin.isatty()
                else None
            ),
        )

        if selection is None:
            output.error(
                "No local model provider was found and none is configured. "
                "Start an interactive terminal to run the setup wizard, or "
                "pass --provider/--model/--base-url explicitly."
            )
            return 2

        resolved_provider = selection.provider
        resolved_model = selection.model
        resolved_base_url = selection.base_url
        internal_state.provider = resolved_provider
        internal_state.model = resolved_model
        internal_state.base_url = resolved_base_url

        if selection.note:
            output.info(selection.note)

        executor = ToolExecutor(
            mcp=mcp,
            registry=tools,
            max_result_chars=MAX_TOOL_RESULT_CHARS,
        )

        # ----------------------------------------------------
        # One-shot mode
        # ----------------------------------------------------

        orchestrator = None

        if args.prompt:
            stop = StopRequest()

            try:
                with KeyStopWatcher(stop, args.stop_key):
                    if args.orchestrate:
                        orchestrator = _build_orchestrator(
                            args,
                            mcp=mcp,
                            tools=tools,
                            resolved_provider=resolved_provider,
                            resolved_model=resolved_model,
                            logging_config=logging_config,
                            base_url=resolved_base_url,
                        )
                        output.verbosity(1, "Orchestration pipeline enabled.")
                        result = orchestrator.run(args.prompt, stop=stop)

                        if result.stopped:
                            output.error("Stopped the current request.")

                            if args.output_format == "json" and result.answer:
                                payload = {
                                    "answer": result.answer,
                                    "model": resolved_model,
                                    "provider": resolved_provider,
                                    "stopped": True,
                                }
                                output.json(payload)
                            elif result.answer:
                                output.response(
                                    result.answer,
                                    width=args.columns,
                                )

                            return 130

                        answer = result.answer
                    else:
                        answer = run_agent(
                            model=resolved_model,
                            prompt=args.prompt,
                            max_iterations=args.max_iterations,
                            context_length=args.context_length,
                            max_output_tokens=args.max_output_tokens,
                            provider=resolved_provider,
                            executor=executor,
                            stop=stop,
                            base_url=resolved_base_url,
                        )
            except StopRequested as exc:
                output.error("Stopped the current request.")

                partial = getattr(exc, "partial_answer", None)

                if args.output_format == "json" and partial:
                    payload = {
                        "answer": partial,
                        "model": resolved_model,
                        "provider": resolved_provider,
                        "stopped": True,
                    }
                    output.json(payload)

                return 130

            if args.output_format == "json":
                payload = {
                    "answer": answer,
                    "model": resolved_model,
                    "provider": resolved_provider,
                }
                output.json(payload)
            else:
                output.response(
                    answer,
                    width=args.columns,
                )

            return 0

        # ----------------------------------------------------
        # Interactive mode
        # ----------------------------------------------------
        # Always use orchestration pipeline for interactive shell.
        orchestrator = _build_orchestrator(
            args,
            mcp=mcp,
            tools=tools,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
            logging_config=logging_config,
            base_url=resolved_base_url,
        )
        output.verbosity(1, "Orchestration pipeline enabled.")

        sink = FileFeedbackSink(Path.cwd() / "feedback.log")

        interactive_shell(
            model=resolved_model,
            mcp=mcp,
            tools=tools,
            max_iterations=args.max_iterations,
            context_length=args.context_length,
            max_output_tokens=args.max_output_tokens,
            columns=args.columns,
            show_banner=not args.no_banner and not args.silent,
            provider=resolved_provider,
            orchestrator=orchestrator,
            internal_state=internal_state,
            feedback_sink=sink,
            ntfy_topic=args.ntfy_topic,
            ntfy_server=parse_url(args.ntfy_server),
            executor=executor,
            stop_key=args.stop_key,
            base_url=resolved_base_url,
        )

        return 0

    except KeyboardInterrupt:

        _logger.warning("mcpeanut interrupted by the user.")

        output.error(
            "Interrupted."
        )

        return 130

    except Exception as exc:

        # Always capture the full traceback in the log file —
        # the short message on stderr is not enough to diagnose
        # a failure after the fact.
        _logger.exception("mcpeanut crashed: %s", exc)

        output.error(
            str(exc)
        )

        return 1

    finally:
        try:
            _logger.info(
                "Shutting down MCP servers.",
                extra={"event": "mcp_shutdown_start"},
            )
            mcp.close(verbose=args.verbosity > 0)
            _logger.info(
                "MCP servers stopped.",
                extra={"event": "mcp_shutdown_complete"},
            )
        except Exception as exc:
            _logger.warning(
                "MCP shutdown error (ignored): %s", exc,
                extra={"event": "mcp_shutdown_error", "error": str(exc)},
            )
