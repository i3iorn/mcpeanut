import datetime

from mcpeanut.config import load_server_configs
from peanut_providers import available_providers
from mcpeanut.feedback import FeedbackRecord, Rating
from mcpeanut.console.output import output
from ._command import InteractiveCommand
from .input import CommandInput
from .parameter import CommandParameter
from .registry import COMMAND_REGISTRY
from .result import CommandResult, CommandState


# ----------------------------------------------------------------------
# /quit
# ----------------------------------------------------------------------

def quit_fn(command_input: CommandInput) -> CommandResult:
    return CommandResult(
        handled=True,
        break_loop=True,
        message=["Exiting interactive mode."],
    )


quit_command = InteractiveCommand(
    name="/quit",
    description="Exit the interactive mode.",
    aliases=("exit", "q"),
    command=quit_fn,
)


# ----------------------------------------------------------------------
# /clear
# ----------------------------------------------------------------------

def clear_fn(command_input: CommandInput) -> CommandResult:
    output.terminal.write("\033[2J\033[H")

    output.banner(
        model=command_input.provider.model,
        tools=command_input.tools,
        width=command_input.columns,
        provider=_provider_name(command_input.provider),
        context_length=command_input.context_length,
        max_output_tokens=command_input.max_output_tokens,
        commands=sorted(
            c.name
            for c in COMMAND_REGISTRY
        ),
    )

    return CommandResult(
        handled=True,
        message=["Screen cleared."],
    )


clear_command = InteractiveCommand(
    name="/clear",
    description="Clear the screen.",
    aliases=("cls",),
    command=clear_fn,
)


# ----------------------------------------------------------------------
# /feedback
# ----------------------------------------------------------------------

def feedback_fn(command_input: CommandInput) -> CommandResult:
    if command_input.last_answer is None:
        return CommandResult(
            handled=True,
            message=[
                "No previous answer to provide feedback on."
            ],
        )

    if not command_input.feedback_sink:
        return CommandResult(
            handled=True,
            message=[
                "No feedback sink configured."
            ],
        )

    # Allow:
    #
    #   /feedback
    #
    # to retain the existing interactive prompt.
    #
    # And:
    #
    #   /feedback 5
    #
    # or:
    #
    #   /feedback 5 "great response"
    #
    # to provide feedback directly.
    rating_str = command_input.get("rating")

    if rating_str is None:
        # There is no rating argument to fall back to, so this reads
        # directly from the terminal — which does not exist when the
        # session is driven by a non-terminal prompt source (e.g.
        # --ntfy-topic). Nobody will ever answer that prompt, so
        # `input()` raises EOFError immediately rather than hanging;
        # a plain Ctrl-C on a real terminal hits the same path via
        # KeyboardInterrupt. Both are "no rating was given", not a
        # crash — the caller should supply `/feedback <rating>`
        # directly when there's no interactive terminal to prompt.
        try:
            rating_str = input(
                output.feedback_prompt(
                    width=command_input.columns,
                )
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return CommandResult(
                handled=True,
                message=[
                    "No rating provided; feedback cancelled.",
                    "Usage: /feedback <rating> [context]",
                ],
            )

    try:
        rating = Rating.from_string(rating_str)
    except ValueError as exc:
        return CommandResult(
            handled=True,
            error=exc,
            message=[
                f"Invalid rating: {rating_str}"
            ],
        )

    context = command_input.get("context")

    answer = str(command_input.last_answer)

    if context:
        answer = f"{answer}\n\nFeedback context: {context}"

    record = FeedbackRecord(
        prompt=command_input.prompt,
        answer=answer,
        timestamp=datetime.datetime.now(),
        model=command_input.provider.model,
        rating=rating,
        run_id=command_input.run_id,
        role=command_input.role,
        provider=command_input.provider_name,
        outcome=command_input.outcome,
        source="slash_feedback",
    )

    command_input.feedback_sink.submit(record)

    return CommandResult(
        handled=True,
        message=[
            f"Feedback submitted with rating: {rating.value}"
        ],
    )


feedback_command = InteractiveCommand(
    name="/feedback",
    description="Provide feedback about the application.",
    aliases=("fb", "f"),
    command=feedback_fn,
    parameters=(
        CommandParameter(
            name="rating",
            description="Feedback rating.",
            required=False,
        ),
        CommandParameter(
            name="context",
            description="Additional feedback context.",
            required=False,
        ),
    ),
)


# ----------------------------------------------------------------------
# /tools
# ----------------------------------------------------------------------

def tools_fn(command_input: CommandInput) -> CommandResult:
    output.tools(
        command_input.tools,
        width=command_input.columns,
    )

    return CommandResult(
        handled=True,
    )


tools_command = InteractiveCommand(
    name="/tools",
    description="List available tools.",
    aliases=(),
    command=tools_fn,
)


# ----------------------------------------------------------------------
# /model
# ----------------------------------------------------------------------

def _provider_models(provider) -> list[str]:
    """Return available models from a provider, handling both property
    and method styles across provider implementations.

    Returns an empty list if the provider cannot enumerate models
    (e.g. the Ollama server is unreachable, or a test double doesn't
    report any).
    """
    try:
        models = provider.models
        if callable(models):
            return models()
        return list(models)
    except Exception:  # pragma: no cover - defensive
        return []


def _provider_name(provider) -> str:
    """The provider's registered name, for display and matching.

    Adapters carry ``provider_name``; test doubles and older clients
    may not, in which case the class name is the most useful label
    available. (``provider.config`` is a ``ModelSettings`` and has
    no provider name on it.)
    """

    name = getattr(provider, "provider_name", None)
    if isinstance(name, str) and name:
        return name
    return type(provider).__name__


_PROVIDER_ALIASES = {
    "llama_cpp": "llama.cpp",
    "llama-cpp": "llama.cpp",
    "llamacpp": "llama.cpp",
}


def _normalize_provider_name(name: str) -> str:
    """Canonical form of a user-typed provider name: lower-cased,
    with the common spellings of llama.cpp folded onto it."""

    normalized = name.strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


# `/model` and `/provider` take their persistence opt-in as a
# trailing positional token (`save` or `--save`) because command
# parameters are positional only — there is no generic flag parser.
_SAVE_TOKENS = {"save", "--save"}


def _take_save_flag(*values: str | None) -> bool:
    return any(value in _SAVE_TOKENS for value in values)


def model_fn(command_input: CommandInput) -> CommandResult:
    requested_model = command_input.get("model")

    # `/model --save` lands the flag in the model slot; treat it as
    # "no model requested" rather than a model literally named
    # "--save".
    persist = _take_save_flag(requested_model, command_input.get("save"))
    if requested_model in _SAVE_TOKENS:
        requested_model = None

    if requested_model:
        # Validate against available models before switching.
        available = _provider_models(command_input.provider)
        if available and requested_model not in available:
            return CommandResult(
                handled=True,
                error=ValueError(
                    f"Unknown model {requested_model!r} for provider "
                    f"{_provider_name(command_input.provider)}. "
                    f"Available: {', '.join(available)}"
                ),
                message=[
                    f"Unknown model {requested_model!r}. Available: "
                    f"{', '.join(available)}",
                    "Usage: /model <model-name> [--save]",
                ],
            )

        # The actual switch happens in InteractiveSession, which
        # holds the AgentRunner this command has no reference to.
        # `state` is how a command asks the session to act on its
        # behalf; the session reports success or failure once the
        # switch has actually been attempted.
        return CommandResult(
            handled=True,
            state=CommandState(model=requested_model, persist=persist),
        )

    available = _provider_models(command_input.provider)
    current = command_input.provider.model

    lines = [
        f"\nProvider: {_provider_name(command_input.provider)}",
        f"Model: {current}",
        f"Context length: {command_input.context_length:,} tokens",
        f"Max output tokens: {command_input.max_output_tokens:,}",
        "",
    ]
    if available:
        lines.append("Available models:")
        for m in available:
            marker = " (current)" if m == current else ""
            lines.append(f"  {m}{marker}")
    else:
        lines.append("(provider does not report available models)")

    lines.append("")
    lines.append("Switch model: /model <model-name> [--save]")
    lines.append("Switch provider: /provider <provider> [model] [--save]")

    output.info("\n".join(lines))

    return CommandResult(
        handled=True,
    )


# ----------------------------------------------------------------------
# /provider
# ----------------------------------------------------------------------

def provider_fn(command_input: CommandInput) -> CommandResult:
    requested_provider = command_input.get("provider")
    requested_model = command_input.get("model")

    # `/provider ollama --save` lands the flag in the model slot.
    persist = _take_save_flag(requested_model, command_input.get("save"))
    if requested_model in _SAVE_TOKENS:
        requested_model = None

    available = available_providers()
    current_name = _provider_name(command_input.provider)

    if not requested_provider:
        lines = [f"\nProvider: {current_name}\n", "Available providers:"]
        for name in available:
            marker = " (current)" if name.lower() == current_name.lower() else ""
            lines.append(f"  {name}{marker}")
        lines.append("")
        lines.append("Switch provider: /provider <provider> [model] [--save]")

        output.info("\n".join(lines))

        return CommandResult(
            handled=True,
        )

    normalized = _normalize_provider_name(requested_provider)
    canonical = next(
        (name for name in available if name.lower() == normalized), None
    )

    if canonical is None:
        return CommandResult(
            handled=True,
            error=ValueError(
                f"Unknown provider {requested_provider!r}. "
                f"Available: {', '.join(available)}"
            ),
            message=[
                f"Unknown provider {requested_provider!r}. "
                f"Available: {', '.join(available)}",
                "Usage: /provider <provider> [model] [--save]",
            ],
        )

    # As with /model, the session performs the switch: it builds the
    # new provider client (validating an explicitly requested model
    # against it, and keeping the current model when it carries over
    # or falling back to the new provider's first model), swaps it
    # into the runner, and persists only when `persist` was asked for.
    return CommandResult(
        handled=True,
        state=CommandState(
            provider=canonical,
            provider_model=requested_model,
            persist=persist,
        ),
    )


model_command = InteractiveCommand(
    name="/model",
    description="Show or select a model.",
    aliases=(),
    command=model_fn,
    parameters=(
        CommandParameter(
            name="model",
            description="Model name.",
            required=False,
        ),
        CommandParameter(
            name="save",
            description="Pass 'save' or '--save' to persist the model as the default.",
            required=False,
        ),
    ),
)


# ----------------------------------------------------------------------
# /models
# ----------------------------------------------------------------------

models_command = InteractiveCommand(
    name="/models",
    description="Show or select a model.",
    aliases=(),
    command=model_fn,
    parameters=(
        CommandParameter(
            name="model",
            description="Model name.",
            required=False,
        ),
        CommandParameter(
            name="save",
            description="Pass 'save' or '--save' to persist the model as the default.",
            required=False,
        ),
    ),
)


# ----------------------------------------------------------------------
# /provider(s)
# ----------------------------------------------------------------------

provider_command = InteractiveCommand(
    name="/provider",
    description="Show or select a provider.",
    aliases=(),
    command=provider_fn,
    parameters=(
        CommandParameter(
            name="provider",
            description="Provider name (e.g. ollama, llama.cpp).",
            required=False,
        ),
        CommandParameter(
            name="model",
            description="Model to use with the new provider. Defaults to the current model when available there, else its first model.",
            required=False,
        ),
        CommandParameter(
            name="save",
            description="Pass 'save' or '--save' to persist the provider and model as the defaults.",
            required=False,
        ),
    ),
)


providers_command = InteractiveCommand(
    name="/providers",
    description="Show or select a provider.",
    aliases=(),
    command=provider_fn,
    parameters=provider_command.parameters,
)


# ----------------------------------------------------------------------
# /help
# ----------------------------------------------------------------------

def help_fn(command_input: CommandInput) -> CommandResult:
    output.help(
        commands=sorted(COMMAND_REGISTRY, key=lambda c: c.name),
        width=command_input.columns,
    )

    return CommandResult(
        handled=True,
    )


help_command = InteractiveCommand(
    name="/help",
    description="Show this help message.",
    aliases=("h", "?"),
    command=help_fn,
)


# ----------------------------------------------------------------------
# /reload
# ----------------------------------------------------------------------

def reload_fn(command_input: CommandInput) -> CommandResult:
    from ...base import get_resolved_server_file

    server_file = get_resolved_server_file()
    if server_file is None:
        return CommandResult(
            handled=True,
            message=[
                "No servers file to reload: this session wasn't "
                "started with --servers-file, --server, --remote, "
                "or a persisted default servers-file."
            ],
        )

    try:
        server_configs = load_server_configs(server_file)
    except ValueError as exc:
        return CommandResult(
            handled=True,
            error=exc,
            message=[f"Failed to reload servers: {exc}"],
        )

    return CommandResult(
        handled=True,
        message=[f"Reloaded {len(server_configs)} server(s) from {server_file}."],
        # InteractiveSession has no reference to `RESOLVED_SERVER_FILE`
        # or the loader, so — like /model's switch — this hands the
        # loaded configs to the session via `state` and lets it apply
        # them to the live MCPServerManager on this command's behalf.
        state=CommandState(server_configs=server_configs),
    )

reload_command = InteractiveCommand(
    name="/reload",
    description="Reload the server configuration.",
    aliases=(),
    command=reload_fn,
)


# ----------------------------------------------------------------------
# /history
# ----------------------------------------------------------------------

def history_fn(command_input: CommandInput) -> CommandResult:
    history = command_input.turn_history or []

    if not history:
        return CommandResult(
            handled=True,
            message=["No conversation history yet."],
        )

    n_param = command_input.get("n")
    try:
        n = int(n_param) if n_param else len(history)
    except ValueError:
        n = len(history)

    n = max(1, min(n, len(history)))
    turns = history[-n:]

    lines = [f"Last {len(turns)} turn(s):"]
    for i, (turn_prompt, turn_answer) in enumerate(turns, 1):
        truncated = turn_answer[:200] + ("..." if len(turn_answer) > 200 else "")
        lines.append(f"  {i}. User: {turn_prompt}")
        lines.append(f"     Assistant: {truncated}")

    return CommandResult(
        handled=True,
        message=lines,
    )


history_command = InteractiveCommand(
    name="/history",
    description="Show the last conversation turns (with truncated answers).",
    aliases=("hist",),
    command=history_fn,
    parameters=(
        CommandParameter(
            name="n",
            description="Number of turns to show (default: all).",
            required=False,
        ),
    ),
)
