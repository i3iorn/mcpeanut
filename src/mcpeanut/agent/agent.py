from __future__ import annotations

from dataclasses import replace

from peanut_logging import get_logger, run_context
from mcpeanut.console.output import output
from peanut_core.runtime_context import runtime_context
from peanut_core.stop import StopRequest, StopRequested

from peanut_tools import ToolExecutor
from peanut_providers import ProviderMessage, ProviderClient
from .config import AgentConfig
from .conversation import (
    Conversation,
    ConversationLimits,
    estimate_text_tokens,
    estimate_tool_schema_tokens,
)
from .loop import AgentLoop, AgentResult
from mcpeanut.tool_policy import ToolPolicy
from .tool_runner import ToolRunner
from mcpeanut.config import DEFAULT_MAX_MESSAGES
from mcpeanut.improvement.lessons import (
    LessonStore,
    format_lessons_for_prompt,
    retrieve_lessons,
)

_logger = get_logger("agent")


class Agent:
    """MCPeanut runner.

    Coordinates the language model, conversation state,
    tool registry, tool execution, and runner loop.
    """

    def __init__(
        self,
        provider: ProviderClient,
        executor: ToolExecutor,
        config: AgentConfig | None = None,
        loop_class: type | None = None,
        approval_callback=None,
    ) -> None:

        self.provider = provider
        self.config = config or AgentConfig()
        self.executor = executor
        self._loop_class = loop_class or AgentLoop
        self._approval_callback = approval_callback

        self.conversation = Conversation(limits=_conversation_limits(provider))

        self.lessons = (
            LessonStore(self.config.lessons_file)
            if self.config.lessons_file
            else None
        )
        self.tool_policy = ToolPolicy(
            allow=tuple(self.config.tool_allowlist),
            deny=tuple(self.config.tool_denylist),
            require_approval_for_mutations=self.config.require_approval_for_mutations,
        )
        self.tool_runner = ToolRunner(
            self.executor,
            lessons=self.lessons,
            provider_info=self._provider_snapshot,
            policy=self.tool_policy,
            approval_callback=self._approval_callback,
        )

        _logger.debug(
            "Agent initialized.",
            extra={
                "event": "agent_initialized",
                "model": provider.model,
                "tool_count": len(self.get_registered_tools()),
                "max_iterations": self.config.max_iterations,
            },
        )

    # ========================================================
    # Public API
    # ========================================================

    def with_new_model(self, requested_model: str) -> Agent:
        updated_config = replace(
            self.provider.config,
            model=requested_model,
        )
        new_provider = self.provider.__class__(updated_config)
        return Agent(
            new_provider,
            config=self.config,
            executor=self.executor,
            loop_class=self._loop_class,
            approval_callback=self._approval_callback,
        )

    def with_new_provider(self, provider_client: ProviderClient) -> Agent:
        """Return a copy of this agent talking to a different provider client.

        The caller builds the client (``create_provider`` with the
        current provider's settings, adjusted as needed); this only
        carries over the executor, config, and runner-loop class so
        the conversation can be preserved by the caller exactly as
        with :meth:`with_new_model`.
        """

        return Agent(
            provider_client,
            config=self.config,
            executor=self.executor,
            loop_class=self._loop_class,
            approval_callback=self._approval_callback,
        )

    def get_provider_name(self) -> str:
        """Return the name of the provider serving this agent."""

        name = getattr(self.provider, "provider_name", None)
        if isinstance(name, str) and name:
            return name
        return type(self.provider).__name__

    def get_model_name(self) -> str:
        """Return the configured model name."""
        return self.provider.model

    def _provider_snapshot(self) -> tuple[str, str]:
        name = getattr(self.provider, "provider_name", None)
        provider_name = name if isinstance(name, str) and name else type(
            self.provider
        ).__name__
        try:
            model_name = str(self.provider.model or "")
        except Exception:
            model_name = ""
        return provider_name, model_name

    def _inject_scoped_lessons(self) -> None:
        if not self.config.lessons_file:
            return
        try:
            from mcpeanut.orchestration.example_writer import (
                tool_schema_fingerprints,
            )

            fingerprint, schema_hashes = tool_schema_fingerprints(
                tuple(self.get_registered_tools())
            )
            lessons = retrieve_lessons(
                self.config.lessons_file,
                role="agent_loop",
                tool_schemas=schema_hashes,
                tools_fingerprint=fingerprint,
                limit=self.config.lesson_max_injected,
                max_age_days=self.config.lesson_max_age_days,
            )
            lesson_text = format_lessons_for_prompt(
                lessons,
                max_chars=self.config.lesson_context_chars,
            )
            self.conversation.add_context(
                {"lessons": lesson_text or None}
            )
        except Exception:  # pragma: no cover - best-effort memory
            _logger.warning(
                "Failed to load scoped loop lessons.", exc_info=True
            )

    def get_registered_tools(self) -> tuple:
        """Return the registered tool definitions."""
        return self.executor.registry.definitions

    def get_tool_registry(self):
        """Return the tool registry instance."""
        return self.executor.registry

    def update_registry(self, registry) -> None:
        """Replace the tool registry (e.g. after server reload)."""
        self.executor.registry = registry

    def run(
        self,
        prompt: str,
        *,
        stop: StopRequest | None = None,
    ) -> str:
        """Run the runner against a user prompt and return the answer text.

        Backwards-compatible wrapper around :meth:`run_result`; callers
        that need the structured termination reason should use
        :meth:`run_result` directly.
        """

        return self.run_result(prompt, stop=stop).content

    def run_result(
        self,
        prompt: str,
        *,
        stop: StopRequest | None = None,
    ) -> AgentResult:
        """Run the runner with a run-scoped logging id attached to the result."""

        with run_context() as run_id:
            result = self._run_result(prompt, stop=stop)
            return replace(result, run_id=run_id)

    def _run_result(
        self,
        prompt: str,
        *,
        stop: StopRequest | None = None,
    ) -> AgentResult:
        """Run the runner against a user prompt and return a structured result.

        `stop`, when given, is checked at the top of every loop
        iteration and before each tool call; a requested stop raises
        StopRequested instead of making another model call.
        """

        _logger.info(
            "Agent run started.",
            extra={
                "event": "agent_run_started",
                "prompt": prompt,
            },
        )

        self.executor.reset_failure_memory()
        self._inject_scoped_lessons()
        self.conversation.add_context(runtime_context())
        self.conversation.add_user(prompt)

        output.verbosity(
            1,
            f"Starting runner loop (max_iterations={self.config.max_iterations})."
        )

        with output.spinner("MCPeanut is working") as spinner:
            if stop is not None:
                stop.add_on_stop(
                    lambda: spinner.update("Stopping current request")
                )

                abort = getattr(self.provider, "abort_request", None)
                if abort is not None:
                    stop.add_on_stop(abort)

            try:
                loop = self._loop_class(self) if self._loop_class else AgentLoop(self)
                result = loop.run(stop=stop, spinner=spinner)

                is_limit = result.stop_reason == "iteration_limit"

                _logger.info(
                    "Agent run completed." if not is_limit else "Agent run completed (limit reached).",
                    extra={
                        "event": "agent_run_completed" if not is_limit else "agent_run_limit_reached",
                        "success": not is_limit,
                        "stop_reason": result.stop_reason,
                        "iterations": result.iterations,
                        "tool_calls": result.tool_calls,
                        "tool_failures": result.tool_failures,
                        "skipped_duplicates": result.skipped_duplicates,
                        "estimated_tokens": result.estimated_tokens,
                        "result_preview": result.content[:200],
                    },
                )

                return result

            except StopRequested:

                _logger.info(
                    "Agent run cancelled by the user.",
                    extra={
                        "event": "agent_run_cancelled",
                        "model": self.get_model_name(),
                        "prompt_preview": prompt[:200],
                    },
                )

                raise

            except Exception as exc:

                _logger.exception(
                    "Agent run failed (model=%s): %s",
                    self.get_model_name(),
                    exc,
                    extra={
                        "event": "agent_run_failed",
                        "model": self.get_model_name(),
                        "error": str(exc),
                        "prompt_preview": prompt[:200],
                    },
                )

                raise

    # ========================================================
    # Model
    # ========================================================

    def _log_model_request(self) -> None:
        output.verbosity(2,
            f"Sending {len(self.conversation.messages)} message(s) "
            f"to '{self.get_model_name()}'."
        )
        last_msg = self.conversation.messages[-1] if self.conversation.messages else "(none)"
        output.verbosity(3,
            f"Last message: "
            f"{last_msg}"
        )
        output.verbosity(3,
            f"Offering {len(self.get_registered_tools())} tool schema(s)."
        )
        _logger.debug(
            "Sending messages to model.",
            extra={
                "event": "agent_model_request",
                "message_count": len(self.conversation.messages),
                "model": self.get_model_name(),
                "tool_schema_count": len(self.get_registered_tools()),
            },
        )

    def _log_model_reply(self, response: ProviderMessage) -> None:
        _logger.debug(
            "Model replied.",
            extra={
                "event": "agent_model_reply",
                "has_tool_calls": response.has_tool_calls,
                "content_length": len(response.content),
                "tool_calls": [tc.name for tc in response.tool_calls],
            },
        )
        output.verbosity(2,
            f"Model replied with "
            f"{'a tool call' if response.has_tool_calls else 'text'} "
            f"({len(response.content)} char(s) of content)."
        )
        output.verbosity(3,
            f"Response content: {response.content}"
        )
        output.verbosity(3,
            f"Response tool_calls: "
            f"{[tc.name for tc in response.tool_calls]}"
        )

    def _ask_model(
        self,
        spinner: object | None = None,
        tools: tuple | None = None,
    ) -> ProviderMessage:
        offered = self.get_registered_tools() if tools is None else tools
        if tools is None:
            offered = self.tool_policy.filter_tools(offered)
        system_prompt = self.conversation.system_prompt
        # System prompt context and offered tool schemas consume the
        # same window as messages; account for them before asking the
        # provider so trimming cannot be surprised by an overflow.
        extra_tokens = estimate_text_tokens(system_prompt) + (
            estimate_tool_schema_tokens(offered)
        )
        removed = self.conversation.trim_for_request(extra_tokens=extra_tokens)
        if removed:
            _logger.info(
                "Trimmed conversation for request budget.",
                extra={
                    "event": "agent_request_budget_trim",
                    "removed_messages": removed,
                    "extra_tokens": extra_tokens,
                    "remaining_tokens": self.conversation.estimated_tokens,
                },
            )
        self._log_model_request()
        response = self.provider.chat(
            messages=self.conversation.messages,
            tools=offered,
            system=system_prompt,
        )
        self._log_model_reply(response)
        return response

    def _iteration_limit_message(self) -> str:

        return (
            "MCPeanut reached its maximum number of "
            f"runner iterations "
            f"({self.config.max_iterations}) "
            "before finishing the request."
        )


def _conversation_limits(provider: object) -> ConversationLimits:
    """Derive conversation budgets from the provider's model settings.

    Message count is the configured default; when the provider exposes
    context_length/max_output_tokens (the real adapters do), reserve
    the output budget and trim by estimated input tokens as well.
    """

    settings = getattr(provider, "config", None)
    context_length = getattr(settings, "context_length", None)
    max_output_tokens = getattr(settings, "max_output_tokens", None)

    max_tokens = None
    if isinstance(context_length, int) and context_length > 0:
        reserve = max_output_tokens if isinstance(max_output_tokens, int) else 0
        safety_margin = max(32, int(context_length * 0.05))
        max_tokens = max(
            256, context_length - max(0, reserve) - safety_margin
        )

    return ConversationLimits(
        max_messages=DEFAULT_MAX_MESSAGES,
        max_tokens=max_tokens,
    )