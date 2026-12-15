from __future__ import annotations

import re
from dataclasses import dataclass

from peanut_core.messages import user_message
from peanut_core.runtime_context import with_runtime_context
from peanut_logging import get_logger
from peanut_providers import ProviderClient
from mcpeanut.config import get_prompt

from .context import RunContext
from .models import Plan
from .prompt_blocks import delimited_block, result_tool_name
from .summarize import summarize_text
from .json_parsing import (
    JSONExtractionError,
    extract_json_object,
    strip_reasoning,
)

_logger = get_logger("verifier")


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    passed: bool
    reason: str


class Verifier:
    """Optional critic role that checks the synthesized answer.

    A configured role (``llm.verifier.enabled: true``), disabled by
    default. It asks a model to compare the proposed final answer with
    the user's request and the completed step evidence, and returns a
    pass/fail verdict. Unparseable output is treated as a failure so a
    broken verifier cannot silently rubber-stamp bad answers.
    """

    def __init__(self, provider: ProviderClient) -> None:
        self.provider = provider

    def verify(
        self,
        prompt: str,
        plan: Plan,
        context: RunContext,
        *,
        answer: str,
        generation: int,
    ) -> VerificationVerdict:
        per_step_cap = 1500
        blocks: list[str] = []
        for step in plan.steps:
            result = context.result_for(step.step_id, generation=generation)
            if result is None:
                continue
            text = result.text.strip() or "(no output)"
            blocks.append(
                delimited_block(
                    "step",
                    summarize_text(text, max_chars=per_step_cap),
                    attrs={
                        "id": step.step_id,
                        "tool": result_tool_name(result),
                        "status": "succeeded" if result.success else "failed",
                        "description": step.description,
                    },
                )
            )

        message = (
            delimited_block("user_request", prompt)
            + "\n\n"
            + delimited_block("proposed_answer", answer or "(empty answer)")
            + "\n\n"
            + delimited_block(
                "step_results", "\n".join(blocks) or "(no step results)"
            )
        )

        try:
            response = self.provider.chat(
                messages=[user_message(message)],
                tools=(),
                system=with_runtime_context(get_prompt("verifier")),
            )
        except Exception as exc:
            _logger.warning(
                "Verifier request failed.",
                extra={"event": "verifier_request_failed", "error": str(exc)},
            )
            return VerificationVerdict(
                passed=False,
                reason=f"verifier request failed: {exc}",
            )

        return self._parse_verdict(response.content)

    @staticmethod
    def _parse_verdict(text: str) -> VerificationVerdict:
        raw = strip_reasoning(text or "")
        if not raw:
            return VerificationVerdict(
                passed=False, reason="verifier returned an empty response"
            )

        try:
            parsed = extract_json_object(raw)
        except JSONExtractionError:
            # Small models often answer "PASS: ..." / "FAIL: ..." in
            # plain text despite the JSON instruction. Honour an explicit
            # verdict keyword instead of failing every run.
            lowered = raw.lower()
            fails = re.search(
                r"\b(fail|failed|reject|rejected|incorrect|invalid)\b",
                lowered,
            ) or "not pass" in lowered
            passes = re.search(
                r"\b(pass|passed|ok|okay|valid|yes)\b", lowered
            )
            if fails:
                return VerificationVerdict(
                    passed=False, reason=raw[:300] or "verifier said fail"
                )
            if passes:
                return VerificationVerdict(
                    passed=True, reason=raw[:300] or "verifier said pass"
                )
            return VerificationVerdict(
                passed=False,
                reason=f"verifier output was not valid JSON: {raw[:120]}",
            )

        verdict = str(parsed.get("verdict", "")).strip().lower()
        reason = str(parsed.get("reason", "")).strip() or "no reason given"
        passed = (
            verdict in {"pass", "passed", "ok", "yes"}
            or parsed.get("passed") is True
        )
        return VerificationVerdict(passed=passed, reason=reason)
