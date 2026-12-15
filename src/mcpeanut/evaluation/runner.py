from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from peanut_core.messages import user_message
from peanut_providers import ProviderClient
from peanut_logging import get_logger
from .dataset import EvalCase

_logger = get_logger("evaluation")

# ============================================================
# Replaying tool-matcher cases against a model
# ============================================================
#
# Two scores are reported rather than one, because they fail for
# different reasons and are fixed differently:
#
#   tool accuracy      - did it reach for the right tool at all?
#   exact-match        - right tool AND identical arguments.
#
# A model that picks the right tool but fumbles arguments is a
# different (and usually easier) problem than one that reaches
# for the wrong tool entirely, so collapsing both into a single
# number would hide which one you actually have.
#


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    """The result of replaying one case."""

    case: EvalCase
    predicted_tool: str | None
    predicted_arguments: dict[str, Any] | None
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_correct(self) -> bool:
        return (
            self.error is None
            and self.predicted_tool == self.case.expected_tool
        )

    @property
    def exact_match(self) -> bool:
        return (
            self.tool_correct
            and self.predicted_arguments == self.case.expected_arguments
        )

    def describe_failure(self) -> str:
        """A one-line explanation of what went wrong, for reports."""

        if self.error is not None:
            return f"error: {self.error}"

        if self.predicted_tool is None:
            return "no tool call proposed"

        if not self.tool_correct:
            return (
                f"wrong tool: expected {self.case.expected_tool!r}, "
                f"got {self.predicted_tool!r}"
            )

        return (
            f"wrong arguments: expected {self.case.expected_arguments!r}, "
            f"got {self.predicted_arguments!r}"
        )


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregate scores across every replayed case."""

    model: str
    outcomes: tuple[CaseOutcome, ...]

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def tool_correct(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.tool_correct)

    @property
    def exact_matches(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.exact_match)

    @property
    def errors(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.error is not None)

    @property
    def tool_accuracy(self) -> float:
        return self.tool_correct / self.total if self.total else 0.0

    @property
    def exact_match_accuracy(self) -> float:
        return self.exact_matches / self.total if self.total else 0.0

    def failures(self) -> tuple[CaseOutcome, ...]:
        return tuple(
            outcome for outcome in self.outcomes if not outcome.exact_match
        )

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable summary, for diffing two runs."""

        return {
            "model": self.model,
            "total": self.total,
            "tool_correct": self.tool_correct,
            "exact_matches": self.exact_matches,
            "errors": self.errors,
            "tool_accuracy": round(self.tool_accuracy, 4),
            "exact_match_accuracy": round(self.exact_match_accuracy, 4),
        }


def check_eval_gates(
    report: EvalReport,
    *,
    min_tool_accuracy: float | None = None,
    min_exact_match: float | None = None,
    baseline: dict[str, Any] | None = None,
    baseline_max_drop: float = 0.0,
) -> list[str]:
    """Return human-readable gate failures for an evaluation report.

    Empty list means the report passed every configured threshold and
    does not regress beyond ``baseline_max_drop`` versus ``baseline``
    (a prior ``--json`` report). This is what makes eval usable as a
    promotion gate for prompt/config/model changes.
    """

    failures: list[str] = []

    if min_tool_accuracy is not None and report.tool_accuracy < min_tool_accuracy:
        failures.append(
            f"tool accuracy {report.tool_accuracy:.4f} is below minimum "
            f"{min_tool_accuracy:.4f}"
        )

    if (
        min_exact_match is not None
        and report.exact_match_accuracy < min_exact_match
    ):
        failures.append(
            f"exact-match accuracy {report.exact_match_accuracy:.4f} is "
            f"below minimum {min_exact_match:.4f}"
        )

    if baseline is not None:
        for metric, current in (
            ("tool_accuracy", report.tool_accuracy),
            ("exact_match_accuracy", report.exact_match_accuracy),
        ):
            if metric not in baseline:
                continue
            try:
                previous = float(baseline[metric])
            except (TypeError, ValueError):
                failures.append(
                    f"baseline field {metric!r} is not numeric"
                )
                continue
            if current + baseline_max_drop + 1e-12 < previous:
                failures.append(
                    f"{metric} regressed from {previous:.4f} to "
                    f"{current:.4f} (allowed drop {baseline_max_drop:.4f})"
                )

    return failures


def run_eval(
    provider: ProviderClient,
    cases: Sequence[EvalCase],
    *,
    system_prompt: str,
    parallel: int = 1,
) -> EvalReport:
    """Replay every case against `provider` and score the results.

    The recorded prompt is replayed verbatim rather than rebuilt
    from the step: the case captures what the matcher was actually
    asked, so a later change to prompt construction shows up as a
    score change instead of silently altering what is measured.

    A provider failure on one case is recorded on that case rather
    than raised, so one flaky request doesn't discard the whole run.
    """

    _logger.info(
        "Starting evaluation.",
        extra={
            "event": "evaluation_started",
            "model": provider.model,
            "case_count": len(cases),
        },
    )

    if parallel <= 1:
        outcomes: list[CaseOutcome] = []

        for case in cases:
            outcome = _run_case(provider, case, system_prompt=system_prompt)
            outcomes.append(outcome)
            _logger.debug(
                "Scored one eval case.",
                extra={
                    "event": "evaluation_case_scored",
                    "case": case.label,
                    "tool_correct": outcome.tool_correct,
                    "exact_match": outcome.exact_match,
                    "error": outcome.error,
                },
            )
    else:
        results: list[tuple[EvalCase, CaseOutcome]] = []

        with ThreadPoolExecutor(
            max_workers=min(parallel, len(cases) or 1)
        ) as pool:
            future_to_case = {
                pool.submit(
                    _run_case,
                    provider,
                    case,
                    system_prompt=system_prompt,
                ): case
                for case in cases
            }

            for future in as_completed(future_to_case):
                case = future_to_case[future]
                outcome = future.result()
                results.append((case, outcome))

        # Preserve input order for the report
        case_order = {case: i for i, case in enumerate(cases)}
        results.sort(key=lambda item: case_order[item[0]])
        outcomes = [outcome for _, outcome in results]

    report = EvalReport(model=provider.model, outcomes=tuple(outcomes))

    _logger.info(
        "Evaluation completed.",
        extra={"event": "evaluation_completed", **report.to_dict()},
    )

    return report


def _run_case(
    provider: ProviderClient,
    case: EvalCase,
    *,
    system_prompt: str,
) -> CaseOutcome:

    try:
        response = provider.chat(
            messages=[user_message(case.prompt)],
            tools=case.tools,
            system=system_prompt,
        )

    except Exception as exc:
        return CaseOutcome(
            case=case,
            predicted_tool=None,
            predicted_arguments=None,
            error=str(exc),
            details={
                "case_label": case.label,
                "expected_tool": case.expected_tool,
                "predicted_tool": None,
                "predicted_arguments": None,
                "failure": f"provider error: {exc}",
            },
        )

    if not response.has_tool_calls:
        return CaseOutcome(
            case=case,
            predicted_tool=None,
            predicted_arguments=None,
            details={
                "case_label": case.label,
                "expected_tool": case.expected_tool,
                "predicted_tool": None,
                "predicted_arguments": None,
                "failure": "no tool call proposed",
            },
        )

    # Only the first call is scored: the matcher is single-shot by
    # design and executes only the first proposed call, so scoring
    # any other would measure something the runner never runs.
    call = response.tool_calls[0]

    return CaseOutcome(
        case=case,
        predicted_tool=call.name,
        predicted_arguments=dict(call.arguments),
        details={
            "case_label": case.label,
            "expected_tool": case.expected_tool,
            "predicted_tool": call.name,
            "predicted_arguments": dict(call.arguments),
            "tool_correct": (
                case.expected_tool == call.name
            ),
            "exact_match": (
                case.expected_tool == call.name
                and case.expected_arguments == dict(call.arguments)
            ),
        },
    )
