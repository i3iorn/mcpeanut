from __future__ import annotations

import argparse
import json

from peanut_providers import ModelSettings, available_providers, create_provider
from ..config import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_PROVIDER,
    get_user_setting,
)
from mcpeanut.evaluation import (
    EvalDatasetError,
    check_eval_gates,
    load_eval_cases,
    run_eval,
)
from peanut_logging import get_logger
from mcpeanut.orchestration import tool_matcher_system_prompt
from mcpeanut.console.output import output

_logger = get_logger("cli.eval_command")

# ============================================================
# `mcpeanut eval <dataset.jsonl>`
# ============================================================
#
# Scores a model on the tool-matching task using cases captured
# by --training-examples. The point is comparability: run it once
# against the model you have, fine-tune, run it again against the
# result, and the two numbers are directly comparable because the
# dataset is frozen and the system prompt comes from the matcher
# itself rather than a copy.
#


def build_eval_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="mcpeanut eval",
        description=(
            "Score a model on the tool-matching task, using a JSONL "
            "dataset captured with --training-examples. Reports tool "
            "accuracy (right tool) and exact-match accuracy (right "
            "tool and identical arguments)."
        ),
    )

    parser.add_argument(
        "dataset",
        help="Path to a JSONL dataset written by --training-examples.",
    )

    parser.add_argument(
        "--model",
        default=None,
        metavar="NAME",
        help=(
            "Model to score. Defaults to the configured tool-matcher "
            "model, which is the role this dataset describes."
        ),
    )

    parser.add_argument(
        "--provider",
        default=DEFAULT_PROVIDER,
        metavar="NAME",
        help=f"Model backend to run through (default: {DEFAULT_PROVIDER}).",
    )

    parser.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help="Endpoint URL for an HTTP provider (Ollama or "
        "OpenAI-compatible local server).",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N cases.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help=(
            "Print the summary as one JSON object instead of a "
            "report, for diffing two runs or recording in CI."
        ),
    )

    parser.add_argument(
        "--output-jsonl",
        action="store_true",
        dest="output_jsonl",
        help=(
            "Write each case outcome as one JSON line (case id, "
            "tool_correct, exact_match, error) to stdout, for CI "
            "regression tracking and programmatic analysis."
        ),
    )

    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Evaluate up to N cases concurrently. Default is 1 "
            "(sequential). Only useful for large datasets where the "
            "bottleneck is network latency to the model provider."
        ),
    )

    parser.add_argument(
        "--show-failures",
        type=int,
        default=10,
        metavar="N",
        help="Show at most N failing cases (default: 10; 0 to hide).",
    )

    parser.add_argument(
        "--min-tool-accuracy",
        type=float,
        default=None,
        metavar="RATE",
        help=(
            "Fail (exit 1) when tool accuracy is below RATE (0.0-1.0)."
        ),
    )

    parser.add_argument(
        "--min-exact-match",
        type=float,
        default=None,
        metavar="RATE",
        help=(
            "Fail (exit 1) when exact-match accuracy is below RATE (0.0-1.0)."
        ),
    )

    parser.add_argument(
        "--baseline",
        default=None,
        metavar="FILE",
        help=(
            "Path to a prior `mcpeanut eval --json` output; fail when the "
            "new run regresses beyond --baseline-max-drop."
        ),
    )

    parser.add_argument(
        "--baseline-max-drop",
        type=float,
        default=0.0,
        metavar="DELTA",
        help=(
            "Allowed accuracy drop versus --baseline before failing "
            "(default: 0.0, no regression allowed)."
        ),
    )

    return parser


def run_eval_command(argv: list[str]) -> int:
    """Handle `mcpeanut eval ...`. Returns the process exit code."""

    parser = build_eval_parser()
    args = parser.parse_args(argv)

    _logger.info(
        "eval command started.",
        extra={
            "event": "eval_command_started",
            "dataset": args.dataset,
            "provider": args.provider,
            "model": args.model,
            "limit": args.limit,
        },
    )

    if args.provider.strip().lower() not in available_providers():
        parser.error(
            f"Unknown --provider {args.provider!r}. Available: "
            + ", ".join(available_providers())
        )

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than 0.")

    try:
        cases, skipped = load_eval_cases(args.dataset, limit=args.limit)
    except EvalDatasetError as exc:
        parser.error(str(exc))
        return 2

    if not cases:
        output.info(
            f"No usable eval cases in '{args.dataset}'. Capture some "
            "with: mcpeanut --orchestrate --training-examples "
            f"{args.dataset} '<prompt>'"
        )
        return 1

    model = args.model or _default_tool_matcher_model()
    base_url = args.base_url or get_user_setting("llm.base_url")

    provider = create_provider(
        args.provider,
        ModelSettings(
            model=model,
            context_length=DEFAULT_CONTEXT_LENGTH,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            base_url=base_url,
        ),
    )

    baseline_data = None
    if args.baseline:
        try:
            with open(args.baseline, "r", encoding="utf-8") as handle:
                baseline_data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read --baseline {args.baseline!r}: {exc}")
        if not isinstance(baseline_data, dict):
            parser.error("--baseline must contain a JSON object")

    report = run_eval(
        provider,
        cases,
        system_prompt=tool_matcher_system_prompt(),
        parallel=args.parallel,
    )
    gate_failures = check_eval_gates(
        report,
        min_tool_accuracy=args.min_tool_accuracy,
        min_exact_match=args.min_exact_match,
        baseline=baseline_data,
        baseline_max_drop=args.baseline_max_drop,
    )
    exit_code = 1 if gate_failures else 0

    if args.as_json:
        output.json(
            {
                **report.to_dict(),
                "skipped_rows": len(skipped),
                "gate_failures": gate_failures,
            }
        )
        return exit_code

    if args.output_jsonl:
        for outcome in report.outcomes:
            line = {
                "case": outcome.case.label,
                "expected_tool": outcome.case.expected_tool,
                "predicted_tool": outcome.predicted_tool,
                "predicted_arguments": outcome.predicted_arguments,
                "tool_correct": outcome.tool_correct,
                "exact_match": outcome.exact_match,
                "error": outcome.error,
            }
            output.json(line)
        return exit_code

    _print_report(report, skipped=skipped, show_failures=args.show_failures)

    for failure in gate_failures:
        output.error(f"eval gate failed: {failure}")

    return exit_code


def _default_tool_matcher_model() -> str:
    """The configured tool-matcher model, which this task describes.

    Imported lazily: OrchestrationConfig reads mcpeanut.yaml at
    construction, and there is no reason to pay for that when the
    caller passed --model explicitly.
    """

    from ..config import DEFAULT_MODEL, OrchestrationConfig

    return OrchestrationConfig().resolved_tool_matcher_model(DEFAULT_MODEL)


def _print_report(report, *, skipped, show_failures: int) -> None:

    output.info(f"\nModel:  {report.model}")
    output.info(f"Cases:  {report.total}")

    if skipped:
        output.info(f"Skipped rows: {len(skipped)} (unparsable)")

    output.info(
        f"\n  tool accuracy   {report.tool_accuracy:6.1%}  "
        f"({report.tool_correct}/{report.total} chose the right tool)"
    )
    output.info(
        f"  exact match     {report.exact_match_accuracy:6.1%}  "
        f"({report.exact_matches}/{report.total} right tool and arguments)"
    )

    if report.errors:
        output.info(f"  provider errors {report.errors}")

    failures = report.failures()

    if failures and show_failures > 0:

        output.info(f"\nFailures ({len(failures)}):")

        for outcome in failures[:show_failures]:
            output.info(f"  - {outcome.case.label}")
            output.info(f"      {outcome.describe_failure()}")

        if len(failures) > show_failures:
            output.info(f"  ... and {len(failures) - show_failures} more")

    output.info()
