"""`mcpeanut finetune ...` — dataset export and synthetic data generation.

Subcommands:
  export     Build SFT train/eval sets and preference pairs from captured runs
  synthesize Generate schema-valid synthetic examples with controlled failures
"""

from __future__ import annotations

import argparse

from mcpeanut.console.output import output
from mcpeanut.finetune import export_dataset, generate_synthetic_dataset


def build_finetune_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut finetune",
        description=(
            "Prepare datasets for fine-tuning a tool matcher from "
            "--training-examples captures."
        ),
    )
    sub = parser.add_subparsers(dest="action", required=True)

    export = sub.add_parser(
        "export",
        help=(
            "Export verified SFT train/eval rows, preference pairs, and a "
            "coverage summary."
        ),
    )
    export.add_argument(
        "input",
        help="Captured JSONL file written by --training-examples.",
    )
    export.add_argument(
        "--out",
        default="datasets/tool_matcher",
        metavar="DIR",
        help="Output directory (default: datasets/tool_matcher).",
    )
    export.add_argument(
        "--outcomes",
        default=None,
        metavar="FILE",
        help=(
            "Run-outcome sidecar JSONL (default: <input>.outcomes.jsonl)."
        ),
    )
    export.add_argument(
        "--exclude-eval",
        action="append",
        default=[],
        metavar="FILE",
        help=(
            "Frozen eval JSONL file whose rows must never appear in "
            "training; may be repeated."
        ),
    )
    export.add_argument(
        "--eval-fraction",
        type=float,
        default=0.1,
        help="Fraction of run/session/time groups held out for eval (default 0.1).",
    )
    export.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic split/dedupe seed (default 0).",
    )
    export.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.92,
        help="Jaccard threshold for removing near-duplicate prompts/calls (default 0.92).",
    )
    export.add_argument(
        "--allow-unverified",
        action="store_true",
        help=(
            "Allow legacy/missing-outcome rows marked verified to enter SFT; "
            "task outcomes explicitly failed are still excluded."
        ),
    )
    export.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the summary as JSON.",
    )

    synthesize = sub.add_parser(
        "synthesize",
        help=(
            "Generate schema-valid tool-call examples and controlled failures "
            "from captured tools/prompts."
        ),
    )
    synthesize.add_argument(
        "input",
        help="Captured/SFT JSONL to seed tool catalogs and prompt context.",
    )
    synthesize.add_argument(
        "--out",
        default="synthetic_tool_calls.jsonl",
        metavar="FILE",
        help="Output synthetic JSONL (default: synthetic_tool_calls.jsonl).",
    )
    synthesize.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of base synthetic tasks (each also yields controlled failures).",
    )
    synthesize.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic generator seed (default 0).",
    )
    synthesize.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the summary as JSON.",
    )

    return parser


def _print_export_summary(summary: dict) -> None:
    output.success(
        f"Exported {summary['sft_total']} SFT example(s): "
        f"{summary['sft_train']} train, {summary['sft_eval']} eval -> "
        f"{summary['out_dir']}"
    )
    output.info(
        f"Preference pairs: {summary['preference_pairs']} "
        f"(groups with chosen: {summary['preference_groups_with_chosen']}, "
        f"without: {summary['preference_groups_without_chosen']})"
    )
    if summary.get("tools"):
        coverage = ", ".join(
            f"{name}={count}"
            for name, count in sorted(summary["tools"].items())
        )
        output.info(f"Tool coverage (SFT positives): {coverage}")
    if summary.get("skipped"):
        reasons = ", ".join(
            f"{reason}={count}"
            for reason, count in sorted(summary["skipped"].items())
        )
        output.info(f"Skipped: {reasons}")
    output.info(
        "Duplicates removed: "
        f"{summary['duplicates_removed']['total']} "
        f"(exact={summary['duplicates_removed']['exact']}, "
        f"near={summary['duplicates_removed']['near']}); "
        f"frozen-eval excluded: {summary['excluded_frozen_eval']}"
    )


def run_finetune_command(argv: list[str]) -> int:
    parser = build_finetune_parser()
    args = parser.parse_args(argv)

    if args.action == "export":
        try:
            summary = export_dataset(
                args.input,
                args.out,
                exclude_eval_paths=args.exclude_eval,
                outcomes_path=args.outcomes,
                eval_fraction=args.eval_fraction,
                seed=args.seed,
                near_dup_threshold=args.near_dup_threshold,
                allow_unverified=args.allow_unverified,
            )
        except ValueError as exc:
            output.error(str(exc))
            return 1
        if args.as_json:
            output.json(summary)
        else:
            _print_export_summary(summary)
        return 0

    if args.action == "synthesize":
        try:
            summary = generate_synthetic_dataset(
                args.input,
                args.out,
                count=args.count,
                seed=args.seed,
            )
        except ValueError as exc:
            output.error(str(exc))
            return 1
        if args.as_json:
            output.json(summary)
        else:
            output.success(
                f"Wrote {summary['output_records']} synthetic record(s) -> "
                f"{summary['out']}"
            )
            output.info(
                "Kinds: "
                + ", ".join(
                    f"{kind}={count}"
                    for kind, count in sorted(summary["by_kind"].items())
                )
            )
        return 0

    return 2
