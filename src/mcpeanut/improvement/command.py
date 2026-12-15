"""`mcpeanut improve ...` — offline learning-loop utility.

Subcommands:
  report                 summarize structured feedback (feedback.log)
  compare BASELINE CAND  gate a candidate eval report against a baseline
  lessons                show cross-task failure lessons
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcpeanut.console.output import output
from .experiments import (
    ExperimentStore,
    compare_eval_reports,
    load_experiments,
)
from .lessons import format_lessons_for_prompt, retrieve_lessons
from .report import format_feedback_report, load_feedback, summarize_feedback


def _load_json_object(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path!r}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path!r} must contain a JSON object")
    return data


def build_improve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut improve",
        description="Inspect feedback/lessons and gate candidate changes.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    report = sub.add_parser("report", help="Summarize feedback records.")
    report.add_argument(
        "--feedback",
        default="feedback.log",
        help="Path to the feedback JSONL file (default: feedback.log).",
    )
    report.add_argument("--json", action="store_true", dest="as_json")

    compare = sub.add_parser(
        "compare", help="Compare a candidate eval JSON against a baseline."
    )
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument(
        "--max-drop",
        type=float,
        default=0.0,
        help="Allowed accuracy drop before rejecting the candidate.",
    )
    compare.add_argument(
        "--record",
        default=None,
        metavar="FILE",
        help="Append the experiment verdict to this JSONL file.",
    )
    compare.add_argument("--name", default="")
    compare.add_argument("--json", action="store_true", dest="as_json")

    lessons = sub.add_parser("lessons", help="Show recorded failure lessons.")
    lessons.add_argument(
        "--path",
        default="logs/lessons.jsonl",
        help="Path to lessons JSONL (default: logs/lessons.jsonl).",
    )
    lessons.add_argument("--limit", type=int, default=20)
    lessons.add_argument(
        "--role",
        default=None,
        help="Only show lessons scoped to this role (e.g. planner).",
    )
    lessons.add_argument(
        "--tool",
        default=None,
        help="Only show lessons scoped to this tool (or unscoped legacy ones).",
    )
    lessons.add_argument(
        "--max-age-days",
        type=float,
        default=None,
        help="Ignore lessons older than this many days.",
    )
    lessons.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Clip/shape displayed lesson text to this character budget.",
    )
    lessons.add_argument("--json", action="store_true", dest="as_json")

    experiments = sub.add_parser(
        "experiments", help="Show recorded experiment verdicts."
    )
    experiments.add_argument(
        "--path",
        default="logs/experiments.jsonl",
        help="Path to experiments JSONL.",
    )
    experiments.add_argument("--limit", type=int, default=20)
    experiments.add_argument("--json", action="store_true", dest="as_json")

    return parser


def run_improve_command(argv: list[str]) -> int:
    parser = build_improve_parser()
    args = parser.parse_args(argv)

    if args.action == "report":
        summary = summarize_feedback(load_feedback(args.feedback))
        if args.as_json:
            output.json(summary)
        else:
            for line in format_feedback_report(summary):
                output.info(line)
        return 0

    if args.action == "compare":
        try:
            baseline = _load_json_object(args.baseline)
            candidate = _load_json_object(args.candidate)
        except ValueError as exc:
            parser.error(str(exc))
        accepted, failures, deltas = compare_eval_reports(
            baseline, candidate, max_drop=args.max_drop
        )
        entry = None
        if args.record:
            entry = ExperimentStore(args.record).record(
                args.name or f"{Path(args.baseline).name} -> {Path(args.candidate).name}",
                baseline=baseline,
                candidate=candidate,
                max_drop=args.max_drop,
                accepted=accepted,
                failures=failures,
                details={"deltas": deltas},
            )
        if args.as_json:
            output.json(
                {
                    "accepted": accepted,
                    "failures": failures,
                    "deltas": deltas,
                    "recorded": entry is not None,
                }
            )
        else:
            if accepted:
                output.success(
                    "Candidate accepted"
                    + (f" (deltas: {deltas})" if deltas else "")
                )
            else:
                for failure in failures:
                    output.error(f"Candidate rejected: {failure}")
        return 0 if accepted else 1

    if args.action == "lessons":
        entries = retrieve_lessons(
            args.path,
            role=args.role,
            tool_name=args.tool,
            limit=args.limit,
            max_age_days=args.max_age_days,
        )
        if args.as_json:
            output.json({"lessons": entries})
        elif not entries:
            output.info(f"No lessons recorded at {args.path}.")
        else:
            text = format_lessons_for_prompt(
                entries, max_chars=args.max_chars
            )
            for line in text.splitlines():
                output.info(line)
        return 0

    if args.action == "experiments":
        entries = load_experiments(args.path)[-args.limit:]
        if args.as_json:
            output.json({"experiments": entries})
        elif not entries:
            output.info(f"No experiments recorded at {args.path}.")
        else:
            for entry in entries:
                verdict = "ACCEPTED" if entry.get("accepted") else "REJECTED"
                output.info(
                    f"- [{verdict}] {entry.get('name', '')} "
                    f"({entry.get('timestamp', '')})"
                )
        return 0

    return 2
