from __future__ import annotations

from datetime import datetime

from mcpeanut.evaluation import check_eval_gates
from mcpeanut.evaluation.runner import CaseOutcome, EvalReport
from mcpeanut.evaluation.dataset import EvalCase
from mcpeanut.feedback import FileFeedbackSink, FeedbackRecord, Rating
from mcpeanut.improvement import (
    ExperimentStore,
    LessonStore,
    format_feedback_report,
    load_feedback,
    summarize_feedback,
    top_lessons,
)
from mcpeanut.improvement.experiments import load_experiments, compare_eval_reports


def _report(tool_accuracy: float, exact: float) -> EvalReport:
    def case(label):
        return EvalCase(
            prompt="p",
            tools=(),
            expected_tool="t",
            expected_arguments={},
            step=label,
        )

    outcomes = []
    # Build a report with the desired ratios using 4 synthetic outcomes.
    tool_count = round(tool_accuracy * 4)
    exact_count = round(exact * 4)
    for i in range(tool_count):
        outcomes.append(
            CaseOutcome(
                case=case(f"c{i}"),
                predicted_tool="t",
                predicted_arguments={} if i < exact_count else {"wrong": 1},
            )
        )
    for i in range(tool_count, 4):
        outcomes.append(
            CaseOutcome(
                case=case(f"c{i}"),
                predicted_tool="other",
                predicted_arguments={},
            )
        )
    return EvalReport(model="m", outcomes=tuple(outcomes))


def test_lesson_store_records_and_ranks_repeats(tmp_path):
    store = LessonStore(tmp_path / "lessons.jsonl")
    store.record("bad arguments", "Step s1: bad arguments", source="matcher")
    store.record("bad arguments", "Step s2: bad arguments", source="matcher")
    store.record("unknown tool", "Step s3: unknown tool", source="matcher")

    top = top_lessons(tmp_path / "lessons.jsonl", limit=1)
    assert top == [("bad arguments", "Step s2: bad arguments", 2)]


def test_feedback_summary_aggregates_low_rated_items(tmp_path):
    sink = FileFeedbackSink(tmp_path / "feedback.log")
    sink.submit(
        FeedbackRecord(
            prompt="fix it",
            answer="bad answer",
            rating=Rating(value=1, tags=["#incorrect"], context="wrong"),
            timestamp=datetime(2026, 1, 1),
            model="m",
            run_id="r1",
            role="orchestrator",
            provider="ollama",
            outcome="success",
            source="orchestrator",
        )
    )
    sink.submit(
        FeedbackRecord(
            prompt="ok",
            answer="good",
            rating=Rating(value=5, tags=["#correct"], context=None),
            timestamp=datetime(2026, 1, 1),
            model="m",
            role="plain_agent",
        )
    )

    records = load_feedback(tmp_path / "feedback.log")
    assert records[0]["run_id"] == "r1"
    summary = summarize_feedback(records)
    assert summary["total"] == 2
    assert summary["by_rating"] == {"1": 1, "5": 1}
    assert summary["by_role"]["orchestrator"] == 1
    assert summary["low_rated_count"] == 1
    assert summary["low_rated"][0]["prompt"] == "fix it"
    assert any("Low-rated" in line for line in format_feedback_report(summary))


def test_compare_eval_reports_and_experiment_store(tmp_path):
    accepted, failures, deltas = compare_eval_reports(
        {"tool_accuracy": 0.8, "exact_match_accuracy": 0.6},
        {"tool_accuracy": 0.82, "exact_match_accuracy": 0.6},
    )
    assert accepted is True
    assert failures == []
    assert deltas["tool_accuracy"] == 0.02

    accepted, failures, _deltas = compare_eval_reports(
        {"tool_accuracy": 0.8, "exact_match_accuracy": 0.6},
        {"tool_accuracy": 0.7, "exact_match_accuracy": 0.6},
        max_drop=0.05,
    )
    assert accepted is False
    assert any("tool_accuracy" in f for f in failures)

    store = ExperimentStore(tmp_path / "experiments.jsonl")
    store.record(
        "prompt v2",
        baseline={"tool_accuracy": 0.8},
        candidate={"tool_accuracy": 0.7},
        max_drop=0.05,
        accepted=False,
        failures=failures,
    )
    entries = load_experiments(tmp_path / "experiments.jsonl")
    assert len(entries) == 1
    assert entries[0]["accepted"] is False


def test_eval_gates_thresholds_and_baseline():
    report = _report(0.75, 0.5)
    assert check_eval_gates(report, min_tool_accuracy=0.9)
    assert check_eval_gates(report, min_exact_match=0.9)
    assert check_eval_gates(report, min_tool_accuracy=0.5) == []
    assert check_eval_gates(
        report,
        baseline={"tool_accuracy": 0.9, "exact_match_accuracy": 0.5},
    )
    assert check_eval_gates(
        report,
        baseline={"tool_accuracy": 0.8, "exact_match_accuracy": 0.5},
        baseline_max_drop=0.1,
    ) == []
