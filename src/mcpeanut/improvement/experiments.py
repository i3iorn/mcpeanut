"""Experiment records for the improvement loop.

A candidate change (prompt, config, model, fine-tune) is recorded with
its baseline and candidate eval metrics plus the gate verdict. This is
the audit trail a promotion step can read and a failed candidate can be
compared against later.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


class ExperimentStore:
    """Append-only JSONL store of evaluation experiments."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(
        self,
        name: str,
        *,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        max_drop: float,
        accepted: bool,
        failures: list[str],
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "accepted": bool(accepted),
            "max_drop": float(max_drop),
            "baseline": baseline,
            "candidate": candidate,
            "failures": list(failures),
            "details": details or {},
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def compare_eval_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_drop: float = 0.0,
) -> tuple[bool, list[str], dict[str, float]]:
    """Compare two eval JSON reports on the two accuracy metrics.

    Returns ``(accepted, failures, deltas)``; a candidate is rejected
    when any metric falls more than ``max_drop`` below baseline.
    """

    failures: list[str] = []
    deltas: dict[str, float] = {}

    for metric in ("tool_accuracy", "exact_match_accuracy"):
        if metric not in baseline or metric not in candidate:
            continue
        try:
            base_value = float(baseline[metric])
            cand_value = float(candidate[metric])
        except (TypeError, ValueError):
            failures.append(f"{metric}: non-numeric metric")
            continue
        delta = round(cand_value - base_value, 6)
        deltas[metric] = delta
        if cand_value + max_drop + 1e-12 < base_value:
            failures.append(
                f"{metric} regressed from {base_value:.4f} to "
                f"{cand_value:.4f} (allowed drop {max_drop:.4f})"
            )

    if not deltas:
        failures.append(
            "no comparable metrics (tool_accuracy / exact_match_accuracy) found"
        )

    return not failures, failures, deltas


def load_experiments(path: str | Path) -> list[dict[str, Any]]:
    experiment_path = Path(path)
    if not experiment_path.exists():
        return []
    try:
        raw = experiment_path.read_text(encoding="utf-8")
    except OSError:
        return []

    entries: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries
