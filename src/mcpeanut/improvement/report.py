"""Read and summarize structured feedback JSONL."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_feedback(path: str | Path) -> list[dict[str, Any]]:
    """Load feedback records, skipping malformed/truncated lines."""

    feedback_path = Path(path)
    if not feedback_path.exists():
        return []

    try:
        raw = feedback_path.read_text(encoding="utf-8")
    except OSError:
        return []

    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def summarize_feedback(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate records into counts by rating, role, model, and tag."""

    by_rating: Counter[str] = Counter()
    by_role: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    by_tag: Counter[str] = Counter()
    low_rated: list[dict[str, Any]] = []

    for record in records:
        rating = record.get("rating") or {}
        value = rating.get("value") if isinstance(rating, dict) else None
        if isinstance(value, (int, float)):
            by_rating[str(int(value))] += 1
            if value <= 2:
                low_rated.append(record)
        role = str(record.get("role") or "unknown")
        by_role[role] += 1
        model = str(record.get("model") or "unknown")
        by_model[model] += 1
        for tag in rating.get("tags", []) if isinstance(rating, dict) else []:
            by_tag[str(tag)] += 1

    return {
        "total": len(records),
        "by_rating": dict(sorted(by_rating.items())),
        "by_role": dict(sorted(by_role.items())),
        "by_model": dict(sorted(by_model.items())),
        "by_tag": dict(sorted(by_tag.items())),
        "low_rated_count": len(low_rated),
        "low_rated": [
            {
                "prompt": str(record.get("prompt", ""))[:400],
                "answer_preview": str(record.get("answer", ""))[:200],
                "rating": (record.get("rating") or {}).get("value"),
                "role": record.get("role", ""),
                "model": record.get("model", ""),
                "run_id": record.get("run_id", ""),
            }
            for record in low_rated
        ],
    }


def format_feedback_report(summary: dict[str, Any]) -> list[str]:
    """Human-readable lines for a feedback summary."""

    lines = [f"Feedback records: {summary.get('total', 0)}"]
    if summary.get("by_rating"):
        lines.append("By rating:")
        for rating, count in summary["by_rating"].items():
            lines.append(f"  {rating}: {count}")
    if summary.get("by_role"):
        lines.append("By role:")
        for role, count in summary["by_role"].items():
            lines.append(f"  {role}: {count}")
    if summary.get("by_model"):
        lines.append("By model:")
        for model, count in summary["by_model"].items():
            lines.append(f"  {model}: {count}")
    if summary.get("by_tag"):
        lines.append("By tag:")
        for tag, count in summary["by_tag"].items():
            lines.append(f"  {tag}: {count}")

    low = summary.get("low_rated") or []
    if low:
        lines.append(f"Low-rated answers ({summary.get('low_rated_count', 0)}):")
        for item in low[:10]:
            lines.append(
                f"  - [{item.get('rating')}] {item.get('role') or '?'} "
                f"({item.get('model') or '?'}): {item.get('prompt', '')[:120]}"
            )
        if len(low) > 10:
            lines.append(f"  ... and {len(low) - 10} more")
    return lines
