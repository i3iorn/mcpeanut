"""Scoped, bounded failure-lesson memory for the context self-improvement loop.

Failures recorded during orchestration are appended as JSONL with
provenance fields (role, tool/schema scope, run/provider/model, timestamp).
The planner retrieves only lessons relevant to the current role and tool
schemas, deduplicates them, expires stale entries, and injects a
character-bounded block into its system prompt.

Legacy lesson rows (signature/detail/source/timestamp only) remain
readable; they are treated as unscoped and participate in retrieval unless
schema/role filters exclude them.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

LESSON_SCHEMA_VERSION = 2
DEFAULT_DETAIL_LIMIT = 240


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class LessonStore:
    """Append-only JSONL store of failure lessons with scope provenance."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(
        self,
        signature: str,
        detail: str,
        *,
        source: str = "",
        role: str = "",
        tool_name: str = "",
        tool_schema_hash: str = "",
        tools_fingerprint: str = "",
        run_id: str = "",
        provider: str = "",
        model: str = "",
        error_type: str = "",
    ) -> None:
        signature = " ".join(str(signature).split())
        detail = " ".join(str(detail).split())
        if not signature or not detail:
            return
        entry = {
            "schema_version": LESSON_SCHEMA_VERSION,
            "signature": signature[:300],
            "detail": detail[:1000],
            "source": str(source)[:120],
            "role": str(role)[:80],
            "tool_name": str(tool_name)[:200],
            "tool_schema_hash": str(tool_schema_hash)[:128],
            "tools_fingerprint": str(tools_fingerprint)[:128],
            "run_id": str(run_id)[:128],
            "provider": str(provider)[:120],
            "model": str(model)[:200],
            "error_type": str(error_type)[:120],
            "timestamp": _utc_now().isoformat(),
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_lessons(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Read lesson entries oldest-to-newest; malformed lines are skipped."""

    lesson_path = Path(path)
    if not lesson_path.exists():
        return []

    try:
        raw = lesson_path.read_text(encoding="utf-8")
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
        if isinstance(entry, dict) and entry.get("signature"):
            entries.append(entry)

    if limit is not None and limit > 0:
        entries = entries[-limit:]
    return entries


def _entry_in_scope(
    entry: dict[str, Any],
    *,
    role: str | None,
    tool_name: str | None,
    tool_schemas: dict[str, str] | None,
    tools_fingerprint: str | None,
) -> bool:
    entry_role = str(entry.get("role", "") or "")
    if role and entry_role and entry_role != role:
        return False

    entry_tool = str(entry.get("tool_name", "") or "")
    entry_schema = str(entry.get("tool_schema_hash", "") or "")
    entry_fingerprint = str(entry.get("tools_fingerprint", "") or "")

    if tool_name and entry_tool and entry_tool != tool_name:
        return False

    if tool_schemas is not None:
        if entry_tool and entry_schema:
            if tool_schemas.get(entry_tool) != entry_schema:
                return False
        elif entry_tool:
            # Scoped to a tool but no schema hash (legacy/synthetic lesson):
            # keep it only while that tool still exists in the current catalog.
            if entry_tool not in tool_schemas:
                return False
        elif entry_fingerprint and tools_fingerprint:
            if entry_fingerprint != tools_fingerprint:
                return False

    return True


def _entry_timestamp(entry: dict[str, Any]) -> datetime | None:
    return _parse_timestamp(entry.get("timestamp"))


def retrieve_lessons(
    path: str | Path,
    *,
    role: str | None = None,
    tool_name: str | None = None,
    tool_schemas: dict[str, str] | None = None,
    tools_fingerprint: str | None = None,
    limit: int = 5,
    max_age_days: float | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Return deduplicated, scoped, unexpired lessons ranked by frequency.

    Each result is a dict with signature, detail (latest), count, scope
    fields, source, timestamp, provider, and model. Sorting is descending
    occurrence count, then newest timestamp, then signature.
    """

    if limit <= 0:
        return []

    entries = load_lessons(path)
    if not entries:
        return []

    current_time = now or _utc_now()
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    cutoff = None
    if max_age_days is not None and max_age_days > 0:
        cutoff = current_time - timedelta(days=max_age_days)

    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for entry in entries:
        if not _entry_in_scope(
            entry,
            role=role,
            tool_name=tool_name,
            tool_schemas=tool_schemas,
            tools_fingerprint=tools_fingerprint,
        ):
            continue

        timestamp = _entry_timestamp(entry)
        if cutoff is not None:
            if timestamp is None or timestamp < cutoff:
                continue

        signature = " ".join(str(entry.get("signature", "")).split())
        if not signature:
            continue

        key = (
            signature,
            str(entry.get("role", "") or ""),
            str(entry.get("tool_name", "") or ""),
            str(entry.get("tool_schema_hash", "") or ""),
        )
        latest_ts = timestamp
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = {
                "signature": signature,
                "detail": str(entry.get("detail", "")),
                "count": 1,
                "role": str(entry.get("role", "") or ""),
                "tool_name": str(entry.get("tool_name", "") or ""),
                "tool_schema_hash": str(entry.get("tool_schema_hash", "") or ""),
                "tools_fingerprint": str(
                    entry.get("tools_fingerprint", "") or ""
                ),
                "source": str(entry.get("source", "") or ""),
                "timestamp": str(entry.get("timestamp", "") or ""),
                "provider": str(entry.get("provider", "") or ""),
                "model": str(entry.get("model", "") or ""),
                "error_type": str(entry.get("error_type", "") or ""),
                "_latest_ts": latest_ts,
            }
            continue

        existing["count"] += 1
        existing_ts = existing.get("_latest_ts")
        if latest_ts is not None and (
            existing_ts is None or latest_ts >= existing_ts
        ):
            existing["_latest_ts"] = latest_ts
            existing["detail"] = str(entry.get("detail", ""))
            existing["source"] = str(entry.get("source", "") or "")
            existing["timestamp"] = str(entry.get("timestamp", "") or "")
            existing["provider"] = str(entry.get("provider", "") or "")
            existing["model"] = str(entry.get("model", "") or "")
            existing["error_type"] = str(entry.get("error_type", "") or "")
            existing["tools_fingerprint"] = str(
                entry.get("tools_fingerprint", "") or ""
            )

    ordered = sorted(
        grouped.values(),
        key=lambda item: (
            -int(item["count"]),
            -(
                item["_latest_ts"].timestamp()
                if item.get("_latest_ts") is not None
                else float("-inf")
            ),
            item["signature"],
            item["tool_name"],
            item["tool_schema_hash"],
        ),
    )

    results: list[dict[str, Any]] = []
    for item in ordered[:limit]:
        clean = {k: v for k, v in item.items() if not k.startswith("_")}
        results.append(clean)
    return results


def format_lessons_for_prompt(
    lessons: Iterable[dict[str, Any]],
    *,
    max_chars: int | None = 1200,
    detail_clip: int = DEFAULT_DETAIL_LIMIT,
) -> str:
    """Format lessons for prompt injection within a character budget."""

    lines: list[str] = []
    used = 0
    for lesson in lessons:
        scope_parts: list[str] = []
        role = str(lesson.get("role", "") or "")
        tool_name = str(lesson.get("tool_name", "") or "")
        schema_hash = str(lesson.get("tool_schema_hash", "") or "")
        if role:
            scope_parts.append(f"role={role}")
        if tool_name:
            scope_parts.append(f"tool={tool_name}")
        if schema_hash:
            scope_parts.append(f"schema={schema_hash[:8]}")

        detail = " ".join(str(lesson.get("detail", "")).split())
        if len(detail) > detail_clip:
            detail = detail[: max(0, detail_clip - 1)].rstrip() + "…"
        signature = lesson.get("signature", "")
        count = lesson.get("count", 1)
        scope = f" [{' '.join(scope_parts)}]" if scope_parts else ""
        line = f"- {signature}{scope} (x{count}): {detail}"

        if max_chars is not None and max_chars > 0:
            separator = 1 if lines else 0
            remaining = max_chars - used - separator
            if remaining <= 0:
                break
            if len(line) > remaining:
                if remaining < 40:
                    break
                line = line[: remaining - 1].rstrip() + "…"
        lines.append(line)
        used += len(line) + (1 if len(lines) > 1 else 0)

    return "\n".join(lines)


def top_lessons(
    path: str | Path, *, limit: int = 5
) -> list[tuple[str, str, int]]:
    """Legacy helper: most frequent signatures as (sig, detail, count).

    Kept for callers/tests that predate scoped retrieval; planner prompt
    injection uses :func:`retrieve_lessons` + :func:`format_lessons_for_prompt`.
    """

    entries = load_lessons(path)
    if not entries:
        return []

    counts = Counter(entry["signature"] for entry in entries)
    latest_detail: dict[str, str] = {}
    for entry in entries:
        latest_detail[entry["signature"]] = str(entry.get("detail", ""))
    ordered = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [
        (signature, latest_detail.get(signature, ""), count)
        for signature, count in ordered[: max(1, limit)]
    ]
