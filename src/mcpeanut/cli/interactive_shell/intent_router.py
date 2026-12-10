"""Lightweight rule-based intent router for natural-language prompts.

Classifies free-form text into one of a small set of intents so the
interactive shell can route a prompt directly to a CLI subcommand
(e.g. ``mcpeanut coding``) instead of falling through to the plain
agent loop. Intentions are intentionally conservative: only prompts
that clearly ask for code work are routed to the coding subcommand,
everything else falls back to the agent.
"""

from __future__ import annotations

import re

_CODING_KEYWORDS = (
    "fix", "implement", "refactor", "rewrite", "debug",
    "write code", "add function", "create class",
    "patch", "edit", "modify code", "coding task",
)

_EVAL_KEYWORDS = (
    "evaluate", "eval", "score model", "benchmark",
    "accuracy", "tool accuracy", "exact match",
)

_CONFIG_KEYWORDS = (
    "config", "configure", "settings", "setup",
    "preferences", "persisted config",
)

_CODING_RE = re.compile(
    r"\b(" + "|".join(_CODING_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
_EVAL_RE = re.compile(
    r"\b(" + "|".join(_EVAL_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
_CONFIG_RE = re.compile(
    r"\b(" + "|".join(_CONFIG_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def classify_intent(prompt: str) -> str | None:
    """Return an intent name for ``prompt``, or ``None`` if no intent matches.

    Intent names are the same as CLI subcommand names: ``coding``,
    ``eval``, ``config``.
    """
    if _CODING_RE.search(prompt):
        return "coding"
    if _EVAL_RE.search(prompt):
        return "eval"
    if _CONFIG_RE.search(prompt):
        return "config"
    return None
