"""Repository investigation for coding tasks.

The investigator turns a task's request and requirements into a
compact set of structural findings using the repository indexer's
lexical search. It does not dump repository content: each finding
carries a file path, a symbol (or path), and a short detail, so the
engine (and the model it drives) receives references rather than
raw code.
"""

from __future__ import annotations

import re
import sqlite3
from typing import List

from peanut_repository import RepositoryIndexer
from .models import InvestigationFinding, TaskRequirements


# Words too common to produce useful search terms.
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "up", "about", "into", "over",
    "after", "is", "are", "was", "were", "be", "been", "being", "do",
    "does", "did", "will", "would", "should", "could", "can", "may",
    "might", "must", "shall", "not", "no", "this", "that", "these",
    "those", "it", "its", "as", "if", "then", "than", "so", "such",
    "fix", "add", "remove", "update", "change", "modify", "make",
    "please", "want", "need", "create", "implement",
})


def build_search_terms(requirements: TaskRequirements) -> List[str]:
    """Derive search terms from a task's requirements.

    Prefers explicit file names and the distinct content words of
    the desired outcome, deduplicated while preserving order.
    """

    terms: List[str] = []

    for path in requirements.relevant_files:
        if path not in terms:
            terms.append(path)

    text = requirements.desired_outcome
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
        lowered = raw.lower()
        if lowered in _STOPWORDS:
            continue
        if lowered not in terms:
            terms.append(lowered)

    return terms


def investigate(
    indexer: RepositoryIndexer,
    requirements: TaskRequirements,
    *,
    per_term_limit: int = 3,
    max_findings: int = 50,
) -> List[InvestigationFinding]:
    """Run lexical searches and return structural findings.

    Findings are deduplicated by (file_path, symbol); each search
    result becomes one finding whose symbol is the file's basename
    and whose detail is the matched snippet.
    """

    findings: List[InvestigationFinding] = []
    seen: set[tuple[str, str]] = set()

    for term in build_search_terms(requirements):
        if len(findings) >= max_findings:
            break
        try:
            results = indexer.search(term, limit=per_term_limit)
        except sqlite3.Error:  # pragma: no cover - defensive
            continue

        for result in results:
            symbol = result.path.rsplit("/", 1)[-1]
            key = (result.path, symbol)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                InvestigationFinding(
                    file_path=result.path,
                    symbol=symbol,
                    detail=result.snippet,
                )
            )
            if len(findings) >= max_findings:
                break

    return findings
