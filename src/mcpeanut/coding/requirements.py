"""Requirements extraction for coding tasks.

Converts a free-form user request into a structured ``TaskRequirements``
object. The extraction is deterministic and best-effort: it parses the
request text for explicit constraints, acceptance criteria, file
references, exclusions, and risks, falling back to empty lists rather
than guessing at intent.

When requirements are ambiguous in a way that could materially change
the implementation, the engine should ask the user before proceeding.
"""

from __future__ import annotations

import re
from typing import List

from .models import TaskRequirements


def extract_requirements(request: str) -> TaskRequirements:
    """Parse a user request into structured TaskRequirements.

    The parser looks for explicit patterns:

    * desired_outcome — the request text itself
    * scope — sections introduced by ``scope:``, ``in scope:``,
      or ``scope of work:``
    * constraints — bullet items beginning with ``must``,
      ``must not``, ``should``, ``should not``, ``only``,
      ``never``
    * acceptance_criteria — bullet items beginning with
      ``accept``, ``verify``, ``confirm``, ``ensure``
    * relevant_files — file paths mentioned in the request
    * exclusions — items beginning with ``do not``, ``exclude``,
      ``ignore``
    * risks — items beginning with ``risk``, ``caution``,
      ``warning``

    Nothing is required: missing fields are empty lists.
    """

    lines = [line.strip() for line in request.splitlines() if line.strip()]

    desired_outcome = request.strip()
    scope = ""
    constraints: List[str] = []
    acceptance_criteria: List[str] = []
    relevant_files: List[str] = []
    exclusions: List[str] = []
    risks: List[str] = []

    for line in lines:
        lower = line.lower()

        # Scope declarations
        if lower.startswith(("scope:", "in scope:", "scope of work:")):
            scope = line.split(":", 1)[1].strip()
            continue

        # Constraints
        if lower.startswith(
            ("must ", "must not ", "should ", "should not ", "only ", "never ")
        ):
            constraints.append(line)
            continue

        # Acceptance criteria
        if lower.startswith(("accept ", "verify ", "confirm ", "ensure ")):
            acceptance_criteria.append(line)
            continue

        # Exclusions
        if lower.startswith(("do not ", "exclude ", "ignore ")):
            exclusions.append(line)
            continue

        # Risks
        if lower.startswith(("risk", "caution", "warning")):
            risks.append(line)
            continue

    # Extract explicit file paths from the request text.
    file_tokens = re.findall(r"\b[A-Za-z0-9_.\-/]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|h|cpp|hpp|cs|rb|php|sh|sql|html|css|json|md|yaml|yml|toml|xml)\b", request)
    relevant_files.extend(file_tokens)

    return TaskRequirements(
        desired_outcome=desired_outcome,
        scope=scope,
        constraints=constraints,
        acceptance_criteria=acceptance_criteria,
        relevant_files=relevant_files,
        exclusions=exclusions,
        risks=risks,
    )
