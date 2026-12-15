from __future__ import annotations

import json

from mcpeanut.config import OrchestrationConfig
from mcpeanut.orchestration.gatekeeper import Gatekeeper
from mcpeanut.orchestration.models import Plan


def _plan(description: str = "do the thing") -> Plan:
    return Plan.from_raw(
        json.loads(
            json.dumps(
                {"steps": [{"id": "1", "description": description, "depends_on": []}]}
            )
        ),
        max_steps=6,
    )


def test_gatekeeper_uses_configured_threshold():
    config = OrchestrationConfig(gatekeeper_confidence_threshold=0.99)
    gate = Gatekeeper(config)
    assert gate.threshold == 0.99

    proceed, confidence, reason = gate.evaluate_plan(_plan(), "hi")
    assert confidence >= 0.99
    assert proceed is True
    assert "threshold 0.99" in reason


def test_gatekeeper_never_reads_stdin(monkeypatch):
    gate = Gatekeeper(OrchestrationConfig())

    def _fail_input(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("gatekeeper must not prompt for input")

    monkeypatch.setattr("builtins.input", _fail_input)
    assert gate.trigger_replan_loop("low confidence", "do the thing") is True


def test_short_plan_description_scores_below_threshold():
    gate = Gatekeeper(OrchestrationConfig(gatekeeper_confidence_threshold=0.75))
    proceed, confidence, _reason = gate.evaluate_plan(_plan("x"), "hi")
    assert proceed is False
    assert confidence < 0.75
