from __future__ import annotations

from mcpeanut.utils import CanBeLogged


class _Loggable(CanBeLogged):

    def __init__(self, name: str) -> None:
        self.name = name

    def a_method(self) -> str:
        return "should never appear in to_log()"


def test_to_log_excludes_methods_not_just_dunder_attributes():
    """The bug this locks in: `callable(attr)` checked the
    attribute NAME string (always False, so nothing was ever
    filtered), not the attribute itself. Every method on the
    instance — including to_log and a_method here — leaked into
    every structured log line."""

    loggable = _Loggable("x")

    _, payload = loggable.to_log()

    fields = payload["extra"]["_loggable"]

    assert fields == {"name": "x"}
    assert "a_method" not in fields
    assert "to_log" not in fields
