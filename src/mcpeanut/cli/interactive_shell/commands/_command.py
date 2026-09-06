from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .result import CommandResult
from .input import CommandInput
from .registry import COMMAND_REGISTRY
from .parameter import CommandParameter


@dataclass(frozen=True)
class InteractiveCommand:
    name: str
    description: str
    command: Callable[[CommandInput], CommandResult]

    aliases: tuple[str, ...] = ()
    parameters: tuple[CommandParameter, ...] = ()

    def __post_init__(self) -> None:

        for existing in COMMAND_REGISTRY:

            clash = existing.all_names() & self.all_names()

            if clash:
                raise ValueError(
                    f"Command {self.name!r} clashes with already-"
                    f"registered command {existing.name!r} on "
                    f"name/alias(es): {sorted(clash)}."
                )

        COMMAND_REGISTRY.append(self)

    def all_names(self) -> set[str]:
        """Every name this command answers to, exactly as written.

        `name` carries a leading slash ("/quit"); `aliases` do not
        ("exit", "q") — this set is used for clash detection and
        for user-facing suggestions, so it deliberately preserves
        that distinction rather than normalizing it away. Matching
        a typed command name against it is `matches()`'s job, not
        this method's.
        """
        return {self.name, *self.aliases}

    def matches(self, name_or_alias: str) -> bool:
        """Whether `name_or_alias` invokes this command.

        `name` is written with a leading slash but `aliases` are
        not, so a bare comparison against `all_names()` would
        require the caller to know which form each name takes —
        typing "/exit" (the natural way to invoke an alias, given
        every command is invoked with a leading slash) would fail
        to match the alias "exit". Stripping a leading slash from
        both sides before comparing makes the two forms equivalent.
        """
        normalized = {self._normalize(name) for name in self.all_names()}
        return self._normalize(name_or_alias) in normalized

    @staticmethod
    def _normalize(name: str) -> str:
        return name[1:] if name.startswith("/") else name

    def parse(
        self,
        arguments: Sequence[str],
    ) -> dict[str, str]:
        """
        Parse positional arguments according to the command's
        parameter definitions.
        """
        arguments = list(arguments)
        definitions = list(self.parameters)

        if len(arguments) > len(definitions):
            raise ValueError(
                f"{self.name} takes at most "
                f"{len(definitions)} parameter(s); "
                f"{len(arguments)} provided."
            )

        result: dict[str, str] = {}

        for index, parameter in enumerate(definitions):
            if index < len(arguments):
                result[parameter.name] = arguments[index]
                continue

            if parameter.required:
                raise ValueError(
                    f"Missing required parameter "
                    f"<{parameter.name}>."
                )

            if parameter.default is not None:
                result[parameter.name] = parameter.default

        return result

    def usage(self) -> str:
        """Return the command's usage string."""
        parts = [self.name]

        for parameter in self.parameters:
            if parameter.required:
                parts.append(f"<{parameter.name}>")
            else:
                parts.append(f"[{parameter.name}]")

        return " ".join(parts)

    def parameter_help(self) -> list[str]:
        """Return human-readable parameter descriptions."""
        lines = []

        for parameter in self.parameters:
            required = "required" if parameter.required else "optional"

            line = f"<{parameter.name}> ({required})"

            if parameter.description:
                line += f" — {parameter.description}"

            if parameter.default is not None:
                line += f" [default: {parameter.default}]"

            lines.append(line)

        return lines

    def __str__(self):
        return f"{self.name}({self.parameters})"
