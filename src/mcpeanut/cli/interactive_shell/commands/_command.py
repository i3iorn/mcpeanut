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
        return {self.name, *self.aliases}

    def matches(self, name_or_alias: str) -> bool:
        return name_or_alias in self.all_names()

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
