from __future__ import annotations

import argparse

from ..config import (
    USER_OPTIONS,
    get_user_setting,
    load_user_settings,
    set_user_setting,
    unset_user_setting,
    user_settings_path,
)
from mcpeanut.output import output


def build_config_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="mcpeanut config",
        description=(
            "Manage mcpeanut's persistent user settings, stored at "
            f"{user_settings_path()}. Only a predefined "
            "set of options can be stored here."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="action",
        required=True,
    )

    set_parser = subparsers.add_parser(
        "set",
        help="Set a persistent option.",
    )
    set_parser.add_argument(
        "key",
        choices=sorted(USER_OPTIONS),
    )
    set_parser.add_argument(
        "value",
    )

    get_parser = subparsers.add_parser(
        "get",
        help="Print a persistent option's value.",
    )
    get_parser.add_argument(
        "key",
        choices=sorted(USER_OPTIONS),
    )

    unset_parser = subparsers.add_parser(
        "unset",
        help="Remove a persistent option.",
    )
    unset_parser.add_argument(
        "key",
        choices=sorted(USER_OPTIONS),
    )

    subparsers.add_parser(
        "list",
        help="List every predefined option, and its value if set.",
    )

    return parser


def run_config_command(argv: list[str]) -> int:
    """Handle `mcpeanut config ...`. Returns the process exit code."""

    parser = build_config_parser()
    args = parser.parse_args(argv)

    if args.action == "set":

        try:
            set_user_setting(args.key, args.value)
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
            return 2

        output.success(
            f"Set '{args.key}' = '{args.value}' in "
            f"{user_settings_path()}"
        )

        return 0

    if args.action == "get":

        value = get_user_setting(args.key)

        if value is None:
            output.info(f"'{args.key}' is not set.")
            return 1

        output.success(value)

        return 0

    if args.action == "unset":

        removed = unset_user_setting(args.key)

        if removed:
            output.success(
                f"Removed '{args.key}' from "
                f"{user_settings_path()}"
            )
        else:
            output.info(f"'{args.key}' was not set.")

        return 0

    if args.action == "list":

        try:
            settings = load_user_settings()
        except RuntimeError as exc:
            output.error(str(exc))
            return 1

        output.info(
            f"Persistent settings "
            f"({user_settings_path()}):"
        )

        for cli_key, option in sorted(
            USER_OPTIONS.items()
        ):

            value = settings.get(option.yaml_key)

            status = value if value is not None else "(not set)"

            output.verbosity(1, f"  {cli_key:<16} {status}")
            output.verbosity(1, f"    {option.description}")

        return 0

    parser.error(f"Unknown action: {args.action!r}")
    return 2
