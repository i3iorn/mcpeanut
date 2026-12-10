"""Version management CLI commands.

Usage:
    mcpeanut version save <message> [--files <path>...]
    mcpeanut version list
    mcpeanut version restore <version_id> [--files <path>...]
"""

from __future__ import annotations

import argparse
import sys

from mcpeanut.console.output import output
from mcpeanut.versioning import VersionStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mcpeanut version")
    sub = parser.add_subparsers(dest="command", required=True)

    save_p = sub.add_parser("save", help="Snapshot files as a new version")
    save_p.add_argument("message", help="Description of this version")
    save_p.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Files to snapshot (defaults to all tracked project files)",
    )

    sub.add_parser("list", help="List all versions")

    restore_p = sub.add_parser("restore", help="Restore files from a version")
    restore_p.add_argument("version_id", help="Version id (full or short hash)")
    restore_p.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Files to restore (defaults to all files in the version)",
    )

    return parser


def run(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    store = VersionStore()

    if args.command == "save":
        version_id = store.save_snapshot(
            file_paths=args.files or [],
            message=args.message,
        )
        output.success(f"Saved version {version_id[:12]}")
        return 0

    if args.command == "list":
        snapshots = store.list_snapshots()
        if not snapshots:
            output.info("No versions yet.")
            return 0
        for s in snapshots:
            output.info(
                f"{s['short_id']}  {s['timestamp']}  {s['message']}"
            )
        return 0

    if args.command == "restore":
        store.restore_snapshot(
            version_id=args.version_id,
            file_paths=args.files or None,
        )
        output.success(f"Restored from {args.version_id[:12]}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(run())
