"""``mcpeanut logs [--follow]`` — show the daemon/application log.

Usage::
    mcpeanut logs [--follow] [--lines N] [--json]

Prints the structured JSONL log written to ``logs/mcpeanut.jsonl`` (or the
``logging.log_file`` path from mcpeanut.yaml). With ``--follow``, the
command polls the file and prints new lines as they appear, like
``tail -f``.

The log file is written by the running daemon (and any other mcpeanut
process). This command reads it directly — the daemon does not need to be
running for historical lines, though no new lines appear without it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from mcpeanut.console.output import output

DEFAULT_LOG_FILE = Path("logs/mcpeanut.jsonl")


def _resolve_log_file() -> Path:
    try:
        from mcpeanut.config import load_logging_config  # noqa: WPS433

        cfg = load_logging_config()
        if cfg.log_file:
            return Path(cfg.log_file)
    except Exception:
        pass
    return DEFAULT_LOG_FILE


def _read_tail(path: Path, lines: int) -> List[str]:
    """Return the last ``lines`` non-empty lines of ``path``."""
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
    except OSError:
        return []
    if lines and lines > 0:
        all_lines = all_lines[-lines:]
    return [ln.rstrip("\n") for ln in all_lines if ln.strip()]


def _print_lines(lines: List[str], as_json: bool) -> None:
    if as_json:
        parsed = []
        for ln in lines:
            try:
                parsed.append(json.loads(ln))
            except json.JSONDecodeError:
                parsed.append({"raw": ln})
        output.json(parsed)
    else:
        for ln in lines:
            output.info(ln)


def build_log_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut logs",
        description=(
            "Show the mcpeanut application log (JSONL). With --follow, "
            "poll the log file and print new lines as they appear."
        ),
    )
    parser.add_argument(
        "--follow",
        "-f",
        action="store_true",
        default=False,
        help="Follow the log file: print new lines as they are appended.",
    )
    parser.add_argument(
        "--lines",
        "-n",
        type=int,
        default=50,
        help="Number of trailing lines to show on first print (default: 50).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit parsed JSON objects instead of raw text.",
    )
    return parser


def run_log_command(argv: Optional[List[str]] = None) -> int:
    """Handle `mcpeanut logs ...`. Returns the process exit code."""
    parser = build_log_parser()
    args = parser.parse_args(argv)

    log_file = _resolve_log_file()

    if not log_file.exists():
        output.info(f"No log file found at {log_file}.")
        return 0

    if args.follow:
        output.info(f"Following {log_file} (Ctrl-C to stop)...")
        last_size = log_file.stat().st_size
        # Print the tail first so the user has context.
        _print_lines(_read_tail(log_file, args.lines), args.json)
        try:
            while True:
                try:
                    size = log_file.stat().st_size
                except OSError:
                    size = last_size
                if size > last_size:
                    with log_file.open(
                        "r", encoding="utf-8", errors="replace"
                    ) as fh:
                        fh.seek(last_size)
                        new_lines = fh.readlines()
                    last_size = size
                    _print_lines(
                        [ln.rstrip("\n") for ln in new_lines if ln.strip()],
                        args.json,
                    )
                time.sleep(1.0)
        except KeyboardInterrupt:
            output.info("Stopped following.")
            return 0
    else:
        _print_lines(_read_tail(log_file, args.lines), args.json)
        return 0


def main() -> None:
    """Console-script entry point for the logs CLI."""
    sys.exit(run_log_command())


if __name__ == "__main__":
    main()
