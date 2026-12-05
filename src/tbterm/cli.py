import argparse
import math
import sys
from pathlib import Path


def refresh_interval(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("refresh interval must be a positive number of seconds")
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="tbterm", description="View live TensorBoard scalar metrics in your terminal."
    )
    parser.add_argument(
        "--logdir", type=Path, required=True, help="directory containing TensorBoard event files or runs"
    )
    parser.add_argument(
        "--refresh", type=refresh_interval, default=3.0, metavar="SECONDS",
        help="seconds between checks for new data (default: 3)",
    )
    args = parser.parse_args()
    logdir = args.logdir.expanduser().absolute()
    if logdir.exists() and not logdir.is_dir():
        parser.error(f"expected a log directory, got a file: {logdir}")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.exit(2, "tbterm needs an interactive terminal. For a remote command, use ssh -t.\n")

    from .ui import RunViewer

    RunViewer(logdir, args.refresh).run()
    return 0
