#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Single-screen progress viewer for sharded experiment logs.

`tail -f` makes tqdm logs grow forever because carriage-return progress updates
are stored as plain text. This script redraws one compact dashboard instead.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path


PROGRESS_RE = re.compile(r"(?P<done>\d+)/(?P<total>\d+)")
LAUNCH_RE = re.compile(r"(?P<experiment>.+)_shard_(?P<shard>\d+)_gpu_(?P<gpu>[^.]+)\.log$")


def _clean(line: str) -> str:
    parts = line.replace("\r", "\n").splitlines()
    if not parts:
        return ""
    return parts[-1].strip()


def _last_meaningful_line(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return "waiting for log"
    lines = []
    for line in text.splitlines():
        cleaned = _clean(line)
        if cleaned:
            lines.append(cleaned)
    return lines[-1] if lines else "waiting for progress"


def _progress_from_line(line: str) -> tuple[int | None, int | None, str]:
    match = PROGRESS_RE.search(line)
    if not match:
        return None, None, ""
    done = int(match.group("done"))
    total = int(match.group("total"))
    pct = 100.0 * done / total if total else 0.0
    return done, total, f"{done}/{total} ({pct:5.1f}%)"


def _bar(done: int | None, total: int | None, width: int = 24) -> str:
    if done is None or total in {None, 0}:
        return "[" + "." * width + "]"
    filled = min(width, int(width * done / max(total, 1)))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def _parse_log_name(path: Path) -> tuple[str, str, str]:
    match = LAUNCH_RE.match(path.name)
    if not match:
        return path.stem, "?", "?"
    return match.group("experiment"), match.group("shard"), match.group("gpu")


def _screen(log_root: Path) -> str:
    logs = sorted(log_root.glob("*_shard_*_gpu_*.log"))
    lines = [
        f"Vision-RAG sharded progress | log_root={log_root}",
        time.strftime("updated: %Y-%m-%d %H:%M:%S"),
        "",
    ]
    if not logs:
        lines.append("No shard logs yet.")
        return "\n".join(lines)

    current_experiment = None
    for log in logs:
        experiment, shard, gpu = _parse_log_name(log)
        if experiment != current_experiment:
            current_experiment = experiment
            lines.extend(["", experiment])
        last = _last_meaningful_line(log)
        done, total, progress = _progress_from_line(last)
        status = progress or "loading/done"
        lines.append(f"  shard {shard:>2} | gpu {gpu:>2} | {_bar(done, total)} {status} | {last[-80:]}")
    lines.extend(["", "Ctrl+C to close this viewer. The experiment keeps running."])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", default="logs/mesh_problem_controlled_rag_5gpu")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="Print one dashboard frame and exit. Useful with the shell watch command.")
    args = parser.parse_args()

    log_root = Path(args.log_root)
    if args.once:
        print(_screen(log_root))
        return

    try:
        while True:
            print("\033[2J\033[H" + _screen(log_root), end="", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
