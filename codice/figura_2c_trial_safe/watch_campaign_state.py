"""Append live campaign-state changes to a readable log file."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--stdout", required=True, type=Path)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--heartbeat-seconds", type=float, default=120.0)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    if args.poll_seconds <= 0 or args.heartbeat_seconds <= 0:
        parser.error("poll and heartbeat intervals must be positive")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    last_written = 0.0
    stdout_offset = 0
    if args.reset:
        args.log.write_text(
            "LOG LIVE FIGURA 1E / EXT4 — stato campagna e aggiornamenti della loss\n"
            f"Fonte stati: {args.state}\nFonte fit/loss: {args.stdout}\n\n",
            encoding="utf-8",
        )
    while True:
        try:
            with args.stdout.open("r", encoding="utf-8", errors="replace") as stream:
                stream.seek(stdout_offset)
                lines = stream.readlines()
                stdout_offset = stream.tell()
            if lines:
                with args.log.open("a", encoding="utf-8", newline="\n") as stream:
                    for raw in lines:
                        line = raw.rstrip("\r\n")
                        if line:
                            stream.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')}  {line}\n")
                    stream.flush()
        except OSError:
            pass
        try:
            state = json.loads(args.state.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            time.sleep(args.poll_seconds)
            continue
        snapshot = json.dumps(state, sort_keys=True, ensure_ascii=False)
        now = time.monotonic()
        terminal = state.get("status") in {"complete", "failed", "partial", "preflight_complete"}
        if snapshot != previous or now - last_written >= args.heartbeat_seconds:
            current = state.get("current")
            current_text = "nessun fit attivo" if not current else ", ".join(
                f"{key}={value}" for key, value in current.items()
            )
            line = (
                f"{datetime.now().astimezone().isoformat(timespec='seconds')}  "
                f"CAMPAGNA status={state.get('status')} "
                f"fit_completati={state.get('completed')}/{state.get('total')} "
                f"riutilizzati={state.get('reused', 0)} "
                f"fit_corrente: {current_text}"
            )
            with args.log.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
                stream.flush()
            previous, last_written = snapshot, now
        if terminal:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
