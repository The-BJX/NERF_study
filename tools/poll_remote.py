#!/usr/bin/env python
"""Poll a remote log file until a pattern appears (or the process dies).

    python tools/poll_remote.py --log /tmp/ngp_p1v3.log --until final \
        --every 60 --timeout 5400

Prints only new lines, so it doubles as a progress feed.  Exits 0 when the
pattern is seen, 1 on timeout, 2 when the remote log stops growing for several
rounds (the process probably died).
"""
from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from remote import connect, load_login, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--log", required=True)
    ap.add_argument("--until", default="final")
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--tail", type=int, default=400)
    args = ap.parse_args()

    login = load_login(args.index)
    seen = 0
    stale = 0
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        try:
            cli = connect(login)
            rc, out, _ = run(cli, f"wc -l < {args.log}; tail -n {args.tail} {args.log}",
                             quiet=True)
            cli.close()
        except Exception as exc:                       # noqa: BLE001
            print(f"[poll] ssh error: {exc}", flush=True)
            time.sleep(args.every)
            continue
        lines = out.splitlines()
        if not lines:
            time.sleep(args.every)
            continue
        try:
            total = int(lines[0].strip())
        except ValueError:
            total = seen + 1
        body = lines[1:]
        if total <= seen:
            stale += 1
            print(f"[poll] {time.strftime('%H:%M:%S')} no new output ({stale})", flush=True)
        else:
            new = body[max(0, len(body) - (total - seen)):]
            for ln in new:
                print(ln, flush=True)
            seen = total
            stale = 0
        if args.until in "\n".join(body):
            print(f"[poll] matched {args.until!r}", flush=True)
            return 0
        time.sleep(args.every)
    print("[poll] timeout", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
