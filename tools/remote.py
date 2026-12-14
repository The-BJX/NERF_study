#!/usr/bin/env python
"""Tiny SSH/SFTP helper for the training server.

Credentials live in ``server_data.json`` next to this script and are never
printed.  ``login_command`` is parsed for user / host / port, e.g.::

    ssh -p 2222 root@203.0.113.7

Usage
-----
    python tools/remote.py exec "nvidia-smi -L"
    python tools/remote.py probe
    python tools/remote.py push nerf_lab ~/nerf_lab --exclude runs --exclude __pycache__
    python tools/remote.py pull ~/nerf_lab/runs/3dgs/renders ./renders_remote
    python tools/remote.py wait ~/nerf_lab/runs --marker DONE --timeout 7200
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import shlex
import stat
import sys
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_JSON = os.path.join(ROOT, "server_data.json")


def load_login(index: int | None = None):
    """Read the login entry from server_data.json.

    Two layouts are supported:
      * flat      {"login_command": ..., "login_password": ...}
      * list      {"servers": [{"index": 1, ...}, {"index": 2, ...}]}
    ``--index`` (or the SERVER_INDEX env var) picks the entry in the list form.
    """
    with open(SERVER_JSON, encoding="utf-8") as fh:
        data = json.load(fh)
    if "servers" in data:
        servers = data["servers"]
        want = index
        if want is None:
            want = int(os.environ.get("SERVER_INDEX", "1"))
        entry = next((s for s in servers if int(s.get("index", -1)) == int(want)), None)
        if entry is None:
            raise SystemExit(f"no server with index={want} in {SERVER_JSON}")
    else:
        entry = data
    cmd = entry["login_command"].strip()
    password = entry["login_password"]
    toks = shlex.split(cmd)
    if not toks or toks[0] != "ssh":
        raise SystemExit("login_command must start with 'ssh'")
    port, host, user = 22, None, None
    i = 1
    while i < len(toks):
        t = toks[i]
        if t == "-p":
            port = int(toks[i + 1]); i += 2
        elif t.startswith("-p") and t[2:].isdigit():
            port = int(t[2:]); i += 1
        elif t.startswith("-"):
            i += 1
        elif "@" in t:
            user, host = t.split("@", 1); i += 1
        elif host is None:
            host = t; i += 1
        else:
            i += 1
    if host is None:
        raise SystemExit("could not parse host from login_command")
    user = user or os.environ.get("USERNAME") or "root"
    return dict(host=host, port=port, user=user, password=password)


def connect(login, timeout: int = 20) -> paramiko.SSHClient:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(login["host"], port=login["port"], username=login["user"],
                password=login["password"], timeout=timeout,
                banner_timeout=timeout, auth_timeout=timeout,
                look_for_keys=False, allow_agent=False)
    return cli


def run(cli, cmd, timeout=None, quiet=False):
    stdin, stdout, stderr = cli.exec_command(cmd, timeout=timeout, get_pty=False)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    if not quiet:
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        if err.strip():
            print("[stderr]", err, end="" if err.endswith("\n") else "\n", file=sys.stderr)
    return rc, out, err


# --------------------------------------------------------------------- transfer
def _ignored(name: str, patterns) -> bool:
    for p in patterns:
        if p.startswith("*"):
            if name.endswith(p[1:]):
                return True
        elif name == p:
            return True
    return False


def push(cli, local: str, remote: str, exclude=()):
    sftp = cli.open_sftp()

    def ensure(d):
        parts, cur = d.strip("/").split("/"), ""
        for p in parts:
            cur += "/" + p
            try:
                sftp.stat(cur)
            except IOError:
                try:
                    sftp.mkdir(cur)
                except IOError:
                    pass

    n_files = n_bytes = 0
    if os.path.isdir(local):
        ensure(posixpath.normpath(remote))
        for base, dirs, files in os.walk(local):
            dirs[:] = [d for d in dirs if not _ignored(d, exclude)]
            rel = os.path.relpath(base, local).replace("\\", "/")
            rdir = posixpath.normpath(posixpath.join(remote, rel)) if rel != "." else remote
            ensure(rdir)
            for f in files:
                if _ignored(f, exclude):
                    continue
                lp = os.path.join(base, f)
                rp = posixpath.join(rdir, f)
                sftp.put(lp, rp)
                n_files += 1
                n_bytes += os.path.getsize(lp)
    else:
        ensure(posixpath.dirname(posixpath.normpath(remote)))
        sftp.put(local, remote)
        n_files, n_bytes = 1, os.path.getsize(local)
    sftp.close()
    print(f"[push] {n_files} files, {n_bytes/1e6:.1f} MB -> {remote}")


def pull(cli, remote: str, local: str):
    sftp = cli.open_sftp()
    n = 0
    if stat.S_ISDIR(sftp.stat(remote).st_mode):
        os.makedirs(local, exist_ok=True)
        for entry in sftp.listdir_attr(remote):
            rp = posixpath.join(remote, entry.filename)
            lp = os.path.join(local, entry.filename)
            if stat.S_ISDIR(entry.st_mode):
                n += pull(cli, rp, lp)
            else:
                sftp.get(rp, lp)
                n += 1
    else:
        os.makedirs(os.path.dirname(os.path.abspath(local)) or ".", exist_ok=True)
        sftp.get(remote, local)
        n = 1
    sftp.close()
    print(f"[pull] {n} files -> {local}")
    return n


# -------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, default=None,
                    help="server index in server_data.json (default:  or 1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("exec"); e.add_argument("command"); e.add_argument("--timeout", type=int, default=None)
    f = sub.add_parser("free", help="exec without waiting for the channel")
    f.add_argument("command")
    sub.add_parser("probe")
    p = sub.add_parser("push")
    p.add_argument("local"); p.add_argument("remote")
    p.add_argument("--exclude", action="append", default=[])
    q = sub.add_parser("pull"); q.add_argument("remote"); q.add_argument("local")

    w = sub.add_parser("wait")
    w.add_argument("remote_dir")
    w.add_argument("--marker", default="DONE")
    w.add_argument("--timeout", type=int, default=7200)
    w.add_argument("--every", type=int, default=60)
    w.add_argument("--expect", type=int, default=3)

    args = ap.parse_args(argv)
    login = load_login(args.index)

    if args.cmd == "wait":
        deadline = time.time() + args.timeout
        last = ""
        while time.time() < deadline:
            try:
                cli = connect(login)
                rc, out, _ = run(cli, f"find {args.remote_dir} -maxdepth 2 -name {args.marker} "
                                      f"-printf '%h\\n' 2>/dev/null | sort", quiet=True)
                rc2, stat_out, _ = run(cli, f"tail -n 1 {args.remote_dir}/*/metrics.json "
                                            f"2>/dev/null", quiet=True)
                cli.close()
            except Exception as exc:                     # noqa: BLE001
                print(f"[wait] ssh error: {exc}", flush=True)
                time.sleep(args.every)
                continue
            dirs = [d for d in out.split() if d]
            if stat_out.strip() and stat_out != last:
                last = stat_out
                print(f"[wait] {stat_out.strip()}", flush=True)
            print(f"[wait] {time.strftime('%H:%M:%S')} finished: {dirs}", flush=True)
            if len(dirs) >= args.expect:
                print("[wait] all runs finished", flush=True)
                return 0
            time.sleep(args.every)
        print("[wait] timeout", flush=True)
        return 1

    cli = connect(login)
    try:
        if args.cmd == "free":
            chan = cli.get_transport().open_session()
            chan.exec_command(args.command)
            chan.close()
            print("[free] dispatched")
            return 0
        if args.cmd == "exec":
            rc, _, _ = run(cli, args.command, timeout=args.timeout)
            return rc
        if args.cmd == "probe":
            run(cli, "uname -a; echo ---; nvidia-smi | head -n 12; echo ---; "
                     "python3 -V; echo ---; python3 -c 'import torch;print(torch.__version__, "
                     "torch.version.cuda, torch.cuda.is_available())' 2>&1; echo ---; "
                     "df -h ~ | tail -n 1; echo ---; echo $HOME")
            return 0
        if args.cmd == "push":
            push(cli, args.local, args.remote, args.exclude)
            return 0
        if args.cmd == "pull":
            pull(cli, args.remote, args.local)
            return 0
    finally:
        cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
