"""Launch one detached, logged GPU command at a time on the Ubuntu host."""
import argparse
import datetime as dt
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path


def write_status(run, state, **details):
    record = {"state": state, "utc": dt.datetime.now(dt.timezone.utc).isoformat(), **details}
    temp = run / f"state-{os.getpid()}.tmp"
    temp.write_text(json.dumps(record) + "\n")
    temp.replace(run / "state.json")


def identity(pid):
    # /proc start ticks and boot ID distinguish recycled PIDs and host restarts.
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return [Path("/proc/sys/kernel/random/boot_id").read_text().strip(), stat[19]]


def execute(run):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        spec = json.loads((run/"job.json").read_text())
        with (run.parent/"gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            write_status(run, "running")
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free,driver_version", "--format=csv"], check=True)
            rc = subprocess.run(spec["command"], cwd=spec["cwd"], check=False).returncode
            write_status(run, "succeeded" if rc == 0 else "failed", exit_code=rc)
            return rc
    except SystemExit:
        write_status(run, "cancelled", exit_code=143)
        return 143
    except Exception:
        write_status(run, "failed", exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "status", "cancel", "_execute"])
    parser.add_argument("root", type=Path, help="native project root")
    parser.add_argument("name")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", args.name):
        parser.error("invalid job name")
    root = args.root.resolve(strict=True)
    run = root / "runs" / "gpu" / args.name
    if args.action == "_execute":
        return execute(run)
    if args.action == "start":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("provide the executable and its arguments")
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
            parser.error("commit the source tree before launching")
        run.mkdir(parents=True)
        (run/"job.json").write_text(json.dumps({"command": command, "cwd": os.getcwd(), "git_sha": sha}, indent=2))
        write_status(run, "queued")
        with (run/"job.log").open("wb") as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_execute", str(root), args.name],
                                    start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        (run/"pid.json").write_text(json.dumps([proc.pid, identity(proc.pid)]))
    state = json.loads((run/"state.json").read_text())
    if state["state"] in ("queued", "running"):
        pid, token = json.loads((run/"pid.json").read_text())
        try:
            alive = os.getpgid(pid) == pid and identity(pid) == token
        except (ProcessLookupError, FileNotFoundError):
            alive = False
        if not alive:
            state = json.loads((run/"state.json").read_text())
            if state["state"] in ("queued", "running"):
                state = {"state": "interrupted", "last_record": state}
        elif args.action == "cancel":
            os.killpg(pid, signal.SIGTERM)
            state = {"state": "cancellation_requested"}
    print(json.dumps(state))
    return 0


if __name__ == "__main__":
    sys.exit(main())
