"""Acquire or release the current VoC Panfeng lease after the Notion handoff."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

INSTANCE = 62009981
PROJECT = "VoC"
OWNER = "01a1ff77-d781-7e13-8b55-1fc14a4e5fab"
JOB = "numeric-preflight"
ROOT = Path("/workspace")
LEASE = ROOT / "SHARED_GPU_LEASE.json"
WORK = ROOT / "voc"


def require_idle():
    query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                           capture_output=True, text=True, check=True)
    if query.stdout.strip():
        raise ValueError("CUDA processes still hold the instance")


def stage(lease):
    fd, temp = tempfile.mkstemp(prefix=".voc-lease-", dir=ROOT)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        json.dump(lease, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    return Path(temp)


def checked(token):
    lease = json.loads(LEASE.read_text())
    if (lease.get("lease_id"), lease.get("instance_id"), lease.get("project"), lease.get("owner")) != (
        token, INSTANCE, PROJECT, OWNER
    ):
        raise ValueError("Use the current VoC lease only")
    return lease


def acquire(token):
    require_idle()
    workspace = WORK / f"{JOB}-{token}"
    lease = {"lease_id": token, "project": PROJECT, "owner": OWNER, "job": JOB,
             "instance_id": INSTANCE, "gpu_indices": [0], "workspace": str(workspace),
             "acquired_at": datetime.now(timezone.utc).isoformat(), "status": "preparing"}
    temp = stage(lease)
    try:
        os.link(temp, LEASE)
    finally:
        temp.unlink()
    try:
        require_idle()
        WORK.mkdir(mode=0o700, exist_ok=True)
        workspace.mkdir(mode=0o700, exist_ok=False)
    except BaseException:
        checked(token)
        LEASE.unlink()
        raise
    print(workspace, flush=True)


def running(token):
    lease = checked(token)
    lease["status"] = "running"
    lease["started_at"] = datetime.now(timezone.utc).isoformat()
    temp = stage(lease)
    try:
        checked(token)
        temp.replace(LEASE)
    finally:
        temp.unlink(missing_ok=True)
    print(lease["started_at"], flush=True)


def release(token):
    checked(token)
    require_idle()
    LEASE.unlink()
    print("Released VoC lease", flush=True)


if __name__ == "__main__":
    if os.environ.get("CONTAINER_ID") != str(INSTANCE):
        raise SystemExit("Wrong Panfeng instance")
    cli = argparse.ArgumentParser(description=__doc__)
    modes = {"acquire": acquire, "running": running, "release": release}
    cli.add_argument("action", choices=modes)
    cli.add_argument("token")
    args = cli.parse_args()
    if str(uuid.UUID(args.token)) != args.token:
        raise ValueError("Lease token must be a canonical UUID")
    modes[args.action](args.token)
