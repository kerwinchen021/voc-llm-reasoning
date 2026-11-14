"""Recover an archived study from its verified stopped VM with a short bounded restart."""
from datetime import datetime
import json
import math
import time

from scripts.audit_compare_study import digest, require
from scripts.global_gpu_search import Cloud, write, utcnow
from scripts.paired_flip_stopping import BANK, PRIVATE, STUDY
from scripts.run_token004_cloud import data


def recover():
    root=PRIVATE/"flip"
    record=root/"archive-recovery.json"
    require(not record.exists(),"Reconcile the existing recovery before another start")
    a=data(root/"allocation.json");old=data(root/"before.json");reg=data(BANK/"manifest.json")
    initial=data(STUDY/"flip-allocation.json")
    require(initial["status"]=="stopped" and initial["within_cap"] and not initial["archive_verified"],
            "Expected a closed first allocation with a missing local archive")
    cloud=Cloud(data("outputs/frozen-dense-confirm-cloud/config.json"))
    fleet=cloud.read(["compute","instances","list"])
    require(all(v["status"]=="TERMINATED" for v in fleet),"Unexpected live allocation")
    current=next(v for v in fleet if v["id"]==old["id"])
    require(current["name"]==a["vm"]=="voc-paired-flip-61113" and
            current["labels"].get("voc-study")=="paired-flip-20261113" and
            current["disks"]==old["disks"] and current["lastStopTimestamp"]==initial["stopped"],
            "Different temporary resource")
    require(initial["incremental_usd"]+900*1.10/3600+.10<reg["incremental_cap_usd"],
            "Insufficient protected retrieval budget")
    require(not cloud.read(["compute","operations","list","--filter=status!=DONE"]),"Unresolved cloud operation")
    write(record,dict(utc=utcnow(),initial_allocation=initial,vm_id=current["id"],maximum_recovery_seconds=900,
        purpose="Retrieve already collected counterfactual results after local transport loss"))
    archive_ok=False
    before=None
    failure=None
    try:
        changed=cloud.command(["compute","instances","set-scheduling",a["vm"],"--zone="+a["zone"],
                               "--max-run-duration=900s","--instance-termination-action=STOP"],root/"recovery-schedule")
        require(changed.returncode==0,"Recovery deadline not confirmed")
        spec=cloud.read(["compute","instances","describe",a["vm"],"--zone="+a["zone"]])
        require(spec["status"]=="TERMINATED" and spec["scheduling"]["maxRunDuration"]["seconds"]=="900"
                and spec["scheduling"]["instanceTerminationAction"]=="STOP","Unprotected archive restart")
        started=cloud.command(["compute","instances","start",a["vm"],"--zone="+a["zone"]],root/"recovery-start")
        require(started.returncode==0,"Recovery start requires reconciliation")
        before=cloud.read(["compute","instances","describe",a["vm"],"--zone="+a["zone"]])
        write(root/"recovery-started.json",before)
        require(before["status"]=="RUNNING" and before["id"]==old["id"],"Different restarted allocation")
        deadline=datetime.fromisoformat(before["lastStartTimestamp"]).timestamp()+900
        remote="/var/tmp/voc-token004-results.tar.gz"
        while time.time()<deadline-90:
            try:
                expected=cloud.ssh(a["vm"],a["zone"],"cat /var/tmp/voc-token004-results.sha256",root/"recovery-check").decode().strip()
                require(expected.endswith(remote),"Archived checksum missing")
                cloud.scp(a["vm"]+":"+remote,str((root/"results.tar.gz").resolve()),a["zone"],root/"recovery-fetch")
                require(digest(root/"results.tar.gz")==expected.split()[0],"Downloaded archive differs")
                archive_ok=True
                break
            except RuntimeError:
                time.sleep(10)
        require(archive_ok,"Archive not recovered inside protected window")
    except BaseException as exc:
        failure=str(exc) or type(exc).__name__
    finally:
        current=cloud.read(["compute","instances","describe",a["vm"],"--zone="+a["zone"]])
        require(current["id"]==old["id"],"Changed identity during recovery")
        if current["status"]!="TERMINATED":
            result=cloud.command(["compute","instances","stop",a["vm"],"--zone="+a["zone"]],root/"recovery-stop")
            require(result.returncode==0,"Unconfirmed recovery shutdown")
        after=cloud.read(["compute","instances","describe",a["vm"],"--zone="+a["zone"]])
        write(root/"after.json",after)
        require(after["status"]=="TERMINATED","Unconfirmed recovery shutdown")
        seconds=0
        if after["lastStartTimestamp"]!=old["lastStartTimestamp"]:
            seconds=math.ceil((datetime.fromisoformat(after["lastStopTimestamp"])-
                               datetime.fromisoformat(after["lastStartTimestamp"])).total_seconds())
        cumulative=initial["cumulative_planning_usd"]+seconds*1.10/3600
        closed=dict(initial,recovery_seconds=seconds,allocated_seconds=initial["allocated_seconds"]+seconds,
            stopped=after["lastStopTimestamp"],after_sha256=digest(root/"after.json"),archive_verified=archive_ok,
            archive_sha256=digest(root/"results.tar.gz") if archive_ok else None,incremental_usd=cumulative-reg["prior_planning_usd"],
            cumulative_planning_usd=cumulative,within_cap=cumulative<=initial["phase_ceiling_usd"],error=failure,
            allocation_segments=[dict(start=initial["started"],stop=initial["stopped"],seconds=initial["allocated_seconds"]),
                                 dict(start=after["lastStartTimestamp"],stop=after["lastStopTimestamp"],seconds=seconds)])
        write(STUDY/"flip-allocation.json",closed)
        require(closed["within_cap"],"Recovery exceeded phase cap")
    if failure:
        raise RuntimeError(failure)
    print(json.dumps(closed,indent=2))


if __name__=="__main__":
    recover()
