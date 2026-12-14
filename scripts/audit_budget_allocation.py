"""Sanitize completed cloud sessions and reconcile the authorized total guard.

Read private instance/ledger records locally. Export only timestamps, hashes,
durations and conservative planning amounts; never copy billing/account/IP data.
This is an allocation check, not a provider invoice or a storage deletion.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from scripts.audit_compare_study import digest,require


def timestamp(value):
    result=datetime.fromisoformat(value.replace('Z','+00:00'))
    require(result.tzinfo is not None,'Cloud timestamps need explicit time zones')
    return result


def audit(sessions,initial_seconds=21737,project_limit_usd=30):
    require(type(initial_seconds) is int and initial_seconds>=0,'Invalid prior allocation')
    require(project_limit_usd in (30,35,45),'Unrecognized cumulative project authorization')
    total_ceiling=int((project_limit_usd-10-3)*3600)
    require(sessions,'Need completed sessions in chronological order')
    used=initial_seconds;records=[];last_stop=None;identity=None
    for directory in map(Path,sessions):
        paths={n:directory/n for n in ('instance_before.json','instance_after.json','budget_ledger.json','ssh_exit_code.txt')}
        before=json.loads(paths['instance_before.json'].read_text())
        after=json.loads(paths['instance_after.json'].read_text())
        ledger=json.loads(paths['budget_ledger.json'].read_text())
        start=timestamp(before['lastStartTimestamp']);stop=timestamp(after['lastStopTimestamp'])
        current_identity=(before['name'],before['zone'],before['id'])
        require(current_identity==(after['name'],after['zone'],after['id']) and
                (identity is None or current_identity==identity),'Instance identity changed between session records')
        require(before['status']=='RUNNING' and after['status']=='TERMINATED' and
                timestamp(after['lastStartTimestamp'])==start and stop>=start and
                (last_stop is None or start>=last_stop),'Incomplete, overlapping or inconsistent cloud session')
        # A hard Spot preemption can prevent the parent from writing its SSH
        # exit file. Never manufacture a successful exit for that session.
        exit_code=None;control_exit=None;termination='guest_exit_record_present'
        if paths['ssh_exit_code.txt'].exists():
            exit_code=int(paths['ssh_exit_code.txt'].read_text())
        elif (directory/'transport_interruption.json').exists():
            evidence=directory/'transport_interruption.json';event=json.loads(evidence.read_text())
            require(event['reason']=='cloud_shell_transport_interruption' and
                    event['parent_exit_status_known'] is False and
                    str(event['instance_id'])==str(before['id']) and
                    timestamp(event['session_start'])==start and
                    start<=timestamp(event['observed_at_utc'])<=stop,
                    'Unknown exit needs matching transport-interruption record')
            del paths['ssh_exit_code.txt'];paths['transport_interruption.json']=evidence
            termination='parent_transport_interrupted_guest_exit_unknown'
        elif (directory/'observed_control_exit.json').exists():
            evidence=directory/'observed_control_exit.json';event=json.loads(evidence.read_text())
            require(event['scope']=='observed_local_control_exit' and event['guest_exit_status_known'] is False and
                    type(event['control_exit_code']) is int and event['control_exit_code']!=0 and
                    str(event['instance_id'])==str(before['id']) and timestamp(event['session_start'])==start and
                    timestamp(event['observed_at_utc'])>=start,
                    'Unknown guest exit needs matching observed control-failure evidence')
            control_exit=event['control_exit_code'];termination='observed_control_failure_guest_exit_unknown'
            del paths['ssh_exit_code.txt'];paths['observed_control_exit.json']=evidence
        else:
            evidence=directory/'cloud_operations.json'
            operations=json.loads(evidence.read_text())
            matching=[op for op in operations if op.get('operationType')=='compute.instances.preempted'
                and op.get('status')=='DONE' and op.get('targetLink')==before['selfLink']
                and str(op.get('targetId'))==str(before['id'])
                and start<=timestamp(op['insertTime'])<=stop]
            require(matching,'Missing exit record needs matching provider preemption evidence')
            del paths['ssh_exit_code.txt'];paths['cloud_operations.json']=evidence
            termination='provider_confirmed_spot_preemption_exit_unknown'
        require(ledger['used_gpu_seconds_before_this_session']==used,'Cumulative allocation reset or missing session')
        ceiling=ledger['cumulative_current_round_seconds_ceiling']
        require(ceiling in (28800,61200,79200,115200) and
                ledger['project_total_limit_usd']=={28800:20,61200:30,79200:35,115200:45}[ceiling] and ceiling<=total_ceiling,
                'Unrecognized experiment allowance')
        seconds=(stop-start).total_seconds();rounded=math.ceil(seconds)
        require(rounded<=ledger['this_session_max_seconds']+1 and used+rounded<=ceiling,
                'Actual allocation exceeds the session or cumulative guard')
        records.append({'start_utc':start.isoformat(),'stop_utc':stop.isoformat(),
            'allocated_seconds':seconds,'rounded_seconds':rounded,'prior_rounded_seconds':used,
            'cumulative_rounded_seconds':used+rounded,'vm_stopped':True,'guest_exit_code':exit_code,
            'termination_evidence':termination,
            **({'observed_control_exit_code':control_exit} if control_exit is not None else {}),
            'guard_limit_usd':ledger['project_total_limit_usd'],
            'private_record_sha256':{n:digest(p) for n,p in paths.items()}})
        used+=rounded;last_stop=stop;identity=current_identity
    require(used<=total_ceiling,'Cumulative authorized allocation exceeded')
    return {'status':'passed','session_count':len(records),'sessions':records,
        'initial_prior_rounded_seconds':initial_seconds,'cumulative_current_round_rounded_seconds':used,
        'cumulative_seconds_ceiling':total_ceiling,'prior_rounds_reserved_usd':10.,
        'network_storage_reserve_usd':3.,'conservative_compute_planning_usd_per_hour':1.,
        'conservative_project_planning_total_usd':10+3+used/3600,
        'project_limit_usd':float(project_limit_usd),'not_an_invoice':True,'private_records_copied':False,
        'promotional_credit_balance_verified':False,
        'accounting':'Allocated GPU-session wall time includes startup, inference, fitting, idle and archive copy; each session is rounded upward.',
        'storage_scope':'Retained stopped-VM disks continue storage charges; network/storage use the stated reserve.',
        'source_sha256':digest(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions',required=True,nargs='+');parser.add_argument('--output',required=True)
    parser.add_argument('--initial-seconds',type=int,default=21737)
    parser.add_argument('--project-limit-usd',type=int,choices=(30,35,45),default=30);args=parser.parse_args()
    report=audit(args.sessions,args.initial_seconds,args.project_limit_usd)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','session_count','cumulative_current_round_rounded_seconds','conservative_project_planning_total_usd')}))


if __name__=='__main__':main()
