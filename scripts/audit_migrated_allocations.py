"""Carry completed allocation accounting across explicitly allowed VM migrations.

Each original session is independently checked by the unchanged strict audit;
the combined sequence additionally rejects overlapping sessions and reset ledgers.
Unallocated provider/CLI failures have separate evidence, not fake RUNNING rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.audit_budget_allocation import audit, timestamp
from scripts.audit_compare_study import digest, require


def combine(sessions,initial_seconds=21737):
    used=initial_seconds;records=[];previous=None;identities=[]
    for directory in map(Path,sessions):
        report=audit([directory],initial_seconds=used,project_limit_usd=45)
        record=report['sessions'][0]
        require(previous is None or timestamp(record['start_utc'])>=previous,'Migrated allocations overlap')
        before=json.loads((directory/'instance_before.json').read_text())
        machine=before['machineType'].split('/')[-1];gpu=before['guestAccelerators']
        require(len(gpu)==1 and gpu[0]['acceleratorCount']==1,'Only one allocated GPU allowed')
        accelerator=gpu[0]['acceleratorType'].split('/')[-1];zone=before['zone'].split('/')[-1]
        require((machine in ('n1-standard-4','n1-highmem-2') and accelerator=='nvidia-tesla-t4' and zone in ('us-east4-a','us-east4-b','us-east4-c',
                    'us-central1-a','us-central1-b','us-central1-c','us-central1-f','us-west1-a','us-west1-b')) or
                (machine=='g2-standard-4' and accelerator=='nvidia-l4' and zone in ('us-central1-a','us-central1-b','us-central1-c',
                    'us-east1-b','us-east1-c','us-east1-d','us-west1-a','us-west1-b','us-west1-c')),
                'Unregistered allocation hardware/zone')
        identity=(before['name'],zone,str(before['id']))
        if identity not in identities:identities.append(identity)
        record.update(machine_type=machine,gpu_type=accelerator,zone=zone,allocation_identity_index=identities.index(identity))
        records.append(record);used=report['cumulative_current_round_rounded_seconds'];previous=timestamp(record['stop_utc'])
    require(records and used<=115200,'Missing allocations or exceeded cumulative guard')
    return {'status':'passed','session_count':len(records),'sessions':records,'initial_prior_rounded_seconds':initial_seconds,
        'cumulative_current_round_rounded_seconds':used,'cumulative_seconds_ceiling':115200,
        'prior_rounds_reserved_usd':10.,'network_storage_reserve_usd':3.,'conservative_compute_planning_usd_per_hour':1.,
        'conservative_project_planning_total_usd':13+used/3600,'project_limit_usd':45.,'not_an_invoice':True,
        'promotional_credit_balance_verified':False,'private_records_copied':False,'source_sha256':digest(__file__),
        'scope':'All successful allocations, including failures after start, retain cumulative ledgers and all startup/idle/copy time. Separate no-allocation attempts are not fabricated as GPU sessions.',
        'retained_storage':'Original stopped-VM disks retain storage charges; temporary clones/snapshots are cleaned after archive verification.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions',required=True,nargs='+');parser.add_argument('--output',required=True);args=parser.parse_args()
    result=combine(args.sessions)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','session_count','conservative_project_planning_total_usd')}))


if __name__=='__main__':main()
