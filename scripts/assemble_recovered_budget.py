"""Derive a complete trial from immutable interrupted segments, without scoring."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import shutil

from scripts.audit_compare_study import digest, require
from scripts.recover_budget_trial import ordered_keys, prior_index
from voc_controller.pipeline import write_json


COPIED=('controller.json','budget-blind.json','controller-selection.json','budget-blind-selection.json',
        'controller-registry.json','frozen-evaluation-plan.json','test-config.json','test-data.json','test-data.jsonl')


def materialize(origin,segments,output,original_wall_upper_s):
    origin=Path(origin);segments=list(map(Path,segments));output=Path(output)
    require(segments and math.isfinite(original_wall_upper_s) and original_wall_upper_s>0,
            'Need recovery segments and an allocation-based interrupted phase time bound')
    plan=json.loads((origin/'frozen-evaluation-plan.json').read_text())
    original=json.loads((origin/'evaluation/manifest.json').read_text())
    require(original['status']!='complete' and original_wall_upper_s>=original['wall_s'],
            'Original interruption or elapsed upper bound inconsistent')
    ids=list(plan['planned_ids_before_seed42_shuffle']);random.Random(42).shuffle(ids)
    require(ids==original['dataset']['ids'],'Original plan and dataset disagree')
    items,state_bytes,rows,row_bytes,sources=prior_index([origin/'evaluation',*segments],ids)
    keys=ordered_keys(items)
    require(len(items)==plan['test_questions'] and set(rows)==set(keys),'Incomplete frozen primary coverage')
    manifests=[json.loads((p/'manifest.json').read_text()) for p in segments]
    for manifest in manifests:
        require(manifest['purpose']=='budget_recovery_segment' and not manifest['fixture_only'] and
                manifest['original_plan_sha256']==digest(origin/'frozen-evaluation-plan.json') and
                manifest['model']==original['model'] and manifest['source_sha256']==original['source_sha256'] and
                manifest['frozen_controller_sha256']==plan['models']['controller.json'] and
                manifest['frozen_blind_sha256']==plan['models']['budget-blind.json'],
                'Recovery changed the original solver, core or models')
        require(manifest['rollout_errors']==manifest['checkpoint_errors']==0,'Recovery errors present')
    require(manifests[-1]['status']=='complete','Final segment did not finish')
    output.mkdir(parents=True,exist_ok=False)
    for name in COPIED:shutil.copyfile(origin/name,output/name)
    shutil.copytree(origin/'training100',output/'training100')
    destination=output/'evaluation';destination.mkdir()
    (destination/'states.jsonl').write_bytes(b''.join(state_bytes[i['state_id']] for i in items))
    (destination/'rollouts.jsonl').write_bytes(b''.join(row_bytes[k] for k in keys))
    (destination/'errors.jsonl').write_bytes(b'')
    elapsed=original_wall_upper_s+sum(m['wall_s'] for m in manifests)
    recovery={'schema_version':1,'kind':'derived_complete_recovery_composite',
        'original_actor_commit':original['git_commit'],'recovery_commits':[m['recovery_commit'] for m in manifests],
        'recovery_source_sha256':[m['recovery_source_sha256'] for m in manifests],
        'assembler_source_sha256':digest(__file__),'segments':sources,
        'original_frozen_files_sha256':{n:digest(origin/n) for n in COPIED},
        'original_evaluation_wall_upper_s':original_wall_upper_s,
        'planning_wall_s_upper':elapsed,'per_request_times_taken_from_raw_rows':True,
        'original_files_modified':False,'original_exit_status_manufactured':False,
        'outcome_based_selection':False,'structural_copy_only_no_score_computation':True,
        'test_questions':len(items),'rollouts':len(keys),
        'derived_files_sha256':{n:digest(destination/n) for n in ('states.jsonl','rollouts.jsonl','errors.jsonl')}}
    write_json(output/'RECOVERY.json',recovery)
    manifest={**original,'status':'complete','git_commit':manifests[-1]['recovery_commit'],
        'counts':dict(states=len(items),rollouts=len(keys),checkpoint_errors=0,rollout_errors=0),
        'wall_s':elapsed,'wall_s_scope':'conservative interrupted phase upper bound plus recovery segment walls; planning only',
        'recovery_composite':True,'original_actor_commit':original['git_commit'],
        'recovery_provenance_sha256':digest(output/'RECOVERY.json')}
    write_json(destination/'manifest.json',manifest)
    write_json(output/'completed.json',{'status':'complete','test_questions':len(items),'pilot_performed':True,
        'derived_composite':True,'reason':'all_frozen_pairs_present_after_provider_preemption_recovery',
        'finished_at_utc':datetime.now(timezone.utc).isoformat()})
    return recovery


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('origin','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--segment',required=True,action='append')
    parser.add_argument('--original-wall-upper-s',required=True,type=float);args=parser.parse_args()
    report=materialize(args.origin,args.segment,args.output,args.original_wall_upper_s)
    print(json.dumps({k:report[k] for k in ('kind','test_questions','rollouts','outcome_based_selection')}))


if __name__=='__main__':main()
