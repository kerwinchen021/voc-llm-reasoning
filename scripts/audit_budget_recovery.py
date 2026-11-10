"""Verify composite coverage, opaque-byte lineage and registered recovery source."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess

from scripts.audit_compare_study import digest, require
from scripts.assemble_recovered_budget import COPIED
from scripts.recover_budget_trial import ordered_keys, prior_index


def verify(root,origin,segments,seal_commit):
    from scripts.audit_budget_trial import require_committed_files
    root=Path(root);origin=Path(origin);segments=list(map(Path,segments))
    provenance=json.loads((root/'RECOVERY.json').read_text())
    manifest=json.loads((root/'evaluation/manifest.json').read_text())
    original=json.loads((origin/'evaluation/manifest.json').read_text())
    plan=json.loads((origin/'frozen-evaluation-plan.json').read_text())
    ids=list(plan['planned_ids_before_seed42_shuffle']);random.Random(42).shuffle(ids)
    require(original['status']!='complete' and original['dataset']['ids']==ids,
            'Missing original interrupted plan or manifest')
    items,state_bytes,rows,row_bytes,sources=prior_index([origin/'evaluation',*segments],ids)
    keys=ordered_keys(items)
    require(len(items)==plan['test_questions']==150 and set(keys)==set(rows),'Incomplete primary recovery')
    require(provenance['kind']=='derived_complete_recovery_composite' and provenance['segments']==sources and
            provenance['original_actor_commit']==original['git_commit'] and
            provenance['original_files_modified'] is False and
            provenance['original_exit_status_manufactured'] is False and
            provenance['outcome_based_selection'] is False,'Incorrect recovery lineage or scope')
    require((root/'evaluation/states.jsonl').read_bytes()==b''.join(state_bytes[i['state_id']] for i in items) and
            (root/'evaluation/rollouts.jsonl').read_bytes()==b''.join(row_bytes[k] for k in keys),
            'Composite substituted, omitted or rewrote an original observation')
    require(provenance['derived_files_sha256']=={n:digest(root/'evaluation'/n) for n in
        ('states.jsonl','rollouts.jsonl','errors.jsonl')},'Derived byte hashes changed')
    for name in COPIED:
        require((root/name).read_bytes()==(origin/name).read_bytes() and
                provenance['original_frozen_files_sha256'][name]==digest(origin/name),
                'Recovery changed frozen training models, plan or test inputs')
    manifests=[json.loads((s/'manifest.json').read_text()) for s in segments]
    require(len(manifests)==len(provenance['recovery_commits'])==len(provenance['recovery_source_sha256']),
            'Recovery source list mismatch')
    for index,m in enumerate(manifests):
        commit=m['recovery_commit']
        source=subprocess.check_output(['git','show',f'{commit}:scripts/recover_budget_trial.py'])
        import hashlib
        require(m['git_commit']==commit==provenance['recovery_commits'][index] and
                hashlib.sha256(source).hexdigest()==m['recovery_source_sha256']==provenance['recovery_source_sha256'][index],
                'Unregistered recovery executor source')
        require(m['prior_segments']==sources[:index+1] and m['original_actor_commit']==original['git_commit'] and
                m['original_plan_sha256']==digest(origin/'frozen-evaluation-plan.json') and
                m['model']==original['model'] and m['source_sha256']==original['source_sha256'] and
                m['purpose']=='budget_recovery_segment' and m['fixture_only'] is False and
                m['rollout_errors']==m['checkpoint_errors']==0 and
                m['new_rollouts']==sources[index+1]['complete_rollouts'],
                'Recovery prior segments, solver or measured row counts changed')
        require(math.isfinite(m['wall_s']) and m['wall_s']>=0,'Invalid recovery elapsed time')
    require(manifests[-1]['status']=='complete' and manifest['recovery_composite'] is True and
            manifest['git_commit']==manifests[-1]['recovery_commit'] and
            manifest['original_actor_commit']==original['git_commit'] and
            manifest['recovery_provenance_sha256']==digest(root/'RECOVERY.json'),
            'Incomplete final segment or inconsistent composite manifest')
    upper=provenance['original_evaluation_wall_upper_s']
    require(math.isfinite(upper) and upper>=original['wall_s'] and
            manifest['wall_s']==provenance['planning_wall_s_upper']==upper+sum(m['wall_s'] for m in manifests),
            'Incorrect conservative planning time')
    paths=[root/'RECOVERY.json',origin/'evaluation/states.jsonl',origin/'evaluation/manifest.json',
           *[s/n for s in segments for n in ('states.jsonl','manifest.json')]]
    sealed=require_committed_files(paths,seal_commit)
    return {'status':'passed','kind':provenance['kind'],'original_actor_commit':original['git_commit'],
        'recovery_commits':provenance['recovery_commits'],'segments':sources,'test_questions':len(items),
        'all_original_complete_record_bytes_retained':True,'outcome_based_selection':False,
        'committed_file_sha256':sealed,'audit_source_sha256':digest(__file__)}
