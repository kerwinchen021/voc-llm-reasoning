"""Concatenate complete disjoint frozen-policy tests for supplementary analysis.

Original primary and supplementary files remain untouched. The resulting
manifest explicitly describes a derived pooled supplementary cohort, not a
replacement primary endpoint. Never accepts incomplete or different policies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.audit_compare_study import audit_collection, digest, require
from voc_controller.pipeline import new_output


def compatible(left, right, left_questions, right_questions):
    for key in ('source_sha256','model','frozen_models','graders','verification_protocol','downstream_policy'):
        require(left[key]==right[key],f'Cannot pool different {key}')
    for key in ('checkpoints','remaining_budgets','remaining_tokens','step_tokens','actions','repeats'):
        require(left['settings'][key]==right['settings'][key],f'Cannot pool different intervention {key}')
    for key in ('backend','model','sampling','reasoning_budgets','answer_budget','seeds','purpose'):
        require(left['run_config'][key]==right['run_config'][key],f'Cannot pool different inference {key}')
    require(len(set(left_questions))==len(left_questions) and len(set(right_questions))==len(right_questions),
            'Cannot pool duplicate question groups')
    require(not set(left_questions)&set(right_questions),'Cannot pool overlapping questions')


def pool(primary, supplementary, output):
    primary,supplementary=Path(primary),Path(supplementary)
    left,ls,lr,la=audit_collection(primary,'compare')
    right,rs,rr,ra=audit_collection(supplementary,'compare')
    require(len(ls)==50,'Original primary endpoint must remain 50 questions')
    require(len(rs) in (50,100,150),'Unexpected supplementary sample count')
    compatible(left,right,[' '.join(r['state']['question'].split()) for r in ls],
               [' '.join(r['state']['question'].split()) for r in rs])
    require(not {r['state_id'] for r in ls}&{r['state_id'] for r in rs},'Duplicate state identities')
    destination=new_output(output)
    manifest={**left,'status':'building','git_commit':None,'derived_supplementary':True,
        'analysis_role':'pooled-supplementary','original_primary_questions':50,
        'supplementary_questions':len(rs),'primary_endpoint_replaced':False,
        'counts':{'states':len(ls)+len(rs),'rollouts':len(lr)+len(rr),'checkpoint_errors':0,'rollout_errors':0},
        'dataset':{'source':'Derived concatenation of complete, disjoint, sealed held-out cohorts',
            'split':'test','ids':left['dataset']['ids']+right['dataset']['ids'],
            'source_datasets':[left['dataset'],right['dataset']]},
        'comparison_wall_s':left['comparison_wall_s']+right['comparison_wall_s'],
        'derived_by_sha256':digest(__file__),
        'source_files':{'primary':la['sha256'],'supplementary':ra['sha256']},
        'selection_note':'Same frozen policy bytes and inference protocol. Supplementary sample size selected by blinded wall-time/budget rule; original 50-question primary analysis must also be reported.'}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for filename in ('states.jsonl','rollouts.jsonl','errors.jsonl'):
        a,b=(primary/filename).read_bytes(),(supplementary/filename).read_bytes()
        require(not a or a.endswith(b'\n'),'Raw primary JSONL lacks final newline')
        require(not b or b.endswith(b'\n'),'Raw supplementary JSONL lacks final newline')
        (destination/filename).write_bytes(a+b)
    manifest['status']='complete'
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return {'questions':len(ls)+len(rs),'original_primary_questions':50,'analysis_role':'pooled-supplementary',
            'source_files':manifest['source_files'],'original_files_rewritten':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',required=True)
    parser.add_argument('--supplementary',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    print(json.dumps(pool(args.primary,args.supplementary,args.output),indent=2))


if __name__=='__main__':main()
