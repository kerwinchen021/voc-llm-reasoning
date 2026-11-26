"""Audit a narrow deterministic final arithmetic check without new generation."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import time

from stochastic_voc.budget_online import utc
from stochastic_voc.budget_online_analysis import contrast
from stochastic_voc.data import digest, write
from stochastic_voc.verify_shorter_online import ROOT
from voc_baseline.data import load_problems
from voc_baseline.grading import extract_answer, grade_answer, numeric_value
from voc_controller.pipeline import read_jsonl, settings
from voc_controller.state import verification


REGISTRATION=ROOT/'REGISTRATION.json'
PLAN=ROOT/'ARITHMETIC_REPAIR_ANALYSIS.json'
TRAIN_RAW=Path('outputs/stochastic-verify-shorter-bridge-v6-shared-61324302/retrieved/'
               'outputs/stochastic-verify-shorter-bridge-v6/rollouts.jsonl')
TRAIN_LABELS=Path('research/stochastic_voc/verify-gate-bridge-v1/training128.jsonl')
EVAL_ROOT=Path('outputs/stochastic-verify-shorter-online-v6-shared-61324302')


def repair(text):
    claim=verification(text)
    answer=extract_answer(text)
    if not claim or claim['valid'] or answer is None:
        return None
    try:
        matches=numeric_value(answer)==Fraction(claim['claimed_right'])
    except ValueError:
        return None
    return r'\boxed{'+claim['computed_left']+'}' if matches else None


def register():
    if PLAN.exists() or (EVAL_ROOT/'AUDIT.json').exists():
        raise FileExistsError('Register the replay before opening independent outcomes')
    bank={r['state_id']:r for r in read_jsonl(TRAIN_LABELS)}
    changes=[]
    for row in read_jsonl(TRAIN_RAW):
        item=row['scenarios']['0']
        replacement=repair(item['final']['text'])
        if replacement:
            label=bank[row['state_id']]
            new=grade_answer(replacement,label['gold'],label['grader']).correct
            changes.append((int(new)-int(item['correct']),label['sample_weight']))
    write(PLAN,dict(created_utc=utc(),source_registration_sha256=digest(REGISTRATION),code_sha256=digest(__file__),
        training_rollouts_sha256=digest(TRAIN_RAW),training_label_source_sha256=digest(TRAIN_LABELS),
        input_limit='Only terminal answers selected by the frozen zero-prefix STOP route.',
        rule='When the last arithmetic claim is false and its reported right side equals the boxed answer, use the exact computed left side.',
        training=dict(triggered=len(changes),gains=sum(d>0 for d,w in changes),
                      harms=sum(d<0 for d,w in changes),weighted_delta=sum(d*w for d,w in changes)),
        experimental_role='Prospectively registered secondary replay. Frozen primary unchanged.',
        new_generations=False,independent_outputs_opened_before_registration=False))
    print(digest(PLAN))


def replay(output):
    plan=json.loads(PLAN.read_text())
    assert digest(REGISTRATION)==plan['source_registration_sha256']
    assert digest(__file__)==plan['code_sha256']
    assert digest(TRAIN_RAW)==plan['training_rollouts_sha256']
    manifest=json.loads((EVAL_ROOT/'AUDIT.json').read_text())
    assert manifest['status']=='audited' and manifest['initial_cap']==0 and not manifest['reserved_used']
    root=EVAL_ROOT/'retrieved/outputs/stochastic-verify-shorter-online-v6'
    records=read_jsonl(root/'records.jsonl')
    by_episode=defaultdict(dict)
    for row in records:
        by_episode[row['problem_id'],row['policy_seed']][row['arm']]=row
    cfg,_=settings(REGISTRATION.with_name('controller.json'))
    problems={q.id:q for q in load_problems(cfg.data)[0]}
    base,changed,previous,changes=[],[],[],[]
    total_s=0.
    for row in read_jsonl(root/'episodes.jsonl'):
        problem=problems[row['problem_id']]
        key=problem.id,row['prefix_seed']
        cohort=by_episode[key]
        native=cohort['early_gate']
        original=cohort['original70_greedy']
        updated=dict(native)
        if native['action']=='STOP':
            text=row['pathways']['STOP'].get('terminal_text')
            if text is not None:
                tick=time.perf_counter()
                new_answer=repair(text)
                total_s+=time.perf_counter()-tick
                if new_answer is not None:
                    after=grade_answer(new_answer,problem.answer,problem.grader).correct
                    updated['correct']=after
                    changes.append(dict(problem_id=problem.id,seed=key[1],
                                        before=native['correct'],after=after))
        base.append(original)
        previous.append(native)
        changed.append(updated)
    assert len(changed)==manifest['paired_states']
    primary=contrast(changed,base)
    raw_counts=dict(repaired=sum(r['correct'] for r in changed),
                    unrepaired=sum(r['correct'] for r in previous),original=sum(r['correct'] for r in base))
    per_seed={}
    for seed in sorted({r['policy_seed'] for r in changed}):
        per_seed[str(seed)]=contrast([r for r in changed if r['policy_seed']==seed],
                                     [r for r in base if r['policy_seed']==seed])
    write(output,dict(status='audited',analysis_plan_sha256=digest(PLAN),model=manifest['model'],
        paired_states=len(changed),correct_counts=raw_counts,primary=primary,per_seed=per_seed,
        repairs=changes,generated_tokens_identical=True,measured_local_checker_s_per_state=total_s/len(changed),
        validity='Deterministic replay of frozen native completions. GPU timings come from the unchanged primary run.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.register:
        register()
    else:
        replay(args.output)
