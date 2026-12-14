"""Select a full arithmetic-plus-late-action policy against the original accuracy floor."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_program_expansion_confirm as programs
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_controller.pipeline import read_jsonl


REG = programs.ROOT/'FULL_POLICY_LATE_ADDENDUM.json'
OUTPUT = late.TEST.with_name('stochastic-mathqa-full-late-policy-v1-metal')
FLOOR = .001


def history(name):
    reg,seeds,partial = late.dataset(name)
    if name=='old400':
        cohort=late.old.REG.with_name('cohort400.jsonl')
        if not cohort.exists():
            cohort=programs.mathqa.COHORT
        return cohort,seeds,partial
    return late.earlier.COHORT,seeds,[r for f in sorted((late.earlier.OUTPUT/'batches').glob('*.json'))
                                    for r in json.loads(f.read_text())['rows']]


def develop(name):
    cohort,seeds,original=history(name)
    entries=read_jsonl(cohort)
    assert len(original)==2*len(entries)
    answer={r['id']:Fraction(r['answer']) for r in entries}
    plan=programs.route(entries)['decisions']
    branches={}
    for path in sorted(late.DEV.glob(f'{name}-*.json')):
        record=json.loads(path.read_text())
        assert record['registration_sha256']==digest(late.REG)
        for r in record['records']:
            key=r['id'],r['seed']
            assert key not in branches
            branches[key]=r
    score=np.zeros((len(seeds),2))
    totals=np.zeros((len(late.SLOTS),len(seeds),2))
    accepted=0
    for r in original:
        q,j=r['problem_id'],seeds.index(r['seed'])
        true,spent=r['correct'],r['output_tokens']
        score[j]+=(true,spent)
        status,prediction=plan[q]
        if status!='fallback':
            accepted+=1
            totals[:,j]+=(Fraction(prediction)==answer[q],0)
            continue
        alternate=branches.get((q,r['seed']))
        for i,tag in enumerate(late.SLOTS):
            h,t=true,spent
            if alternate:
                arm=tag.removeprefix('always_') if tag.startswith('always_') else alternate['rule_choice']
                output=alternate['arms'][arm]
                h,t=output['correct'],alternate['tokens_already_spent']+output['tokens']
            totals[i,j]+=(h,t)
    return dict(questions=len(entries),arithmetic_questions=accepted//2,
        original_accuracy=float(score[:,0].sum()/len(original)),
        original_tokens=float(score[:,1].sum()/len(original)),
        decisions={tag:dict(seed_accuracy_deltas=((out[:,0]-score[:,0])/len(entries)).tolist(),
                            token_saving=float(1-out[:,1].sum()/score[:,1].sum()))
                   for tag,out in zip(late.SLOTS,totals,strict=True)})


def register():
    if REG.exists():
        raise FileExistsError(REG)
    assert json.loads((late.DEV/'AUDIT.json').read_text())['selected'] is None
    assert not OUTPUT.exists() and not (late.TEST/'AUDIT.json').exists()
    windows={name:develop(name) for name in ('old400','old512')}
    options=[(min(r['decisions'][rule]['token_saving'] for r in windows.values()),rule)
             for rule in late.SLOTS if all(min(r['decisions'][rule]['seed_accuracy_deltas'])>=FLOOR
                                           for r in windows.values())]
    decision=max(options)[1] if options else None
    paths=[Path(__file__),late.REG,Path(late.__file__),programs.REG,
           programs.OUTPUT/'AUDIT.json',late.DEV/'AUDIT.json',*sorted(late.DEV.glob('old*-*.json'))]
    write(REG,dict(created_utc=utc(),selected=decision,source_screens=windows,
        endpoint='Above Original70 by at least 0.1 percentage points separately for both seeds. '
                 'Among qualifying source policies choose the best worst-panel complete generated-token saving.',
        scope='No new late-action outputs from the 448-question cohort exist at freezing. '
              'Its original and expanded arithmetic aggregate controls have already been opened. '
              'The decision uses only the earlier 400 and 512 questions. New paired late alternatives use the already '
              'frozen maximum answer length, generation limits, prompts, controls and seeds.',
        qa_sample_reused=True,locked_before_new_late_outputs=True,
        sha256={str(path):digest(path) for path in paths}))
    print(json.dumps(dict(selected=decision,source_screens=windows,sha256=digest(REG)),indent=2))


def run():
    primary=verify_inputs(REG,digest(REG))
    previous=verify_inputs(late.REG,digest(late.REG))
    if primary['selected'] is None:
        print('No policy cleared the user-defined comparison against Original70 on both source panels.')
        return
    late.collect(previous,'fresh448',OUTPUT)
    measured=late.analyze('fresh448',OUTPUT)
    measured.update(selected=primary['selected'],rule_sha256=digest(REG),
                    interpretation=primary['scope'])
    late.old.atomic(OUTPUT/'AUDIT.json',measured)
    print(json.dumps(measured,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[p.parse_args().mode]()
