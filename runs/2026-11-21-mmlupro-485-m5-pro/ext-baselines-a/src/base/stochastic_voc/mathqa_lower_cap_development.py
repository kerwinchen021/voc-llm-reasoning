"""Evaluate 640-token redirections and simple cost-aware safeguards on older questions."""

import argparse
from fractions import Fraction
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import continuation_gate as factory
from stochastic_voc import mathqa_earlier_cap_development as prior
from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_projected_program_development as scoring
from stochastic_voc import mathqa_two_quantity_projection as quantity
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl


NAME='mathqa-lower-cap-v1'
ROOT=prior.ROOT.with_name(NAME+'-development')
OUTPUT=prior.OUTPUT.with_name('stochastic-'+NAME+'-development-metal')
REG=ROOT/'REGISTRATION.json'
CAP=640
RULES=('reference','verify','restart','verify_on_stop','restart_on_stop',
       'verify_on_repetition','restart_on_repetition','restart_on_mismatch')


def register():
    if REG.exists():
        raise FileExistsError(REG)
    benchmark=json.loads((prior.OUTPUT/'AUDIT.json').read_text())
    assert benchmark['registration_sha256']==digest(prior.REG)
    addition=json.loads((quantity.OUTPUT/'AUDIT.json').read_text())
    sources=(prior.REG,prior.OUTPUT/'AUDIT.json',quantity.OUTPUT/'AUDIT.json',Path(__file__),
             Path(quantity.__file__),Path(prior.__file__),Path(late.__file__))
    ROOT.mkdir(exist_ok=True)
    write(REG,dict(created=utc(),prior=benchmark['selected'],early_cap=CAP,late_arms=list(late.ARMS),
        alternatives=list(RULES),second_projection=addition['fully_fitted_rule'],
        evaluation='Earlier 400- and 512-question panels only. Charge all native prefix and added branch outputs. '
                   'Choose the cheapest plan against Original70 while maintaining at least +0.1 points '
                   'on both seeds of each panel. Use disjoint question folds to estimate development transfer.',
        visibility='A rule sees the earlier Q decision, arithmetic check, and four-token repetitions in the '
                   'already paid 640-token finalization prefix. Model predictions and arithmetic programs stay frozen.',
        sha256={str(p):digest(p) for p in sources}))
    print(json.dumps(dict(registered=utc(),cap=CAP,sha256=digest(REG))))


def repetitions(ids):
    s=ids[CAP-256:CAP]
    grams=[tuple(s[i:i+4]) for i in range(len(s)-3)]
    return (len(grams)-len(set(grams)))/len(grams)


def acquire():
    recorded=json.loads((prior.ROOT/'DECISIONS.json').read_text())
    for label in prior.PANELS:
        _,seeds,items=prior.development.history(label)
        reg=late.old.REG if label=='old400' else late.earlier.REG
        backend,_,bank=factory.backend_for(reg,verify_inputs(reg,digest(reg)))
        applicable=[r for r in items if recorded[label][r['problem_id']][0]=='fallback' and prior.length(r)>CAP]
        for offset in range(0,len(applicable),8):
            path=OUTPUT/f'{label}-{offset//8:03d}.json'
            group=applicable[offset:offset+8]
            ids=[[r['problem_id'],r['seed']] for r in group]
            if path.exists():
                saved=json.loads(path.read_text())
                assert saved['ids']==ids and saved['registration_sha256']==digest(REG)
                continue
            cases=[(r,bank[r['problem_id']],prior.capped(r,bank[r['problem_id']],backend,CAP)) for r in group]
            requests=[c for c in cases if c[2]['option'] is None]
            order=list(late.ARMS)
            random.Random(derived_seed(seeds[0],str(offset),NAME+label)).shuffle(order)
            branches,times={},{}
            for arm in order:
                start=perf_counter()
                branches[arm]=iter(late.pursue(backend,requests,arm)) if requests else iter([])
                times[arm]=perf_counter()-start
            entries=[]
            for row,problem,p in cases:
                scores={}
                spent=row['output_tokens']-prior.length(row)+CAP
                for arm in order:
                    if p['option']:
                        trial=dict(accepted=p['option'],correct=short.score(problem,p['option']),tokens=0)
                    else:
                        trial=next(branches[arm])
                    scores[arm]=dict(hit=bool(trial['correct']),budget=spent+trial['tokens'],actual=trial)
                assert all(x['budget']<=spent+late.RETRY for x in scores.values())
                entries.append(dict(problem_id=problem.id,seed=row['seed'],q_action=row['raw']['action'],
                    repetition=repetitions(row['raw']['answer']['token_ids']),
                    mismatch=p['check'] is not None and not p['check']['valid'],scores=scores))
            late.old.atomic(path,dict(ids=ids,arms_order=order,records=entries,wall_seconds=times,registration_sha256=digest(REG)))
            print(json.dumps(dict(panel=label,states=offset+len(group),target=len(applicable))),flush=True)


def cap_actions(row):
    return dict(reference=None,verify='verify',restart='restart',
        verify_on_stop='verify' if row['q_action']=='STOP' else None,
        restart_on_stop='restart' if row['q_action']=='STOP' else None,
        verify_on_repetition='verify' if row['repetition']>=.14 else None,
        restart_on_repetition='restart' if row['repetition']>=.14 else None,
        restart_on_mismatch='restart' if row['mismatch'] else None)


def frame(label,spec,templates):
    cohort,seeds,raw=prior.development.history(label)
    bank={r['id']:r for r in read_jsonl(cohort)}
    keys,old,predictions=prior.panel(label)
    base=predictions[:,:,prior.FULL_MENU.index(tuple(spec['prior']))]
    decisions=json.loads((prior.ROOT/'DECISIONS.json').read_text())[label]
    ranked={}
    for p in sorted(OUTPUT.glob(f'{label}-*.json')):
        b=json.loads(p.read_text())
        assert b['registration_sha256']==digest(REG)
        for r in b['records']:
            ranked[r['problem_id'],r['seed']]=r
    expected={(r['problem_id'],r['seed']) for r in raw
              if decisions[r['problem_id']][0]=='fallback' and prior.length(r)>CAP}
    assert set(ranked)==expected
    options={}
    projected={}
    if spec['second_projection'] is not None:
        a,b,c=spec['second_projection']
        for q in keys:
            if decisions[q][0]!='fallback':
                continue
            v,s,w,context=quantity.propose(bank[q]['question'],*templates)
            if v is not None and s>=a and w>=b and context>=c:
                projected[q]=v==Fraction(bank[q]['answer'])
    for rule in RULES:
        current=base.copy()
        for i,q in enumerate(keys):
            for j,seed in enumerate(seeds):
                entry=ranked.get((q,seed))
                if entry is not None:
                    chosen=cap_actions(entry)[rule]
                    if chosen is not None:
                        out=entry['scores'][chosen]
                        current[i,j]=out['hit'],out['budget']
        options[rule,False]=current
        if projected:
            new=current.copy()
            for i,q in enumerate(keys):
                if q in projected:
                    new[i]=[projected[q],0]
            options[rule,True]=new
    return keys,old,options


def audit(plan):
    templates=scoring.verified_projections()
    frames=[frame(label,plan,templates) for label in prior.PANELS]
    folds=[np.asarray([int.from_bytes(sha256((NAME+'|'+q).encode()).digest()[:4],'big')%5 for q in keys])
           for keys,_,_ in frames]
    recipes=sorted(set.intersection(*(set(f[2]) for f in frames)))
    def choose(masks):
        options=[]
        for recipe in recipes:
            tests=[scoring.score(per[recipe][use],original[use])
                   for (_,original,per),use in zip(frames,masks,strict=True)]
            if all(min(d['seed_deltas'])>=.001 for d in tests):
                options.append((min(d['token_saving'] for d in tests),recipe,tests))
        return max(options,key=lambda a:a[:2]) if options else None
    all_options=choose([np.ones(len(m),dtype=bool) for m in folds])
    oof=[row[2]['reference',False].copy() for row in frames]
    selectors=[]
    for j in range(5):
        current=choose([f!=j for f in folds])
        selectors.append(current[1] if current else None)
        if current:
            for i,(_,_,mapped) in enumerate(frames):
                use=folds[i]==j
                oof[i][use]=mapped[current[1]][use]
    result=dict(created=utc(),selected=all_options[1] if all_options else None,
        fitted=all_options[2] if all_options else None,fold_choices=selectors,
        oof={label:scoring.score(p,frame[1]) for label,p,frame in zip(prior.PANELS,oof,frames,strict=True)},
        n_questions=sum(len(f[0]) for f in frames),registration_sha256=digest(REG))
    late.old.atomic(OUTPUT/'AUDIT.json',result)
    print(json.dumps(result,indent=2))


def run():
    plan=verify_inputs(REG,digest(REG))
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            acquire()
        audit(plan)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[p.parse_args().mode]()
