"""Screen an earlier verification limit using paired development continuations."""

import argparse
from fractions import Fraction
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import mathqa_invalid_verify_cascade as cascade
from stochastic_voc import mathqa_lower_cap_development as lower
from stochastic_voc import mathqa_validation_replication as prior
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed


early = cascade.early
late = early.late
OUT = early.OUTPUT.with_name('stochastic-mathqa-budgeted-cascade-v1-development-metal')
REG = early.ROOT.with_name('mathqa-budgeted-cascade-v1-development')/'REGISTRATION.json'
CAP = 512


def register():
    if REG.exists():
        raise FileExistsError(REG)
    doc = json.loads((lower.OUTPUT/'AUDIT.json').read_text())
    assert doc['registration_sha256']==digest(lower.REG)
    files = (Path(__file__),prior.REG,early.REG,lower.REG,cascade.REG,lower.OUTPUT/'AUDIT.json',
             cascade.OUT/'AUDIT.json',Path(early.__file__),Path(lower.__file__),Path(cascade.__file__))
    REG.parent.mkdir(exist_ok=True)
    write(REG,dict(locked=utc(), cap=CAP, older_panels=list(early.PANELS),
        projected_omission_thresholds=json.loads(lower.REG.read_text())['second_projection'],
        design='Acquire both paid terminal branches at 512 finalization tokens for the earlier questions. '
               'Compare retaining VERIFY, adding RESTART after a missing or non-option answer, the prior '
               'conditional 640-token policy, and the existing 768-token policy. Compare before and after '
               'retaining the development arithmetic route that can omit two quantities.',
        selection='Retain policies with at least +0.1 pp on both seeds of both earlier panels. Among '
                  'admissible policies maximize the lower of the two token savings. Report grouped held '
                  'folds. Only the earlier 400 and 512 questions supply labels, including model outcomes.',
        sha256={str(p):digest(p) for p in files}))


def collect():
    routes = json.loads((early.ROOT/'DECISIONS.json').read_text())
    for label in early.PANELS:
        _,seeds,traces = early.development.history(label)
        reg = late.old.REG if label=='old400' else late.earlier.REG
        backend,_,bank = prior.factory.backend_for(reg,verify_inputs(reg,digest(reg)))
        needed = [r for r in traces if routes[label][r['problem_id']][0]=='fallback' and early.length(r)>CAP]
        for i in range(0,len(needed),8):
            path = OUT/f'{label}-{i//8:03d}.json'
            rows = needed[i:i+8]
            ids = [[r['problem_id'],r['seed']] for r in rows]
            if path.exists():
                data = json.loads(path.read_text())
                assert data['ids']==ids and data['registration_sha256']==digest(REG)
                continue
            cases = [(r,bank[r['problem_id']],early.capped(r,bank[r['problem_id']],backend,CAP)) for r in rows]
            requests = [x for x in cases if x[2]['option'] is None]
            order = list(late.ARMS)
            random.Random(derived_seed(seeds[0],str(i),REG.parent.name+label)).shuffle(order)
            replies,seconds = {},{}
            for arm in order:
                start = perf_counter()
                replies[arm] = iter(late.pursue(backend,requests,arm) if requests else ())
                seconds[arm] = perf_counter()-start
            outcomes = []
            for row,problem,prefix in cases:
                option = prefix['option']
                result = {arm:(dict(accepted=option,correct=early.short.score(problem,option),tokens=0)
                          if option else next(replies[arm])) for arm in order}
                for branch in result.values():
                    assert 0<=branch['tokens']<=late.RETRY
                    assert early.short.score(problem,branch['accepted'] or '')==branch['correct']
                spent = row['output_tokens']-early.length(row)+CAP
                outcomes.append(dict(id=problem.id,seed=row['seed'],paid=spent,arms=result))
            late.old.atomic(path,dict(ids=ids,rows=outcomes,seconds=seconds,order=order,registration_sha256=digest(REG)))
            print(json.dumps(dict(panel=label,states=i+len(rows),target=len(needed))),flush=True)


def score_panel(label,settings,templates):
    qids,baseline,ref,caps = cascade.frame(label)
    cohort,seeds,raw = early.development.history(label)
    pos = {q:i for i,q in enumerate(qids)}
    plans = {'768_verify':ref,'768_cascade':caps[768]['values'],'640_cascade':caps[640]['values']}
    plans['512_verify'] = ref.copy()
    plans['512_cascade'] = ref.copy()
    outcomes = []
    for path in sorted(OUT.glob(f'{label}-*.json')):
        b = json.loads(path.read_text())
        assert b['registration_sha256']==digest(REG)
        outcomes.extend(b['rows'])
    routes = json.loads((early.ROOT/'DECISIONS.json').read_text())[label]
    target = {(r['problem_id'],r['seed']) for r in raw if routes[r['problem_id']][0]=='fallback' and early.length(r)>CAP}
    assert {(r['id'],r['seed']) for r in outcomes}==target and len(outcomes)==len(target)
    for row in outcomes:
        v,r = (row['arms'][a] for a in late.ARMS)
        place = pos[row['id']],seeds.index(row['seed'])
        paid = row['paid']+v['tokens']
        plans['512_verify'][place] = v['correct'],paid
        if v['accepted']:
            plans['512_cascade'][place] = v['correct'],paid
        else:
            plans['512_cascade'][place] = r['correct'],paid+r['tokens']
    alternatives = {(name,False):v for name,v in plans.items()}
    knobs = settings['projected_omission_thresholds']
    if knobs:
        programs = {}
        for row in early.read_jsonl(cohort):
            q = row['id']
            if routes[q][0]!='fallback':
                continue
            value,*signals = lower.quantity.propose(row['question'],*templates)
            if value is not None and all(x>=p for x,p in zip(signals,knobs,strict=True)):
                programs[q] = value==Fraction(row['answer'])
        for name,original in plans.items():
            option = original.copy()
            for q,correct in programs.items():
                option[pos[q]] = [int(correct),0]
            alternatives[name,True] = option
    lower_plan = json.loads(lower.REG.read_text())
    earlier_ids, earlier_baseline, earlier_rules = lower.frame(label,lower_plan,templates)
    assert qids==earlier_ids and np.array_equal(baseline,earlier_baseline)
    for rule in ('verify','restart_on_mismatch'):
        for extra in ((False,True) if knobs else (False,)):
            alternatives['640_'+rule,extra] = earlier_rules.get((rule,extra),earlier_rules[rule,False])
    return qids,baseline,alternatives


def analyze(plan):
    templates = early.projections.verified_projections()
    panels = [score_panel(label,plan,templates) for label in early.PANELS]
    groups = [np.asarray([int.from_bytes(sha256(f'{REG.parent.name}|{q}'.encode()).digest()[:4],'big')%5 for q in ids])
              for ids,_,_ in panels]
    recipes = list(panels[0][2])
    assert all(list(a[2])==recipes for a in panels)

    def measure(recipe,masks):
        return [early.projections.score(out[recipe][active],base[active])
                for (_,base,out),active in zip(panels,masks,strict=True)]

    def select(masks):
        viable = []
        for index,recipe in enumerate(recipes):
            m = measure(recipe,masks)
            if all(min(s['seed_deltas'])>=.001 for s in m):
                viable.append((min(s['token_saving'] for s in m),-index,recipe))
        return max(viable)[2] if viable else ('768_verify',False)

    full = [np.ones(len(f),dtype=bool) for f in groups]
    candidate = select(full)
    predictions = [p[2][('768_verify',False)].copy() for p in panels]
    policies = []
    for j in range(5):
        rule = select([g!=j for g in groups])
        policies.append(rule)
        for pred,(ids,base,options),group in zip(predictions,panels,groups,strict=True):
            held = group==j
            pred[held] = options[rule][held]
    doc = dict(created=utc(), registration_sha256=digest(REG), selected=candidate, fold_choices=policies,
        fitted=measure(candidate,full), trials={f'{name}-{extra}':measure((name,extra),full) for name,extra in recipes},
        held={label:early.projections.score(v,p[1]) for label,v,p in zip(early.PANELS,predictions,panels,strict=True)})
    write(OUT/'AUDIT.json',doc)
    print(json.dumps({k:v for k,v in doc.items() if k!='trials'},indent=2))


def run():
    doc = verify_inputs(REG,digest(REG))
    OUT.mkdir(exist_ok=True)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'AUDIT.json').exists():
            collect()
        analyze(doc)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().mode]()
