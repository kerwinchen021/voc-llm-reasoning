"""Measure shorter CONTINUE actions while holding the original Q decision fixed."""

import argparse
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import mathqa_validation_extension_online as extension
from stochastic_voc import mathqa_budgeted_cascade_development as dev
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest,write
from stochastic_voc.verify_budgeted_online import original_actions
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed
from voc_controller.state import State,eligible,verification


OUT = dev.OUT.with_name('stochastic-mathqa-continuation-depth-v1-development-metal')
REG = dev.REG.parent.with_name('mathqa-continuation-depth-v1-development')/'REGISTRATION.json'
DEPTHS = (256,384)
GATES = ('all','option_witness','q_margin_0.025','q_margin_0.05')


class ShortContinuation(extension.prior.AnswerCap):
    def __init__(self,backend,depth):
        super().__init__(backend,640)
        self.depth = depth

    def generate_many(self,requests):
        selected = [(r[0],min(r[1],self.depth),*r[2:]) if r[3] and r[1]==512 else r for r in requests]
        return super().generate_many(selected)


def register():
    if REG.exists():
        raise FileExistsError(REG)
    live = json.loads((extension.OUTPUT/'manifest.json').read_text())
    assert live['status']=='running' and not (extension.OUTPUT/'AUDIT.json').exists()
    old = verify_inputs(dev.REG,digest(dev.REG))
    assert old['projected_omission_thresholds']
    source = json.loads((dev.OUT/'AUDIT.json').read_text())
    assert source['selected']==['640_cascade',True]
    paths = (Path(__file__),extension.REG,dev.REG,dev.OUT/'AUDIT.json',Path(dev.__file__),Path(extension.__file__))
    REG.parent.mkdir(exist_ok=True)
    write(REG,dict(locked=utc(), current_independent_states=live['states'], depths=DEPTHS, gates=GATES,
        design='On paid native reasoning states from the two earlier panels, retain the original Q controller '
               'decision and select only those with CONTINUE on the non-program path. Generate new 256- and '
               '384-token continuations with the same sampling interface and complete them with the existing '
               '640-token answer policy including bounded VERIFY and conditional RESTART. Charge the original '
               'prefix and every new action. No outcomes from the 896-question run enter fitting or selection.',
        selection='Compare caps with simple gates using only the native prefix. Retain +0.1 pp or more on each '
                  'seed of each source panel. Rank by the smaller token saving and report held question folds.',
        sha256={str(p):digest(p) for p in paths}))


def source_panel(label, templates):
    parent = json.loads(dev.REG.read_text())
    qids,base,scores = dev.score_panel(label,parent,templates)
    anchor = scores[('640_cascade',True)]
    positions = {q:i for i,q in enumerate(qids)}
    cohort,seeds,raw = dev.early.development.history(label)
    targets = [r for r in raw if r['raw']['action']=='CONTINUE' and
               anchor[positions[r['problem_id']],seeds.index(r['seed']),1]>0]
    return qids,base,anchor,seeds,targets


def terminal(backend, cases):
    table = []
    needed = []
    for row,problem in cases:
        answer = row['raw'].get('answer')
        route = dict(grade=row['correct'],tokens=row['output_tokens'],verify=None,restart=None)
        if answer and answer['finish_reason']=='length' and len(answer['token_ids'])==640:
            cap = extension.late_input(row,problem,backend,640)
            if cap['option']:
                route['grade'] = extension.prior.short.score(problem,cap['option'])
            else:
                needed.append((route,row,problem,cap))
        table.append(route)
    verify = dev.late.pursue(backend,[(r,p,c) for _,r,p,c in needed],'verify') if needed else []
    retry = []
    for (entry,row,problem,cap),v in zip(needed,verify,strict=True):
        assert extension.prior.short.score(problem,v['accepted'] or '')==v['correct']
        entry.update(verify=v,grade=v['correct'],tokens=entry['tokens']+v['tokens'])
        if v['accepted'] is None:
            retry.append((entry,row,problem,cap))
    restart = dev.late.pursue(backend,[(r,p,c) for _,r,p,c in retry],'restart') if retry else []
    for (entry,_,problem,_),r in zip(retry,restart,strict=True):
        assert extension.prior.short.score(problem,r['accepted'] or '')==r['correct']
        entry.update(restart=r,grade=r['correct'],tokens=entry['tokens']+r['tokens'])
    return table


def collect():
    templates = dev.early.projections.verified_projections()
    for label in dev.early.PANELS:
        *_,seeds,records = source_panel(label,templates)
        path = dev.late.old.REG if label=='old400' else dev.late.earlier.REG
        backend,_,bank = extension.prior.factory.backend_for(path,verify_inputs(path,digest(path)))
        for i in range(0,len(records),8):
            dest = OUT/f'{label}-{i//8:03d}.json'
            batch = records[i:i+8]
            ids = [[r['problem_id'],r['seed']] for r in batch]
            if dest.exists():
                data = json.loads(dest.read_text())
                assert data['lock']==digest(REG) and data['ids']==ids
                continue
            states = [State.from_dict(r['original_state']) for r in batch]
            specs = {j:(s,'CONTINUE',r['raw']['seed'],bank[s.problem_id]) for j,(s,r) in enumerate(zip(states,batch,strict=True))}
            order = list(DEPTHS)
            random.Random(derived_seed(seeds[0],str(i),REG.parent.name+label)).shuffle(order)
            results = {}
            for depth in order:
                stamp = perf_counter()
                raw = original_actions(ShortContinuation(backend,depth),specs)
                rows = []
                for j,(s,old) in enumerate(zip(states,batch,strict=True)):
                    new = raw[j]
                    assert len(new['continuation']['token_ids'])<=depth
                    row = dict(problem_id=s.problem_id,seed=old['seed'],original_state=s.to_dict(),raw=new,
                               output_tokens=len(s.reasoning)+new['cost']['generated_tokens'],correct=new['correct'])
                    rows.append((row,bank[s.problem_id]))
                scores=terminal(backend,rows)
                results[depth]=dict(seconds=perf_counter()-stamp, outcomes=scores, raw=[r['raw'] for r,_ in rows])
            dev.late.old.atomic(dest,dict(ids=ids,order=order,lock=digest(REG),arms=results))
            print(json.dumps(dict(panel=label,states=i+len(batch),target=len(records))),flush=True)


def state_gates(row,problem,router):
    state = State.from_dict(row['original_state'])
    action,values,_,_ = router.predict(state,eligible(state,512,4096))
    assert action=='CONTINUE' and 'STOP' in values
    gap = values['CONTINUE']-values['STOP']
    check = verification(state.text)
    choices = {Fraction(a) for a in dev.late.archive.numeric_choices(problem['question']).values()}
    witness = bool(check and check['valid'] and Fraction(check['computed_left']) in choices)
    return dict(all=True,option_witness=witness,**{'q_margin_0.025':gap<=.025,'q_margin_0.05':gap<=.05})


def audit():
    active = json.loads(extension.REG.read_text())['original']
    router = FrozenQAdapter(active['path'],expected_sha256=active['sha256'])
    templates = dev.early.projections.verified_projections()
    frames,counts = [],{}
    for label in dev.early.PANELS:
        qids,base,anchor,seeds,records = source_panel(label,templates)
        pos = {q:i for i,q in enumerate(qids)}
        cohort,_,_ = dev.early.development.history(label)
        bank = {r['id']:r for r in dev.early.read_jsonl(cohort)}
        features = {(r['problem_id'],r['seed']):state_gates(r,bank[r['problem_id']],router) for r in records}
        options = {'reference':anchor,**{f'{cap}_{gate}':anchor.copy() for cap in DEPTHS for gate in GATES}}
        seen = set()
        for p in sorted(OUT.glob(f'{label}-*.json')):
            block = json.loads(p.read_text())
            assert block['lock']==digest(REG)
            for i,(q,seed) in enumerate(block['ids']):
                assert (q,seed) not in seen
                seen.add((q,seed))
                for c in DEPTHS:
                    outcome = block['arms'][str(c)]['outcomes'][i]
                    for g,s in features[q,seed].items():
                        if s:
                            options[f'{c}_{g}'][pos[q],seeds.index(seed)] = outcome['grade'],outcome['tokens']
        assert seen==set(features)
        counts[label]=len(seen)
        f = np.asarray([int.from_bytes(sha256(f'continuation-depth|{q}'.encode()).digest()[:4],'big')%5 for q in qids])
        frames.append((base,options,f))

    def measure(k,masks):
        return [dev.early.projections.score(v[k][use],r[use]) for (r,v,_),use in zip(frames,masks,strict=True)]

    def choose(masks):
        candidates = [(k,measure(k,masks)) for k in frames[0][1]]
        allowed = [(min(v['token_saving'] for v in rows),k) for k,rows in candidates if all(min(v['seed_deltas'])>=.001 for v in rows)]
        return max(allowed,default=(0.,'reference'))[1]

    everyone = [np.ones(len(f),dtype=bool) for _,_,f in frames]
    selected = choose(everyone)
    held = [p[1]['reference'].copy() for p in frames]
    choices = []
    for k in range(5):
        rule = choose([f!=k for _,_,f in frames])
        choices.append(rule)
        for x,(_,v,f) in zip(held,frames,strict=True):
            x[f==k] = v[rule][f==k]
    out = dict(created=utc(), registration_sha256=digest(REG), continued_states=counts, chosen=selected,
        fitted=measure(selected,everyone), all={k:measure(k,everyone) for k in frames[0][1]}, fold_choices=choices,
        held={k:dev.early.projections.score(x,p[0]) for k,x,p in zip(dev.early.PANELS,held,frames,strict=True)})
    write(OUT/'AUDIT.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='all'},indent=2))


def run():
    verify_inputs(REG,digest(REG))
    OUT.mkdir(exist_ok=True)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'AUDIT.json').exists():
            collect()
        audit()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().mode]()
