"""Test bounded restarts after an invalid VERIFY answer on the older MathQA questions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from stochastic_voc import mathqa_earlier_cap_development as early
from stochastic_voc import mathqa_lower_cap_development as lower
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs


OUT = early.OUTPUT.with_name('stochastic-mathqa-invalid-verify-cascade-v1-development')
REG = OUT/'REGISTRATION.json'
MENU = ('reference','verify_768_else_restart','verify_640_else_restart')


def register():
    OUT.mkdir(exist_ok=True)
    if REG.exists():
        raise FileExistsError(REG)
    files=(early.REG,early.OUTPUT/'AUDIT.json',lower.REG,Path(__file__),Path(early.__file__),Path(lower.__file__))
    assert not (lower.OUTPUT/'AUDIT.json').exists()
    write(REG,dict(locked=utc(),menu=MENU,sha256={str(f):digest(f) for f in files},
        rule='First execute bounded VERIFY. A non-option or missing answer triggers an independent '
             'bounded RESTART on the same public question. Charge the prefix, VERIFY and any RESTART. '
             'Retain every valid VERIFY result. Evaluate older panels only.',
        selection='Both seeds of both panels must improve at least 0.1 percentage points over Original70. '
                  'Among passing choices select highest minimum token reduction, and evaluate held question '
                  'folds. Full-path timing requires a future live run.'))


def frame(label):
    _,seeds,_ = early.development.history(label)
    ids,original,paths = early.panel(label)
    position = {q:i for i,q in enumerate(ids)}
    common = paths[:,:,early.FULL_MENU.index((768,'verify'))]
    by_cap = {}
    for cap,root,pattern in ((768,early.OUTPUT,f'{label}-768-*.json'),(640,lower.OUTPUT,f'{label}-*.json')):
        policy = common.copy()
        invalid=rescued=extra=0
        files = sorted(root.glob(pattern))
        assert files
        for p in files:
            batch = json.loads(p.read_text())
            reg, key = (early.REG,'sha256') if cap==768 else (lower.REG,'registration_sha256')
            assert batch[key]==digest(reg)
            for entry in batch['records']:
                q = entry['id'] if cap==768 else entry['problem_id']
                i,j = position[q],seeds.index(entry['seed'])
                if cap==768:
                    v,r = (entry['answers'][name] for name in ('verify','restart'))
                    verify, restart,spent = v['branch'],r['branch'],v['tokens']
                    hit = v['correct']
                else:
                    v,r = (entry['scores'][name] for name in ('verify','restart'))
                    verify,restart,spent = v['actual'],r['actual'],v['budget']
                    hit = v['hit']
                if verify['accepted'] is None:
                    assert not hit
                    invalid += 1
                    hit = restart['correct']
                    paid = restart['tokens']
                    rescued += int(hit)
                    extra += paid
                    spent += paid
                policy[i,j] = hit,spent
        by_cap[cap] = dict(values=policy, invalid=invalid, rescued=rescued, extra=extra,
                          hashes={str(f):digest(f) for f in files})
    return ids,original,common,by_cap


def audit():
    verify_inputs(REG,digest(REG))
    completed = json.loads((lower.OUTPUT/'AUDIT.json').read_text())
    assert completed['registration_sha256']==digest(lower.REG)
    data = [frame(label) for label in early.PANELS]
    raised = []
    folds = []
    for ids,base,ref,caps in data:
        raised.append((base,dict(zip(MENU,(ref,caps[768]['values'],caps[640]['values']),strict=True))))
        folds.append(np.asarray([int.from_bytes(sha256(f'{OUT.name}|{q}'.encode()).digest()[:4],'big')%5 for q in ids]))

    def evaluate(key,masks):
        return [early.projections.score(variants[key][m],base[m])
                for (base,variants),m in zip(raised,masks,strict=True)]

    def choose(masks):
        eligible = []
        for key in MENU:
            rows = evaluate(key,masks)
            if all(min(r['seed_deltas'])>=.001 for r in rows):
                eligible.append((min(r['token_saving'] for r in rows),key))
        return max(eligible,key=lambda r:r[0],default=(0.,'reference'))[1]

    assigned = [v['reference'].copy() for _,v in raised]
    recipes = {}
    for fold in range(5):
        rules = [f!=fold for f in folds]
        recipe = recipes[fold] = choose(rules)
        for i,(_,variants) in enumerate(raised):
            assigned[i][~rules[i]] = variants[recipe][~rules[i]]
    complete = [np.ones(len(f),dtype=bool) for f in folds]
    answer = dict(created=utc(), lower_cap_audit_sha256=digest(lower.OUTPUT/'AUDIT.json'),
        registration_sha256=digest(REG), selected=choose(complete), fold_choices=recipes,
        values={key:dict(zip(early.PANELS,evaluate(key,complete),strict=True)) for key in MENU},
        out_of_fold={label:early.projections.score(v,frame[0]) for label,v,frame in zip(early.PANELS,assigned,raised,strict=True)},
        rescue_counts={label:{c:{k:v for k,v in item.items() if k!='values'} for c,item in panel[3].items()}
                       for label,panel in zip(early.PANELS,data,strict=True)})
    write(OUT/'AUDIT.json',answer)
    print(json.dumps({k:v for k,v in answer.items() if k!='rescue_counts'},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('register','audit'))
    {'register':register,'audit':audit}[parser.parse_args().mode]()
