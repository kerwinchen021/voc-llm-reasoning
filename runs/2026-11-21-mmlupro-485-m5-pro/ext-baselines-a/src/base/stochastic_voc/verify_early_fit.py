"""Fit a cost-aware scheduler from the first 32 native thinking tokens."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_early import ROOT, verify_inputs
from stochastic_voc.verify_gate_bridge import ORIGINAL
from stochastic_voc.verify_gate_fit import fold_assignment, ridge, standardize
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State, features, verification


VARIANTS = ('STOP','CONTINUE','VERIFY','VERIFY_BAD','RESTART','ORIGINAL')
OUTPUT = Path('artifacts/stochastic-verify-early-v5')
ALPHAS = (12.,48.)
PRICES = (0.,.0625,.125,.25,.5,1.,2.,4.)
FLOORS = (-.15,-.08,-.03,0.,.025)
MARGINS = (-.025,0.,.025)


def vector(state):
    claim = verification(state.text)
    return np.asarray(features(state)+[float(claim is not None and claim['valid']),
        np.log1p(state.question.count('?')),np.log1p(state.text.count('.')+state.text.count(','))])


def estimate(model,state):
    row = np.r_[1.,(vector(state)-model['mean'])/model['scale']]
    if state.finish_reason == 'eos':
        actions = ('ORIGINAL',)
    else:
        actions = [a for a in VARIANTS if a != 'RESTART' or state.finish_reason == 'length']
    gain = {a:float(np.clip(row@model['quality'][a],-1.,1.)) for a in actions}
    cost = {a:float(np.clip(row@model['tokens'][a],len(state.reasoning),5200.)) for a in actions}
    return gain,cost


def choose(forecast,recipe):
    gain,cost=forecast
    candidates={a:d for a,d in gain.items() if a=='ORIGINAL' or d>=recipe['min_gain']}
    return max(candidates,key=lambda a:candidates[a]-recipe['price']*cost[a]/1024.
               -(recipe['verify_margin'] if a.startswith('VERIFY') else 0.))


def load(raw):
    reg = ROOT/'REGISTRATION.json'
    p = verify_inputs(reg,digest(reg))
    manifest = json.loads((raw/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['training_only'] and not manifest['errors']
    assert manifest['registration_sha256']==digest(reg) and not manifest['confirmation_generated']
    observations = read_jsonl(raw/'rollouts.jsonl')
    states = {r['state_id']:r for r in observations}
    history = read_jsonl(Path(p['source']))
    assert len(states)==len(observations)==len(history)==p['questions']
    adapter = FrozenQAdapter(ORIGINAL,expected_sha256=p['sha256'][str(ORIGINAL)])
    rows = []
    for source in history:
        old = State.from_dict(source['state'])
        episode = states[old.id]
        start,next_state = (State.from_dict(episode[k]) for k in ('early','advanced'))
        assert start.reasoning==old.reasoning[:32] and next_state.reasoning==old.reasoning[:128]
        available_check = verification(next_state.text)
        new = episode['actions']
        assert set(new)==({'STOP','CONTINUE','VERIFY'} if available_check else {'STOP','CONTINUE'})
        for a,result in new.items():
            observed = grade_answer(result['continuation']['text'],source['gold'],source['grader'])
            assert result['correct']==observed.correct and result['full_tokens']==(
                len(result['continuation']['token_ids'])+(32 if a=='STOP' else 128))
        greedy = adapter.predict(old,source['eligible'])[0]
        def legacy(action,prefix):
            outcomes = source['historical'][action]
            return float(np.mean([r['correct'] for r in outcomes])),prefix+float(np.mean([r['tokens'] for r in outcomes]))
        baseline = legacy(greedy,256)
        actions = {a:(float(r['correct']),r['full_tokens']) for a,r in new.items()}
        actions.setdefault('VERIFY',actions['CONTINUE'])
        actions['VERIFY_BAD'] = (actions['VERIFY'] if available_check and not available_check['valid']
                                 else actions['CONTINUE'])
        actions.update(RESTART=legacy('RESTART',32),ORIGINAL=(baseline[0],baseline[1]+32))
        rows.append(dict(state=start,allowed=source['eligible'],weight=source['sample_weight'],x=vector(start),
                         actions=actions,baseline=baseline,verify_eligible=available_check is not None))
    return rows,adapter.sha256


def fit(rows,alpha):
    weights=np.asarray([r['weight'] for r in rows])
    x=np.asarray([r['x'] for r in rows])
    mean,scale=standardize(x,weights)
    design=np.c_[np.ones(len(x)),(x-mean)/scale]
    quality,tokens={},{}
    for a in VARIANTS:
        y=np.asarray([r['actions'][a] for r in rows])
        gain=y[:,0]-[r['baseline'][0] for r in rows]
        quality[a]=ridge(design,gain,weights,alpha).tolist()
        tokens[a]=ridge(design,y[:,1],weights,60.).tolist()
    return dict(mean=mean.tolist(),scale=scale.tolist(),quality=quality,tokens=tokens)


def metrics(rows,picks,predictions):
    w=np.asarray([r['weight'] for r in rows])
    base=np.asarray([r['baseline'] for r in rows])
    result=np.asarray([r['actions'][a] for r,a in zip(rows,picks,strict=True)])
    pred=np.asarray([c[a] for c,a in zip(predictions,picks,strict=True)])
    acc,tokens=np.average(result,axis=0,weights=w)
    ref_acc,ref_tokens=np.average(base,axis=0,weights=w)
    return dict(accuracy=float(acc),reference_accuracy=float(ref_acc),accuracy_difference=float(acc-ref_acc),
        output=float(tokens),reference_output=float(ref_tokens),output_saving=float(1-tokens/ref_tokens),
        selected_token_wape=float(np.dot(w,np.abs(pred-result[:,1]))/np.dot(w,result[:,1])),
        choices=dict(Counter(picks)))


def train(raw,output):
    if output.exists():
        raise FileExistsError(output)
    rows,original=load(raw)
    folds=fold_assignment(rows)
    menu,controls=[],{}
    for alpha in ALPHAS:
        estimates={}
        for fold in range(5):
            model=fit([r for i,r in enumerate(rows) if folds[i]!=fold],alpha)
            estimates.update({i:estimate(model,r['state']) for i,r in enumerate(rows) if folds[i]==fold})
        predictions=[estimates[i][1] for i in range(len(rows))]
        controls[str(alpha)]={a:metrics(rows,[a]*len(rows),predictions) for a in VARIANTS}
        for price,floor,margin in product(PRICES,FLOORS,MARGINS):
            recipe=dict(alpha=alpha,price=price,min_gain=floor,verify_margin=margin)
            decisions=[choose(estimates[i],recipe) for i in range(len(rows))]
            menu.append(dict(recipe=recipe,metrics=metrics(rows,decisions,predictions)))
    passing=[r for r in menu if r['metrics']['accuracy_difference']>=.001-1e-12]
    selected=(min(passing,key=lambda r:(r['metrics']['output'],-r['metrics']['accuracy']))
              if passing else min(menu,key=lambda r:(-r['metrics']['accuracy'],r['metrics']['output'])))
    recipe=selected['recipe']
    write(output/'FROZEN.json',dict(created_utc=utc(),training_questions=len(rows),original_sha256=original,
        training_registration_sha256=digest(ROOT/'REGISTRATION.json'),training_rollout_sha256=digest(raw/'rollouts.jsonl'),
        recipe=recipe,model=fit(rows,recipe['alpha']),out_of_fold=selected['metrics'],
        recipe_count_above_accuracy_floor=len(passing),confirmation_generated=False,
        causal_state='32-token original thinking prefix',available_variants=list(VARIANTS)))
    write(output/'CROSS_FIT.json',dict(menu=menu,controls=controls,
        folds={r['state'].problem_id:int(f) for r,f in zip(rows,folds,strict=True)}))
    print(json.dumps(dict(selected=selected,passing=len(passing),verify_eligible=sum(r['verify_eligible'] for r in rows),
                          controls=controls[str(recipe['alpha'])])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    train(args.raw,args.output)
