"""Fit marginal accuracy and generated-token costs of the semantic VERIFY gate."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest,write
from stochastic_voc.verify_budgeted import CAPS,ROOT,final_grade,verify_inputs
from stochastic_voc.verify_early_fit import metrics
from stochastic_voc.verify_gate_bridge import ORIGINAL
from stochastic_voc.verify_gate_fit import fold_assignment,ridge,standardize
from stochastic_voc.verify_shorter_fit import features
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


ACTIONS=(*CAPS,'RESTART','ORIGINAL')
OUTPUT=Path('artifacts/stochastic-verify-budgeted-v7')
ALPHAS=(12.,48.,96.)
PRICES=(0.,.0625,.125,.25,.5,1.,2.,4.)
MIN_GAINS=(-.06,-.025,0.,.01,.025)


def load(source):
    reg=ROOT/'REGISTRATION.json'
    plan=verify_inputs(reg,digest(reg))
    manifest=json.loads((source/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['training_only'] and not manifest['errors']
    assert manifest['registration_sha256']==digest(reg) and not manifest['confirmation_generated']
    saved=read_jsonl(source/'rollouts.jsonl')
    observations={r['state_id']:r for r in saved}
    bank=read_jsonl(Path(plan['source']))
    assert len(saved)==len(observations)==len(bank)==256
    adapter=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    rows=[]
    for item in bank:
        archive=State.from_dict(item['state'])
        observed=observations[archive.id]
        state=State.from_dict(observed['early'])
        assert state.reasoning==archive.reasoning[:16] and state.problem_id==archive.problem_id
        values={}
        for name,cap in CAPS.items():
            draws=observed['arms'][name]
            assert sorted(r['seed'] for r in draws)==plan['seeds']
            for r in draws:
                check,correction=final_grade(r['final']['text'],item['gold'],item['grader'])
                assert check.correct==r['correct'] and correction==r['repair']
                assert cap+len(r['final']['token_ids'])==r['full_tokens']
            values[name]=(float(np.mean([r['correct'] for r in draws])),
                          float(np.mean([r['full_tokens'] for r in draws])))
        orig_action=adapter.predict(archive,item['eligible'])[0]
        def old(action,prefix):
            draws=item['historical'][action]
            return float(np.mean([r['correct'] for r in draws])),prefix+float(np.mean([r['tokens'] for r in draws]))
        base=old(orig_action,256)
        values.update(RESTART=old('RESTART',16),ORIGINAL=(base[0],base[1]+16))
        rows.append(dict(state=state,weight=1.,x=features(state),allowed=item['eligible'],
                         actions=values,baseline=base))
    return rows,adapter.sha256


def fit(rows,alpha):
    x=np.asarray([r['x'] for r in rows])
    w=np.ones(len(rows))
    center,scale=standardize(x,w)
    x=np.c_[w,(x-center)/scale]
    gain,cost={},{}
    stop=np.asarray([r['actions']['STOP'][0] for r in rows])
    for action in ACTIONS:
        labels=np.asarray([r['actions'][action] for r in rows])
        gain[action]=ridge(x,labels[:,0]-stop,w,alpha).tolist()
        cost[action]=ridge(x,labels[:,1],w,alpha).tolist()
    return dict(mean=center.tolist(),scale=scale.tolist(),gain=gain,cost=cost)


def predict(model,state):
    x=np.r_[1.,(features(state)-model['mean'])/model['scale']]
    acts=ACTIONS if state.finish_reason=='length' else tuple(a for a in ACTIONS if a!='RESTART')
    if state.finish_reason=='eos':
        acts=('ORIGINAL',)
    return ({a:float(np.clip(x@model['gain'][a],-1,1)) for a in acts},
            {a:float(np.clip(x@model['cost'][a],len(state.reasoning),5400)) for a in acts})


def choose(estimate,recipe):
    gain,cost=estimate
    allowed={a:q for a,q in gain.items() if a=='STOP' or q>=recipe['minimum_gain']}
    if not allowed:
        return 'ORIGINAL'
    return max(allowed,key=lambda a:allowed[a]-recipe['price']*cost[a]/1024.)


def train(raw,output):
    if output.exists():
        raise FileExistsError(output)
    rows,checkpoint=load(raw)
    folds=fold_assignment(rows)
    menu,controls=[],{}
    for alpha in ALPHAS:
        oof={}
        for group in range(5):
            model=fit([r for i,r in enumerate(rows) if folds[i]!=group],alpha)
            oof.update({i:predict(model,r['state']) for i,r in enumerate(rows) if folds[i]==group})
        predictions=[oof[i][1] for i in range(len(rows))]
        controls[str(alpha)]={a:metrics(rows,[a]*len(rows),predictions) for a in ACTIONS}
        for price,minimum in product(PRICES,MIN_GAINS):
            recipe=dict(alpha=alpha,price=price,minimum_gain=minimum)
            choices=[choose(oof[i],recipe) for i in range(len(rows))]
            result=metrics(rows,choices,predictions)
            by_fold={}
            for g in range(5):
                indices=np.flatnonzero(folds==g)
                by_fold[str(g)]=metrics([rows[i] for i in indices],[choices[i] for i in indices],[predictions[i] for i in indices])
            menu.append(dict(recipe=recipe,metrics=result,folds=by_fold))
    pass_accuracy=[r for r in menu if r['metrics']['accuracy_difference']>=.001-1e-12]
    dual=[r for r in pass_accuracy if r['metrics']['output_saving']>=.5]
    if dual:
        key=lambda r:(-r['metrics']['accuracy'],r['metrics']['output'])
        selected=min(dual,key=key)
    elif pass_accuracy:
        selected=min(pass_accuracy,key=lambda r:(r['metrics']['output'],-r['metrics']['accuracy']))
    else:
        selected=min(menu,key=lambda r:(-r['metrics']['accuracy'],r['metrics']['output']))
    recipe=selected['recipe']
    write(output/'FROZEN.json',dict(utc=utc(),original_sha256=checkpoint,training_questions=len(rows),
         fit_code_sha256=digest(__file__),source_registration_sha256=digest(ROOT/'REGISTRATION.json'),
         source_rollouts_sha256=digest(raw/'rollouts.jsonl'),recipe=recipe,model=fit(rows,recipe['alpha']),
         measured_oof=selected['metrics'],oof_folds=selected['folds'],both_training_targets=len(dual),
         original_action_set=list(ACTIONS),confirmation_generated=False))
    write(output/'CROSS_FIT.json',dict(menu=menu,controls=controls))
    print(json.dumps(dict(selected=selected['metrics'],recipe=recipe,meeting_both=len(dual),
        control=controls[str(recipe['alpha'])])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    train(args.raw,args.output)
