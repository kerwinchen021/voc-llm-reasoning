"""Reproduce all development predictions and engineering gates from saved heads."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.nonlinear_gain_head import predict
from scripts.train_restart_risk import cached
from scripts.probe_nonlinear_gain import observed_point


def accuracy(points,cap):
    best=max([r['mc_accuracy'] for r in points if r['mc_full_generated_tokens']<=cap+1e-10],default=None)
    for i,p in enumerate(points):
        for q in points[:i]:
            delta=p['mc_full_generated_tokens']-q['mc_full_generated_tokens']
            if abs(delta)<1e-10:continue
            w=(cap-q['mc_full_generated_tokens'])/delta
            if 0<=w<=1:
                value=w*p['mc_accuracy']+(1-w)*q['mc_accuracy']
                best=value if best is None else max(best,value)
    return best


def minimum(points,target):
    best=min([r['mc_full_generated_tokens'] for r in points if r['mc_accuracy']>=target],default=None)
    for i,p in enumerate(points):
        for q in points[:i]:
            delta=p['mc_accuracy']-q['mc_accuracy']
            if abs(delta)<1e-12:continue
            w=(target-q['mc_accuracy'])/delta
            if 0<=w<=1:
                value=w*p['mc_full_generated_tokens']+(1-w)*q['mc_full_generated_tokens']
                best=value if best is None else min(best,value)
    return best


def validate(public):
    public=Path(public);root=Path('artifacts/advantage-voc-20261112/run');run=public/'run-2';r=json.loads((run/'REPORT.json').read_text())
    reg=json.loads((public/'REGISTRATION.json').read_text());amend=json.loads((public/'COMPATIBILITY_AMENDMENT.json').read_text())
    require(r['source_sha256']==reg['source_sha256']['scripts/probe_nonlinear_gain.py']==digest('scripts/probe_nonlinear_gain.py')
        and r['model_source_sha256']==amend['source_sha256_after']==digest('scripts/nonlinear_gain_head.py')
        and len(r['trials'])==8 and not r['gpu_compute_started'] and not r['test_outcomes_read_by_probe'],'Changed registered development')
    new=json.loads((root/'training/new-training-items.json').read_text());old=cached();items=old+new
    priors=json.loads((root/'model/PRIOR_VALUES.json').read_text());h=np.r_[np.load(root/'model/old-features.npy'),np.load(root/'training/features.npy')]
    served=json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text());delta=0.;checked=0
    for trial in r['trials']:
        folder=run/('candidate-'+str(trial['index']));folds=json.loads((folder/'FOLDS.json').read_text());saved=json.loads((folder/'OOF_PREDICTIONS.json').read_text());held_ids=[]
        for fold,meta in enumerate(folds):
            ids=[640+i for i in range(256) if (i//8)%4==fold];held=[items[i]['state']['problem_id'] for i in ids]
            expected_fit=[x['state']['problem_id'] for i,x in enumerate(items) if i not in ids]
            require(meta['held_ids']==held and meta['fitting_ids']==expected_fit and not set(held)&set(expected_fit),'Question leakage in a fold')
            held_ids+=held;model=json.loads((folder/f'fold-{fold}.json').read_text())
            values=predict(model,[items[i]['state'] for i in ids],[priors[i] for i in ids],[served[k] for k in held],h[ids])
            for key,row in zip(held,values):
                for a,value in row.items():
                    for name in ('probability','gain_over_stop','action_tokens','submitted_tokens'):
                        delta=max(delta,abs(value[name]-saved[key][a][name]));checked+=1
        require(len(set(held_ids))==256 and len(held_ids)==256,'Incomplete new-question OOF')
        for row in trial['operating_points']:
            expected=observed_point(new,row['actions'])
            require(all(abs(row[k]-v)<1e-10 for k,v in expected.items()),'Training MC point differs')
        positive=[v for v in trial['operating_points'] if v['price']>0]
        baseline=r['controls']+trial['matched_controls']+[trial['operating_points'][0]]
        cap=r['reference']['mc_full_generated_tokens'];ours=accuracy(positive,cap);base=accuracy(baseline,cap)
        advantage=None if ours is None or base is None else 100*(ours-base)
        require(advantage is not None and abs(advantage-trial['fixed512_token_cap_accuracy_advantage_pp'])<1e-10,'Same-cap gate differs')
        passes=advantage>=2.
        for row,witness in zip(positive,trial['gate_witnesses']):
            cost=minimum(baseline,row['mc_accuracy']);saving=None if cost is None else 100*(1-row['mc_full_generated_tokens']/cost)
            require(saving is not None and abs(saving-witness['token_saving_percent'])<1e-9,'Equal-quality gate differs')
            passes|=saving>=5. and row['mc_accuracy']>=r['reference']['mc_accuracy']
        require(passes==trial['engineering_gate_passed'],'Engineering gate differs')
    require(delta<1e-12,'Serialized nonlinear predictions differ')
    chosen=max(r['trials'],key=lambda v:(v['engineering_gate_passed'],v['training_token_frontier_score'],-v['index']))
    require(chosen['index']==r['selected_index'] and chosen['engineering_gate_passed']==r['engineering_gate_passed'],'Selection differs')
    # Do not alter any original A64/B64 inference helper or model during development.
    binding=json.loads(Path('examples/cohorts/advantage-replication-20261112/manifest.json').read_text())
    require(all(digest(k)==v for k,v in binding['inference_helper_sha256'].items()),'Frozen paid inference source changed')
    return dict(status='passed',source_sha256=digest(__file__),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        candidates=8,folds=32,new_questions=256,prediction_scalars_reproduced=checked,maximum_prediction_delta=delta,
        mc_operating_points_reproduced=72,engineering_gates_reproduced=8,passed_gate_count=sum(v['engineering_gate_passed'] for v in r['trials']),
        deployed=False,new_gpu_started=False,test_outcomes_used=False,
        files={p.relative_to(public).as_posix():digest(p) for p in sorted(run.rglob('*')) if p.is_file()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',default='artifacts/nonlinear-gain-development-20261112');a=p.parse_args();r=validate(a.public)
    (Path(a.public)/'VALIDATION.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:r[k] for k in ('status','candidates','maximum_prediction_delta','passed_gate_count')}))
