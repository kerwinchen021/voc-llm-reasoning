"""Recompute the single mean-gain ablation without changing its predictions."""
import json,subprocess
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.mean_gain_control import fit,predict
from scripts.mean_gain_data import historical_controls,paired_items
from scripts.advantage_policy import plan
from scripts.validate_nonlinear_gain import accuracy,minimum
from scripts.validate_transition_gain import value_metrics
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def validate():
    public=Path('artifacts/mean-gain-control-20261112');root=Path('artifacts/advantage-voc-20261112/run');run=public/'run'
    reg=json.loads((public/'REGISTRATION.json').read_text());report=json.loads((run/'REPORT.json').read_text())
    require(all(digest(k)==v for k,v in reg['source_sha256'].items()) and len(report['trials'])==1,'Changed fixed ablation')
    require(all(digest(root/k)==v for k,v in report['fitting_input_sha256'].items()),'Training inputs changed')
    batches=read_jsonl(root/'training/resource-batches.jsonl');new=paired_items(json.loads((root/'training/new-training-items.json').read_text()),batches)
    priors=json.loads((root/'model/PRIOR_VALUES.json').read_text())[640:];hidden=np.load(root/'training/features.npy')
    frozen=json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text());states=[State.from_dict(r['state']) for r in new];serving=[frozen[s.problem_id] for s in states]
    cost=json.loads((root/'model/resource-model.json').read_text());past,hashes=historical_controls(new)
    require(report['earlier_development_report_sha256']==hashes and len(report['controls'])==281 and report['controls'][-261:]==past,'Dropped previous controls')
    folder=run/'candidate-0';folds=json.loads((folder/'FOLDS.json').read_text());saved=json.loads((folder/'OOF_PREDICTIONS.json').read_text());scalars=0;maximum=0.
    for fold,proof in enumerate(folds):
        ids=[i for i in range(256) if (i//8)%4!=fold];held=[i for i in range(256) if (i//8)%4==fold]
        model=json.loads((folder/f'fold-{fold}.json').read_text());expected=fit([new[i] for i in ids],[priors[i] for i in ids],hidden[ids])
        require(model==expected and proof['fitting_ids']==model['fitting_question_ids']
            and proof['held_ids']==[states[i].problem_id for i in held],'Wrong held-out mean estimate')
        values=predict(model,[states[i] for i in held],[priors[i] for i in held],[serving[i] for i in held],hidden[held])
        for i,row in zip(held,values):
            for action,v in row.items():
                for key in ('probability','gain_over_stop','action_tokens','submitted_tokens'):
                    maximum=max(maximum,abs(v[key]-saved[states[i].problem_id][action][key]));scalars+=1
    require(json.loads((folder/'head.json').read_text())==fit(new,priors,hidden),'Final mean parameters differ')
    values=[saved[s.problem_id] for s in states];trial=report['trials'][0];decisions=0
    for point in trial['operating_points']:
        aa=[]
        for b in range(32):
            sl=slice(8*b,8*b+8);e=batches[12*b]
            actions,_,_=plan(values[sl],states[sl],cost,point['price'],prefix_seconds=e['prefix_wall_seconds'],feature_seconds=e['feature_stage']['wall_seconds']);aa+=actions
        require(aa==point['actions'],'Mean-only plan differs');decisions+=len(aa)
        quality=np.mean([r['observed'][a][0] for r,a in zip(new,aa)]);tokens=np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(new,aa)])
        require(abs(quality-point['mc_accuracy'])<1e-12 and abs(tokens-point['mc_full_generated_tokens'])<1e-9,'Mean MC score differs')
    positive=[p for p in trial['operating_points'] if p['price']>0];baseline=report['controls']+trial['matched_controls']+[trial['operating_points'][0]]
    cap=report['reference']['mc_full_generated_tokens'];advantage=100*(accuracy(positive,cap)-accuracy(baseline,cap))
    require(abs(advantage-trial['fixed512_token_cap_accuracy_advantage_pp'])<1e-10,'Same-token gate differs')
    passes=advantage>=2.
    for point,witness in zip(positive,trial['gate_witnesses']):
        t=minimum(baseline,point['mc_accuracy']);saving=None if t is None else 100*(1-point['mc_full_generated_tokens']/t)
        require((saving is None)==(witness['token_saving_percent'] is None) and (saving is None or abs(saving-witness['token_saving_percent'])<1e-8),'Equal-quality gate differs')
        passes|=saving is not None and saving>=5. and point['mc_accuracy']>=report['reference']['mc_accuracy']
    require(passes==trial['engineering_gate_passed'] and maximum==0. and decisions==2304 and scalars==6144,'Incomplete mean control validation')
    return dict(status='passed',source_sha256=digest(__file__),fit_source_commit=subprocess.check_output(['git','rev-parse','363aa79'],text=True).strip(),
        settings=1,models_reproduced=5,prediction_scalars_reproduced=scalars,maximum_prediction_difference=maximum,
        decisions_reproduced=decisions,mc_points_reproduced=9,gate_passed=passes,baseline_operating_points=len(baseline),
        value_diagnostics=value_metrics(new,values),new_gpu_started=False,new_serving_results=False,deployed=False,
        files={p.relative_to(public).as_posix():digest(p) for p in sorted(run.rglob('*')) if p.is_file()})


if __name__=='__main__':
    r=validate();Path('artifacts/mean-gain-control-20261112/VALIDATION.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({k:r[k] for k in ('status','maximum_prediction_difference','gate_passed')}))
