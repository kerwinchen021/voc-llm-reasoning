"""Reproduce saved transition models, all choices, MC gates and ranking diagnostics."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scripts.advantage_design import PRICES
from scripts.advantage_policy import plan
from scripts.audit_compare_study import digest,require
from scripts.transition_gain_data import paired_items,historical_controls
from scripts.transition_gain_head import ACTIONS,counts,features,predict
from scripts.validate_nonlinear_gain import accuracy,minimum
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def value_metrics(new,values):
    truth=[];pred=[];ranks=[]
    for item,row in zip(new,values):
        observed=item['observed'];actions=list(observed)
        for a in actions:
            if a!='STOP':
                truth.append(observed[a][0]-observed['STOP'][0]);pred.append(row[a]['gain_over_stop'])
        for i,a in enumerate(actions):
            for b in actions[:i]:
                gap=observed[a][0]-observed[b][0]
                if abs(gap)<1e-12:continue
                estimate=row[a]['gain_over_stop']-row[b]['gain_over_stop']
                ranks.append(.5 if abs(estimate)<1e-12 else float(gap*estimate>0))
    return dict(gain_mse=float(np.mean((np.asarray(truth)-pred)**2)),
        unequal_outcome_action_pair_ranking_accuracy=float(np.mean(ranks)),
        unequal_outcome_pairs=len(ranks))


def model_objectives(model,items,priors,hidden):
    raw=features([r['state'] for r in items],priors,hidden,model['feature_mode'])
    mean,scale=raw.mean(0),raw.std(0);scale[scale<1e-6]=1.
    require(np.array_equal(mean,np.asarray(model['mean'])) and np.array_equal(scale,np.asarray(model['scale'])),
        'Feature standardizer includes other questions')
    x=np.clip((raw-mean)/scale,-6,6);maximum=0.
    for a in ACTIONS:
        prior=np.clip([r[a]['probability'] for r in priors],1e-4,1-1e-4)
        for label,condition,offset in [('correction',0,logit(prior)),('harm',1,logit(1-prior))]:
            n,y=counts(items,a,condition);ids=np.flatnonzero(n);design=np.c_[np.ones(len(ids)),x[ids]]
            head=model['heads'][a][label];coef=np.asarray(head['coefficients']);z=offset[ids]+design@coef
            penalty=np.full(len(coef),model['alpha']);penalty[0]=.25
            loss=float(np.sum(n[ids]*np.logaddexp(0,z)-y[ids]*z)+.5*np.dot(penalty,coef*coef))
            gradient=design.T@(n[ids]*expit(z)-y[ids])+penalty*coef
            require(abs(loss-head['objective'])<1e-8 and abs(np.max(np.abs(gradient))-head['gradient_max'])<1e-8
                and int(n.sum())==head['paired_binary_observations'] and int(y.sum())==head['conditional_successes'],
                'Saved conditional fit objective/paired counts differs')
            maximum=max(maximum,float(np.max(np.abs(gradient))))
    return maximum


def validate(public):
    public=Path(public);run=public/'run';root=Path('artifacts/advantage-voc-20261112/run')
    reg=json.loads((public/'REGISTRATION.json').read_text());r=json.loads((run/'REPORT.json').read_text())
    require(all(digest(k)==v for k,v in reg['model_source_sha256'].items())
        and all(digest(k)==v for k,v in reg['training_files_sha256'].items())
        and r['source_sha256']==digest('scripts/probe_transition_gain.py')
        and r['model_source_sha256']==digest('scripts/transition_gain_head.py')
        and not r['gpu_compute_started'] and not r['test_outcomes_read_by_probe'],'Changed locked training-only study')
    batches=read_jsonl(root/'training/resource-batches.jsonl')
    new=paired_items(json.loads((root/'training/new-training-items.json').read_text()),batches)
    priors=json.loads((root/'model/PRIOR_VALUES.json').read_text())[640:]
    hidden=np.load(root/'training/features.npy',allow_pickle=False)
    served=json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text())
    states=[State.from_dict(x['state']) for x in new];serving=[served[s.problem_id] for s in states]
    cost=json.loads((root/'model/resource-model.json').read_text());legacy,hashes=historical_controls(new)
    require(hashes==r['earlier_development_report_sha256'] and len(r['controls'])==209
        and r['controls'][-189:]==legacy,'A prior training control was dropped')
    max_delta=0.;scalars=0;choices=0;gradient_max=0.;diagnostics=[]
    for trial in r['trials']:
        folder=run/('candidate-'+str(trial['index']));folds=json.loads((folder/'FOLDS.json').read_text());saved=json.loads((folder/'OOF_PREDICTIONS.json').read_text())
        seen=[]
        for fold,membership in enumerate(folds):
            held=[i for i in range(256) if (i//8)%4==fold];ids=[i for i in range(256) if i not in held]
            held_ids=[states[i].problem_id for i in held];fit_ids=[states[i].problem_id for i in ids]
            model=json.loads((folder/f'fold-{fold}.json').read_text())
            require(membership['fitting_ids']==fit_ids==model['fitting_question_ids'] and membership['held_ids']==held_ids
                and not set(held_ids)&set(fit_ids) and len(ids)==192,'A whole-question fold leaks')
            gradient_max=max(gradient_max,model_objectives(model,[new[i] for i in ids],[priors[i] for i in ids],hidden[ids]))
            values=predict(model,[states[i] for i in held],[priors[i] for i in held],[serving[i] for i in held],hidden[held])
            for key,row in zip(held_ids,values):
                for a,v in row.items():
                    for name in ('probability','gain_over_stop','action_tokens','submitted_tokens','correction_given_stop_error','harm_given_stop_correct'):
                        if name in v:max_delta=max(max_delta,abs(v[name]-saved[key][a][name]));scalars+=1
            seen+=held_ids
        require(len(seen)==len(set(seen))==256,'Incomplete OOF bank')
        final=json.loads((folder/'head.json').read_text())
        require(final['fitting_question_ids']==[s.problem_id for s in states],'Wrong final training bank')
        gradient_max=max(gradient_max,model_objectives(final,new,priors,hidden))
        values=[saved[s.problem_id] for s in states]
        for point in trial['operating_points']:
            selected=[]
            for block in range(32):
                sl=slice(8*block,8*block+8);evidence=batches[12*block]
                aa,_,_=plan(values[sl],states[sl],cost,point['price'],prefix_seconds=evidence['prefix_wall_seconds'],feature_seconds=evidence['feature_stage']['wall_seconds'])
                selected+=aa
            require(selected==point['actions'],'Saved OOF plan differs');choices+=len(selected)
            quality=float(np.mean([x['observed'][a][0] for x,a in zip(new,selected)]))
            tokens=float(np.mean([len(x['state']['reasoning'])+1024*x['observed'][a][1] for x,a in zip(new,selected)]))
            require(abs(quality-point['mc_accuracy'])<1e-12 and abs(tokens-point['mc_full_generated_tokens'])<1e-9,'MC point differs')
        positive=[v for v in trial['operating_points'] if v['price']>0]
        baseline=r['controls']+trial['matched_controls']+[trial['operating_points'][0]]
        cap=r['reference']['mc_full_generated_tokens'];ours,base=accuracy(positive,cap),accuracy(baseline,cap)
        advantage=None if ours is None or base is None else 100*(ours-base)
        expected=trial['fixed512_token_cap_accuracy_advantage_pp']
        require((advantage is None)==(expected is None) and (advantage is None or abs(advantage-expected)<1e-9),'Same-cap gate differs')
        passes=advantage is not None and advantage>=2.
        for point,witness in zip(positive,trial['gate_witnesses']):
            minimum_tokens=minimum(baseline,point['mc_accuracy'])
            saving=None if minimum_tokens is None else 100*(1-point['mc_full_generated_tokens']/minimum_tokens)
            require((saving is None)==(witness['token_saving_percent'] is None)
                and (saving is None or abs(saving-witness['token_saving_percent'])<1e-8),'Equal-quality gate differs')
            passes|=saving is not None and saving>=5. and point['mc_accuracy']>=r['reference']['mc_accuracy']
        require(passes==trial['engineering_gate_passed'],'Development gate differs')
        diagnostics.append(dict(index=trial['index'],**value_metrics(new,values)))
    require(max_delta<1e-12 and choices==18432 and len(r['trials'])==8,'Incomplete serialized-prediction or choice replay')
    chosen=max(r['trials'],key=lambda t:(t['engineering_gate_passed'],t['training_token_frontier_score'],-t['index']))
    require(chosen['index']==r['selected_index'],'Selection rule differs')
    binding=json.loads(Path('examples/cohorts/advantage-replication-20261112/manifest.json').read_text())
    require(all(digest(k)==v for k,v in binding['inference_helper_sha256'].items()),'Historical A64/B64 engine changed')
    old=value_metrics(new,serving);selected=next(x for x in diagnostics if x['index']==r['selected_index'])
    return dict(status='passed',source_sha256=digest(__file__),fit_source_commit=subprocess.check_output(['git','rev-parse','709914e'],text=True).strip(),
        model_settings=8,fitted_fold_and_final_models=40,conditional_logistic_heads=320,
        prediction_scalars_reproduced=scalars,maximum_prediction_delta=max_delta,
        decisions_reproduced=choices,mc_operating_points_reproduced=72,development_gates_reproduced=8,
        passed_gate_count=sum(t['engineering_gate_passed'] for t in r['trials']),maximum_optimizer_gradient=gradient_max,
        baseline_value_diagnostics=old,selected_value_diagnostics=selected,all_value_diagnostics=diagnostics,
        selected_gain_mse_reduction_percent=100*(1-selected['gain_mse']/old['gain_mse']),
        deployed=False,new_gpu_started=False,test_outcomes_used=False,historical_tests_precede_registration=True,
        files={p.relative_to(public).as_posix():digest(p) for p in sorted(run.rglob('*')) if p.is_file()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',default='artifacts/transition-gain-development-20261112');a=p.parse_args();r=validate(a.public)
    (Path(a.public)/'VALIDATION.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:r[k] for k in ('status','maximum_prediction_delta','passed_gate_count','selected_gain_mse_reduction_percent')}))
