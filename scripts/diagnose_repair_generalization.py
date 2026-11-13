"""Training-only diagnosis of paired-label support and fit/OOF forecasts.

This is post-hoc description, not a new selector or a registered gate. It never
reads the currently running frozen-confirmation bank and launches no GPU work.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import spearmanr
from scripts.audit_compare_study import digest,require
from scripts.paired_repair_head import paired_counts
from voc_controller.pipeline import read_jsonl


def probability_scores(predicted,success,trials):
    p,s,t=[np.asarray(v,float) for v in (predicted,success,trials)]
    require(p.shape==s.shape==t.shape and np.isfinite([p,s,t]).all()
        and ((p>=0)&(p<=1)).all() and ((s>=0)&(s<=t)).all() and t.sum()>0,'Invalid binomial forecast data')
    p=np.clip(p,1e-10,1-1e-10)
    return dict(trials=int(t.sum()),successes=int(s.sum()),observed_rate=float(s.sum()/t.sum()),
        trial_weighted_prediction=float((p*t).sum()/t.sum()),
        brier=float((s*(1-p)**2+(t-s)*p**2).sum()/t.sum()),
        negative_log_likelihood=float((-s*np.log(p)-(t-s)*np.log1p(-p)).sum()/t.sum()))


def diagnose(public,output):
    public,output=Path(public),Path(output);require(not output.exists(),'Never overwrite a completed diagnosis')
    require(json.loads((public/'TRAINING_AUDIT.json').read_text())['status']=='passed'
        and json.loads((public/'LONG_LABEL_AUDIT.json').read_text())['collection_complete'],'Require audited models and labels')
    root=public/'run';package=root/'training-long';items=json.loads((package/'new-training-items.json').read_text())
    manifest=json.loads((package/'manifest.json').read_text());repeats=manifest['uniform_label_repeats']
    require(len(items)==128 and repeats==4,'Require actual128-question four-repeat training bank')
    menu=('STOP','CONTINUE128','CONTINUE512','CONTINUE1536')
    counts=paired_counts(items,read_jsonl(package/'resource-batches.jsonl'),repeats=4,actions=menu)
    ids=[r['state']['problem_id'] for r in items];label_support=[];rows=[];hashes={}
    paths=[public/'TRAINING_AUDIT.json',public/'LONG_LABEL_AUDIT.json',package/'manifest.json',package/'new-training-items.json',package/'resource-batches.jsonl']
    for action in menu[1:]:
        cs=[r[action] for r in counts]
        gain=np.array([(r['repair_successes']-r['harm_successes'])/repeats for r in cs])
        observed=np.array([r['observed'][action][0]-r['observed']['STOP'][0] for r in items])
        require(np.max(np.abs(gain-observed))<1e-10,'True paired gain differs from saved marginal labels')
        variance=np.array([(r['repair_successes']+r['harm_successes']-repeats*g*g)/(repeats-1)/repeats for r,g in zip(cs,gain)])
        between=float(np.var(gain,ddof=1));noise=float(variance.mean())
        label_support.append(dict(action=action,questions=128,paired_repeats=4,
            repair_trials=sum(r['repair_trials'] for r in cs),harm_trials=sum(r['harm_trials'] for r in cs),
            repair_successes=sum(r['repair_successes'] for r in cs),harm_successes=sum(r['harm_successes'] for r in cs),
            zero_repair_trial_prefixes=sum(r['repair_trials']==0 for r in cs),zero_harm_trial_prefixes=sum(r['harm_trials']==0 for r in cs),
            at_most_one_repair_trial_prefixes=sum(r['repair_trials']<=1 for r in cs),at_most_one_harm_trial_prefixes=sum(r['harm_trials']<=1 for r in cs),
            gain_mean=float(gain.mean()),gain_between_prefix_variance=between,
            estimated_mean_sampling_variance_under_iid_repeats=noise,
            estimated_signal_variance_under_iid_repeats=max(0.,between-noise),
            sampling_variance_fraction_of_observed_variance_under_iid_repeats=None if between==0 else noise/between))
    for name in ('round-short','round-long'):
        folder=root/name;lock=json.loads((folder/'PRIMARY_LOCK.json').read_text());allowed=lock['allowed_actions']
        for kind,filename in [('new_question_oof','OOF_PREDICTIONS.json'),('same_questions_seen_in_final_fit','FINAL_FITTING_PREDICTIONS.json')]:
            path=folder/filename;paths.append(path);values=json.loads(path.read_text());require(set(ids)<=set(values),'Forecasts lost questions')
            for action in allowed:
                predicted=np.array([values[i][action]['probability'] for i in ids]);truth=np.array([r['observed'][action][0] for r in items])
                record=dict(round=name,evaluation=kind,action=action,
                    marginal=probability_scores(predicted,np.rint(repeats*truth),np.full(128,repeats)))
                if action!='STOP':
                    gain=np.array([values[i][action]['gain_over_stop'] for i in ids]);observed=np.array([r['observed'][action][0]-r['observed']['STOP'][0] for r in items])
                    nonzero=np.abs(observed)>1e-12;rho=spearmanr(gain,observed).statistic
                    record['gain']=dict(mean_prediction=float(gain.mean()),mean_observed=float(observed.mean()),
                        rmse=float(np.sqrt(np.mean((gain-observed)**2))),
                        spearman=None if not np.isfinite(rho) else float(rho),
                        non_tied_label_questions=int(nonzero.sum()),
                        sign_agreement_on_non_tied_labels=None if not nonzero.any() else float(np.mean((gain[nonzero]>0)==(observed[nonzero]>0))))
                    for event in ('repair','harm'):
                        pred=[values[i][action]['conditional_'+event+'_probability'] for i in ids]
                        record[event]=probability_scores(pred,[r[action][event+'_successes'] for r in counts],[r[action][event+'_trials'] for r in counts])
                rows.append(record)
    for p in paths:hashes[p.as_posix()]=digest(p)
    report=dict(status='complete',questions=128,paired_repeats=4,label_support=label_support,forecast_diagnostics=rows,
        post_hoc_training_diagnosis=True,selector_changed=False,new_models_selected=False,new_training=False,new_gpu_requests=0,
        current_frozen_confirmation_outcomes_used=False,source_sha256=digest(__file__),input_sha256=hashes,
        uncertainty_note='Sampling-variance subtraction assumes independent exchangeable rollout repeats within each prefix. That assumption is not verified; the ratio is a descriptive proxy, not identified label reliability or a causal noise bound.',
        scope='Development-only forecasts on the128 new fitting-bank questions. OOF excludes each question from its parent encoder/head fit, but prior data and hyperparameter selection are reused; this is not a fully nested estimate. Fitting rows use the final model that saw these same questions. Conditional scores use only actual paired events, including zero-trial prefixes without inventing labels. No fresh-test or population efficiency claim.')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=diagnose(a.public,a.output);print(json.dumps(dict(status=r['status'],questions=r['questions'],forecast_rows=len(r['forecast_diagnostics']),label_support=r['label_support'])))
