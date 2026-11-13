"""Training-only four-repeat signal diagnostics; never a deployable oracle claim."""
from pathlib import Path
from itertools import combinations
import argparse,json
import numpy as np
from scipy.stats import spearmanr
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import ACTIONS
from scripts.train_dense_stop import validate_paired
from voc_controller.pipeline import read_jsonl


def diagnose(package,model=None):
    package=Path(package);items=json.loads((package/'new-training-items.json').read_text());batches=read_jsonl(package/'resource-batches.jsonl')
    validate_paired(items,batches);byid={r['state']['problem_id']:r for r in items};samples={pid:{} for pid in byid}
    for b in batches:
        if b['kind']!='uniform':continue
        a=b['target_action_id']
        for q in b['queries']:
            pid=q['state']['problem_id']
            if a not in byid[pid]['observed']:continue
            samples[pid].setdefault(a,{})[b['repeat']]=(float(q['correct']),float(q['action_record']['cost']['generated_tokens']))
    per_action={}
    for a in ACTIONS[1:]:
        pairs=[(pid,np.array([r[a][j][0]-r['STOP'][j][0] for j in range(4)])) for pid,r in samples.items() if a in r]
        means=np.array([v.mean() for _,v in pairs]);within=np.array([v.var(ddof=1)/4 for _,v in pairs])
        observed=float(means.var(ddof=1));noise=float(within.mean())
        correction=harm=0
        for pid,_ in pairs:
            r=samples[pid]
            for j in range(4):
                correction+=int(r[a][j][0]>r['STOP'][j][0]);harm+=int(r[a][j][0]<r['STOP'][j][0])
        row=dict(eligible_prefixes=len(pairs),paired_corrections=correction,paired_harms=harm,
            mean_gain=float(means.mean()),observed_between_prefix_gain_variance=observed,
            mean_estimated_mc_variance_of_gain_mean=noise,estimated_between_prefix_signal_variance=observed-noise,
            estimated_noise_ratio=noise/observed if observed>0 else None)
        if model:
            p=json.loads((Path(model)/'PRIMARY_LOCK.json').read_text());kind=p['head_kind']
            predictions=json.loads((Path(model)/kind/'OOF_PREDICTIONS.json').read_text())
            x=np.array([predictions[pid][a]['gain_over_stop'] for pid,_ in pairs])
            rho=float(spearmanr(x,means).statistic) if np.ptp(x)>0 and np.ptp(means)>0 else None
            row.update(oof_gain_mse=float(np.mean((x-means)**2)),oof_gain_spearman=rho)
        per_action[a]=row
    optimistic=[];reference=[];split_results=[]
    for pid,r in samples.items():
        optimistic.append(max(np.mean([x[0] for x in v.values()]) for v in r.values()))
        reference.append(np.mean([x[0] for x in r.get('CONTINUE512',r['STOP']).values()]))
    for selected in combinations(range(4),2):
        held=tuple(j for j in range(4) if j not in selected);scores=[];refs=[];choices=[]
        for pid,r in samples.items():
            a=min(r,key=lambda k:(-np.mean([r[k][j][0] for j in selected]),np.mean([r[k][j][1] for j in selected]),ACTIONS.index(k)))
            choices.append(a);scores.append(np.mean([r[a][j][0] for j in held]))
            reference_action='CONTINUE512' if 'CONTINUE512' in r else 'STOP'
            refs.append(np.mean([r[reference_action][j][0] for j in held]))
        split_results.append(dict(selector_repeats=list(selected),evaluation_repeats=list(held),accuracy=float(np.mean(scores)),
            fixed512_accuracy=float(np.mean(refs)),accuracy_difference_pp=float(100*np.mean(np.array(scores)-refs)),
            action_counts={a:choices.count(a) for a in ACTIONS}))
    return dict(status='training_diagnostic_complete',source_sha256=digest(__file__),questions=len(items),paired_repeats=4,
        source_input_sha256={str(p):digest(p) for p in [package/'new-training-items.json',package/'resource-batches.jsonl']},
        per_action=per_action,fixed512_four_repeat_mc_accuracy=float(np.mean(reference)),
        same_sample_best_action_accuracy=float(np.mean(optimistic)),two_repeats_select_other_two_score=split_results,
        split_selector_mean_accuracy=float(np.mean([r['accuracy'] for r in split_results])),
        test_outcomes_read=False,controller_or_price_changed=False,
        scope='Training-only opportunity/noise diagnostics. Same-sample best actions have selection optimism; split selectors still need paid counterfactual outcomes and are not deployable policies. Six correlated split results are not six independent experiments. Estimated variance subtraction can be negative and is not a certified irreducible noise floor.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',required=True);p.add_argument('--model');p.add_argument('--output',required=True);a=p.parse_args()
    r=diagnose(a.package,a.model);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'questions':r['questions'],'scope':'training only','model_changed':False}))
