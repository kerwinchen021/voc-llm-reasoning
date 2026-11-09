"""All frozen budget policies, paired question uncertainty and fixed-rule mixtures.

Accuracy is averaged over two repeats within each question. Every policy pays
for its original prefix and complete final answer. Controller CPU time is in
solo latency; the registered token utility is reported separately, with a
single evaluation price of .1 for every policy. No test-based policy selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform

import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.budget_gain import BUDGETS
from voc_controller.pipeline import read_jsonl

METRICS=('accuracy','full_generated_tokens','full_solo_seconds','full_input_tokens','controller_seconds')
REFERENCE='Fixed_1536'
PRIMARY='BudgetVoC_cap_1536_lambda_0.1'
PRICE=.1


def interval(values):
    a=np.asarray(values,float)
    require(a.size>0 and np.isfinite(a).all(),'Interval requires finite nonempty draws')
    return [float(v) for v in np.quantile(a,[.025,.975])]


def mixture_accuracy(cost,accuracy,target):
    """Best accuracy of any fixed-rule mixture costing <=target; NaN if infeasible.

    At most two rules are needed for the two-constraint linear program. Target
    and fixed-rule means may themselves be jointly bootstrapped arrays.
    """
    c,a=np.broadcast_arrays(np.asarray(cost,float),np.asarray(accuracy,float))
    t=np.asarray(target,float)
    require(c.shape[-1]==4 and c.shape[:-1]==t.shape,'Need four paired fixed rules')
    best=np.max(np.where(c<=t[...,None]+1e-10,a,-np.inf),axis=-1)
    for i in range(4):
        for j in range(i+1,4):
            delta=c[...,j]-c[...,i]
            w=np.divide(t-c[...,i],delta,out=np.zeros_like(t),where=np.abs(delta)>1e-10)
            feasible=(np.abs(delta)>1e-10)&(w>=-1e-10)&(w<=1+1e-10)
            best=np.maximum(best,np.where(feasible,(1-w)*a[...,i]+w*a[...,j],-np.inf))
    return np.where(np.isfinite(best),best,np.nan)


def replay(items,rows):
    """Return (sorted question keys, policy names, question x policy x metric)."""
    items=sorted(items,key=lambda r:' '.join(r['state']['question'].split()))
    keys=[' '.join(r['state']['question'].split()) for r in items]
    require(len(keys)==len(set(keys)) and len(keys)>1,'Need independent unique question groups')
    names=sorted(items[0]['policies']);observed={}
    for row in rows:observed.setdefault((row['state_id'],row['budget']),[]).append(row)
    data=np.empty((len(items),len(names),len(METRICS)));records=[]
    for i,item in enumerate(items):
        require(set(item['policies'])==set(names),'Question policy membership changed')
        state=item['state']
        for j,name in enumerate(names):
            policy=item['policies'][name];chosen=observed[item['state_id'],policy['budget']]
            require(len(chosen)==2 and {r['repeat'] for r in chosen}=={0,1},'Need exactly two paired repeats')
            values=[sum(r['correct'] for r in chosen)/2,
                len(state['reasoning'])+sum(r['cost']['generated_tokens'] for r in chosen)/2,
                state['prefix_wall_s']+sum(r['cost']['solver_s'] for r in chosen)/2+policy['controller_s'],
                len(state['prompt'])+sum(r['cost']['input_tokens_submitted'] for r in chosen)/2,
                policy['controller_s']]
            require(np.isfinite(values).all() and min(values)>=0,'Invalid replay cost/accuracy')
            data[i,j]=values
            records.append({'problem_id':state['problem_id'],'state_id':item['state_id'],'policy':name,
                            'selected_budget':policy['budget'],**dict(zip(METRICS,values))})
    return keys,names,data,records


def analyze(root,audit_path,samples=20000):
    root=Path(root);audit=json.loads(Path(audit_path).read_text())
    require(audit['status']=='passed' and audit['raw_files_rewritten'] is False,'Require passed read-only audit')
    require(type(samples) is int and samples>0,'Need positive bootstrap sample count')
    for name,sha in audit['test']['sha256'].items():require(digest(root/'evaluation'/name)==sha,'Audited raw data changed')
    items=read_jsonl(root/'evaluation/states.jsonl');rows=read_jsonl(root/'evaluation/rollouts.jsonl')
    keys,names,data,records=replay(items,rows);n=len(keys);means=data.mean(axis=0)
    # Shared multinomial question weights preserve all policy/outcome correlations.
    weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=samples)/n
    boot=np.einsum('bn,npm->bpm',weights,data,optimize=True)
    fixed_indices=[names.index(f'Fixed_{b}') for b in BUDGETS]
    ref=names.index(REFERENCE);points=[];contrasts=[]
    for j,name in enumerate(names):
        point={'name':name,**{m:float(means[j,k]) for k,m in enumerate(METRICS)},
            **{m+'_bootstrap_95':interval(boot[:,j,k]) for k,m in enumerate(METRICS)},
            'selected_budget_counts':dict(Counter(str(i['policies'][name]['budget']) for i in items)),
            'total_loss':float(1-means[j,0]+PRICE*means[j,1]/1024),
            'total_loss_bootstrap_95':interval(1-boot[:,j,0]+PRICE*boot[:,j,1]/1024),
            'cost_saving_percent_vs_fixed1536':float(100*(1-means[j,1]/means[ref,1])),
            'cost_saving_percent_bootstrap_95':interval(100*(1-boot[:,j,1]/boot[:,ref,1])),
            'accuracy_change_pp_vs_fixed1536':float(100*(means[j,0]-means[ref,0])),
            'accuracy_change_pp_bootstrap_95':interval(100*(boot[:,j,0]-boot[:,ref,0]))}
        envelope=mixture_accuracy(means[fixed_indices,1],means[fixed_indices,0],np.asarray(means[j,1]))
        envelope_boot=mixture_accuracy(boot[:,fixed_indices,1],boot[:,fixed_indices,0],boot[:,j,1])
        finite=np.isfinite(envelope_boot);fraction=float(finite.mean())
        point['fixed_mixture_accuracy_at_same_mean_tokens']=float(envelope) if np.isfinite(envelope) else None
        point['matched_budget_accuracy_gap_pp']=float(100*(means[j,0]-envelope)) if np.isfinite(envelope) else None
        point['matched_budget_feasible_bootstrap_fraction']=fraction
        # Never drop infeasible bootstrap draws and present the remainder as an unconditional CI.
        point['matched_budget_accuracy_gap_pp_bootstrap_95']=(interval(100*(boot[:,j,0]-envelope_boot))
            if finite.all() else None)
        points.append(point)
        for reference in ('Fixed_512',REFERENCE,'Confidence_cap_1536',
                          *(['BudgetBlind_cap_1536_lambda_0.1'] if 'BudgetBlind_cap_1536_lambda_0.1' in names else [])):
            r=names.index(reference);da=data[:,j,0]-data[:,r,0];dt=data[:,j,1]-data[:,r,1]
            utility=da-PRICE*dt/1024;ub=boot[:,j,0]-boot[:,r,0]-PRICE*(boot[:,j,1]-boot[:,r,1])/1024
            contrasts.append({'policy':name,'reference':reference,'primary':name==PRIMARY and reference=='Fixed_512',
                'utility_difference':float(utility.mean()),'utility_difference_bootstrap_95':interval(ub),
                'accuracy_difference_pp':float(100*da.mean()),
                'accuracy_difference_pp_bootstrap_95':interval(100*(boot[:,j,0]-boot[:,r,0])),
                'generated_tokens_difference':float(dt.mean()),
                'generated_tokens_difference_bootstrap_95':interval(boot[:,j,1]-boot[:,r,1]),
                'solo_seconds_difference':float(means[j,2]-means[r,2]),
                'solo_seconds_difference_bootstrap_95':interval(boot[:,j,2]-boot[:,r,2])})
    return {'role':audit['test_role'],'questions':n,'repeats_per_budget':2,'policy_count':len(points),
        'points':points,'contrasts':contrasts,'primary_policy':PRIMARY,'primary_reference':'Fixed_512',
        'evaluation_price':PRICE,'primary_utility':'accuracy - .1 * full_generated_tokens / 1024',
        'latency_accounting':'prefix_wall_s + selected solo solver_s + measured controller_s; no batch training timings',
        'token_accounting':'prefix + continuation + complete final answer; no brevity prompt or post-hoc truncation',
        'bootstrap':{'samples':samples,'seed':42,'unit':'paired question; two repeats averaged first',
            'method':'shared multinomial weights; percentile95 pointwise, not simultaneous',
            'scope':'Question-sampling uncertainty; two saved rollout seeds, not all model randomness'},
        'analysis_environment':{'python':platform.python_version(),'numpy':np.__version__},
        'mixture_note':'All four fixed rules and every two-rule mixture at <=the policy mean token cost. Infeasible draws retained; CI null unless all feasible.',
        'raw_input_sha256':audit['test']['sha256'],'audit_sha256':digest(audit_path),
        'pre_unblinding_commit':audit['pre_unblinding_commit'],'analysis_source_sha256':digest(__file__),
        'synthetic_or_smoothed_points':False,'test_selected_operating_point':False},records


def export(report,records,destination):
    output=Path(destination);output.mkdir(parents=True,exist_ok=False)
    (output/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,values in [('all-policies.csv',report['points']),('paired-contrasts.csv',report['contrasts']),
                        ('question-policy-means.csv',records)]:
        with (output/name).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(values[0]),lineterminator='\n');writer.writeheader()
            writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();report,records=analyze(args.study,args.audit);export(report,records,args.output)
    print(json.dumps({k:report[k] for k in ('questions','policy_count','primary_policy')}))


if __name__=='__main__':main()
