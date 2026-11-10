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
SECONDARY='FullBudgetVoC_cap_1536_lambda_0.1'


def secondary_overlay(root,audit_path,items):
    """Merge audited causal choices in memory; never rewrite the actor's states."""
    root=Path(root);path=Path(audit_path);proof=json.loads(path.read_text())
    require(proof['status']=='passed' and proof['B_or_C_outcome_files_read'] is False and
            proof['raw_files_rewritten'] is False and proof['timing_scope']=='same_vm_cpu_dispatch_replay',
            'Secondary choices need a passed prefix-only, same-VM audit')
    paths={'states':root/'evaluation/states.jsonl',
           'choices':root/'secondary-full-budget/choices.jsonl',
           'profile_manifest':root/'secondary-full-budget/manifest.json',
           'parent_plan':root/'frozen-evaluation-plan.json'}
    require(set(paths)==set(proof['input_sha256']),'Incomplete secondary integrity coverage')
    for name,source in paths.items():
        require(digest(source)==proof['input_sha256'][name],'Audited secondary prefix/choice data changed')
    choices=read_jsonl(paths['choices']);meta=json.loads(paths['profile_manifest'].read_text())
    plan=json.loads(paths['parent_plan'].read_text())
    require(len(choices)==len(items)==proof['questions']==plan['test_questions'] and
            proof['saved_decisions_reproduced']==52*len(items) and
            meta['model_sha256']==proof['models_sha256'] and
            proof['parent_role']==plan['role'],'Secondary cohort or frozen model mismatch')
    merged=[];seen=set()
    for item,row in zip(items,choices):
        require(item['state_id']==row['state_id'] and item['state']['problem_id']==row['problem_id'] and
                row['fixture_only'] is False and row['state_id'] not in seen,'Changed secondary state order/identity')
        seen.add(row['state_id']);policies=row['policies']
        require(len(policies)==52 and not set(policies)&set(item['policies']) and
                all(n.startswith(('FullBudgetVoC_','FullBudgetBlind_','FullBudgetConfidence_')) for n in policies),
                'Secondary choices overwrite or omit policy families')
        merged.append({**item,'policies':{**item['policies'],**policies}})
    return merged,{'audit_sha256':digest(path),'models_sha256':proof['models_sha256'],
        'model_seal_commit':proof['model_seal_commit'],'choice_seal_commit':proof['choice_seal_commit'],
        'input_sha256':proof['input_sha256'],'timing_scope':proof['timing_scope']}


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


def require_supplement_pair(primary,supplement):
    require(primary['status']==supplement['status']=='passed' and
            primary['test']['questions']==150 and supplement['test']['questions']==50 and
            primary['test_role'].startswith('expanded-followup-primary') and
            supplement['test_role']=='preplanned-budget-supplementary-tail50',
            'Only the registered150 primary plus50 supplement can be pooled')
    require(primary['model_sha256']==supplement['model_sha256'] and
            set(primary['model_sha256'])=={'controller.json','budget-blind.json'} and
            primary['training_questions']==supplement['training_questions']==320,
            'Pooling requires identical frozen models and training groups')


def analyze(root,audit_path,samples=20000,supplement_root=None,supplement_audit=None,
            secondary_audit_path=None,supplement_secondary_audit=None):
    root=Path(root);audit=json.loads(Path(audit_path).read_text())
    require(audit['status']=='passed' and audit['raw_files_rewritten'] is False,'Require passed read-only audit')
    require(type(samples) is int and samples>0,'Need positive bootstrap sample count')
    for name,sha in audit['test']['sha256'].items():require(digest(root/'evaluation'/name)==sha,'Audited raw data changed')
    items=read_jsonl(root/'evaluation/states.jsonl');rows=read_jsonl(root/'evaluation/rollouts.jsonl')
    role=audit['test_role'];raw_hashes=audit['test']['sha256'];audit_hash=digest(audit_path)
    seal=audit['pre_unblinding_commit'];cohort_questions=[len(items)]
    secondary_seals={}
    if secondary_audit_path:
        items,secondary_seals['primary']=secondary_overlay(root,secondary_audit_path,items)
    require(bool(supplement_root)==bool(supplement_audit),'Need both supplementary paths')
    require(not supplement_secondary_audit or (secondary_audit_path and supplement_root),
            'Supplementary secondary choices need the primary secondary and supplement')
    require(not (secondary_audit_path and supplement_root) or supplement_secondary_audit,
            'A pooled secondary analysis must audit both complete choice overlays')
    if supplement_root:
        secondary=json.loads(Path(supplement_audit).read_text());require_supplement_pair(audit,secondary)
        for name,sha in secondary['test']['sha256'].items():
            require(digest(Path(supplement_root)/'evaluation'/name)==sha,'Audited supplement changed')
        additional_items=read_jsonl(Path(supplement_root)/'evaluation/states.jsonl')
        additional_rows=read_jsonl(Path(supplement_root)/'evaluation/rollouts.jsonl')
        if supplement_secondary_audit:
            additional_items,secondary_seals['supplement']=secondary_overlay(
                supplement_root,supplement_secondary_audit,additional_items)
            require(secondary_seals['primary']['models_sha256']==secondary_seals['supplement']['models_sha256'] and
                    secondary_seals['primary']['model_seal_commit']==secondary_seals['supplement']['model_seal_commit'],
                    'Pooled secondary choices must use the identical sealed model pair')
        require(not {i['state_id'] for i in items}&{i['state_id'] for i in additional_items},'Overlapping pooled states')
        items+=additional_items;rows+=additional_rows
        role='pooled-budget-supplementary-200';cohort_questions.append(len(additional_items))
        raw_hashes={'primary':raw_hashes,'supplement':secondary['test']['sha256']}
        audit_hash={'primary':audit_hash,'supplement':digest(supplement_audit)}
        seal=[seal,secondary['pre_unblinding_commit']]
    if secondary_audit_path:role='full-budget-selection-supplementary-replay-of-'+role
    primary_endpoint='supplementary' not in role
    keys,names,data,records=replay(items,rows);n=len(keys);means=data.mean(axis=0)
    if supplement_root:
        tail_ids={i['state_id'] for i in additional_items}
        for record in records:record['cohort']='supplementary-tail50' if record['state_id'] in tail_ids else 'original-primary150'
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
        references=['Fixed_512',REFERENCE,'Confidence_cap_1536',
                    *(['BudgetBlind_cap_1536_lambda_0.1'] if 'BudgetBlind_cap_1536_lambda_0.1' in names else [])]
        if secondary_audit_path:
            references += [PRIMARY,'FullBudgetBlind_cap_1536_lambda_0.1','FullBudgetConfidence_cap_1536']
        for reference in references:
            r=names.index(reference);da=data[:,j,0]-data[:,r,0];dt=data[:,j,1]-data[:,r,1]
            utility=da-PRICE*dt/1024;ub=boot[:,j,0]-boot[:,r,0]-PRICE*(boot[:,j,1]-boot[:,r,1])/1024
            contrasts.append({'policy':name,'reference':reference,'primary':primary_endpoint and name==PRIMARY and reference=='Fixed_512',
                'prespecified_secondary':bool(secondary_audit_path) and name==SECONDARY and reference==PRIMARY,
                'utility_difference':float(utility.mean()),'utility_difference_bootstrap_95':interval(ub),
                'accuracy_difference_pp':float(100*da.mean()),
                'accuracy_difference_pp_bootstrap_95':interval(100*(boot[:,j,0]-boot[:,r,0])),
                'generated_tokens_difference':float(dt.mean()),
                'generated_tokens_difference_bootstrap_95':interval(boot[:,j,1]-boot[:,r,1]),
                'solo_seconds_difference':float(means[j,2]-means[r,2]),
                'solo_seconds_difference_bootstrap_95':interval(boot[:,j,2]-boot[:,r,2])})
    return {'role':role,'primary_endpoint':primary_endpoint,'source_cohort_questions':cohort_questions,
        'questions':n,'repeats_per_budget':2,'policy_count':len(points),
        'points':points,'contrasts':contrasts,'primary_policy':PRIMARY,'primary_reference':'Fixed_512',
        'prespecified_secondary_policy':SECONDARY if secondary_audit_path else None,
        'prespecified_secondary_reference':PRIMARY if secondary_audit_path else None,
        'secondary_choice_seals':secondary_seals,
        'secondary_scope':('PilotA-informed model selection; frozen before B/C outcome inspection. Offline prefix-only replay with same-VM CPU dispatch; original primary retained.'
                           if secondary_audit_path else None),
        'pooling_note':('Original150 primary retained; tail50 and pooled200 are runtime-conditioned supplementary descriptions, not a replacement primary endpoint.'
                        if supplement_root else None),
        'evaluation_price':PRICE,'primary_utility':'accuracy - .1 * full_generated_tokens / 1024',
        'latency_accounting':'prefix_wall_s + selected solo solver_s + measured controller_s; no batch training timings',
        'token_accounting':'prefix + continuation + complete final answer; no brevity prompt or post-hoc truncation',
        'bootstrap':{'samples':samples,'seed':42,'unit':'paired question; two repeats averaged first',
            'method':'shared multinomial weights; percentile95 pointwise, not simultaneous',
            'scope':'Question-sampling uncertainty; two saved rollout seeds, not all model randomness'},
        'analysis_environment':{'python':platform.python_version(),'numpy':np.__version__},
        'mixture_note':'All four fixed rules and every two-rule mixture at <=the policy mean token cost. Infeasible draws retained; CI null unless all feasible.',
        'raw_input_sha256':raw_hashes,'audit_sha256':audit_hash,
        'pre_unblinding_commit':seal,'analysis_source_sha256':digest(__file__),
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
    parser.add_argument('--supplement-study');parser.add_argument('--supplement-audit')
    parser.add_argument('--secondary-choice-audit');parser.add_argument('--supplement-secondary-choice-audit')
    args=parser.parse_args();report,records=analyze(args.study,args.audit,
        supplement_root=args.supplement_study,supplement_audit=args.supplement_audit,
        secondary_audit_path=args.secondary_choice_audit,
        supplement_secondary_audit=args.supplement_secondary_choice_audit);export(report,records,args.output)
    print(json.dumps({k:report[k] for k in ('questions','policy_count','primary_policy')}))


if __name__=='__main__':main()
