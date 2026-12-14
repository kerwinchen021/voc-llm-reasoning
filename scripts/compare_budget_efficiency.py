"""Same-quality costs and same-resource accuracy from audited frozen policies.

This is a descriptive response to the requested comparison, not a replacement
primary endpoint. All frontiers are estimated from the saved evaluation sample;
their input-independent mixtures are references, not newly deployed policies.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.analyze_budget_trial import PRIMARY,SECONDARY,interval
from scripts.audit_compare_study import digest,require
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality

METRICS=('full_generated_tokens','full_solo_seconds')
QUALITY_TARGETS=(.6,.7,.8)


def family_groups(names):
    """Keep accuracy-only controls separate from positive-price VoC sweeps."""
    groups={
        'Fixed budgets':[n for n in names if n.startswith('Fixed_')],
        'Confidence stopping':[n for n in names if n.startswith('Confidence_')],
        'Budget-blind':[n for n in names if n.startswith('BudgetBlind_')],
        'Accuracy-only / original heads':[n for n in names if n.startswith('BudgetVoC_cap_') and n.endswith('_lambda_0')],
        'Original cost-aware VoC':[n for n in names if n.startswith('BudgetVoC_cap_') and not n.endswith('_lambda_0')],
    }
    secondary=SECONDARY in names
    if secondary:
        groups.update({
            'Matched confidence':[n for n in names if n.startswith('FullBudgetConfidence_')],
            'Matched budget-blind':[n for n in names if n.startswith('FullBudgetBlind_')],
            'Accuracy-only / full-budget heads':[n for n in names if n.startswith('FullBudgetVoC_cap_') and n.endswith('_lambda_0')],
            'Full-budget cost-aware VoC':[n for n in names if n.startswith('FullBudgetVoC_cap_') and not n.endswith('_lambda_0')],
        })
    groups={k:v for k,v in groups.items() if v and all(n in names for n in v)}
    candidate='Full-budget cost-aware VoC' if secondary else 'Original cost-aware VoC'
    require(candidate in groups and 'Fixed budgets' in groups,'Missing candidate or fixed references')
    baselines=list(dict.fromkeys(n for key,values in groups.items() if key!=candidate for n in values))
    groups['All measured baselines']=baselines
    require(set(n for rows in groups.values() for n in rows)==set(names),'Unclassified frozen policy')
    return groups,candidate,SECONDARY if secondary else PRIMARY


def interval_with_feasibility(values):
    finite=np.isfinite(values)
    return {'bootstrap_95':interval(values) if finite.all() else None,
            'feasible_resample_fraction':float(finite.mean())}


def summarize(points,*,question_rows=None,samples=20000):
    require(points and len({p['name'] for p in points})==len(points),'Need unique policy observations')
    names=[p['name'] for p in points];groups,candidate,highlight=family_groups(names)
    means=np.array([[p['accuracy'],*[p[m] for m in METRICS]] for p in points],float)
    require(np.isfinite(means).all() and (means>=0).all() and (means[:,0]<=1).all(),'Invalid measured values')
    boot=None;n=None
    if question_rows is not None:
        require(type(samples) is int and samples>0,'Need positive bootstrap count')
        keys=list(dict.fromkeys(r['state_id'] for r in question_rows));n=len(keys)
        require(n>1,'Need multiple independent question groups')
        lookup={};key_index={k:i for i,k in enumerate(keys)};name_index={k:i for i,k in enumerate(names)}
        data=np.empty((n,len(names),3))
        for row in question_rows:
            key=row['state_id'],row['policy']
            require(key not in lookup and row['policy'] in name_index,'Duplicate or unknown question/policy')
            lookup[key]=True
            data[key_index[row['state_id']],name_index[row['policy']]]=[float(row['accuracy']),*[float(row[m]) for m in METRICS]]
        require(len(lookup)==n*len(names),'Incomplete paired question-policy matrix')
        require(np.isfinite(data).all() and (data>=0).all() and (data[:,:,0]<=1).all() and
                np.max(np.abs(data.mean(axis=0)-means))<=1e-8,
                'Question means differ from audited policy analysis')
        weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=samples)/n
        boot=np.einsum('bn,npm->bpm',weights,data,optimize=True)
        # Weighted means of valid probabilities can round to 1+2e-16. Restore
        # the mathematical range before the strict inverse-frontier solver;
        # invalid observations are rejected above, never clipped into validity.
        require((boot[:,:,0]>=-1e-12).all() and (boot[:,:,0]<=1+1e-12).all(),'Invalid resampled accuracy')
        boot[:,:,0]=np.clip(boot[:,:,0],0.,1.)
    indices={k:[names.index(n) for n in values] for k,values in groups.items()}
    curves=[];same_quality=[];same_resource=[]
    for column,metric in enumerate(METRICS,1):
        budget_grid=np.unique(np.r_[np.linspace(means[:,column].min(),means[:,column].max(),101),means[:,column]])
        quality_grid=np.unique(np.r_[np.linspace(0.,1.,101),means[:,0],QUALITY_TARGETS])
        for group,ids in indices.items():
            costs=means[ids,column];accuracy=means[ids,0]
            fixed=fixed_mixture_envelope(np.repeat(costs[:,None],len(budget_grid),axis=1),
                np.repeat(accuracy[:,None],len(budget_grid),axis=1),budget_grid)
            inverse=[minimum_cost_at_quality(costs[:,None],accuracy[:,None],float(q))[0] for q in quality_grid]
            curves.append({'group':group,'metric':metric,
                'same_resource':[{'resource_cap':float(c),'accuracy':float(a) if np.isfinite(a) else None} for c,a in zip(budget_grid,fixed)],
                'same_quality':[{'target_accuracy':float(q),'minimum_mean_cost':float(c) if np.isfinite(c) else None}
                                for q,c in zip(quality_grid,inverse)]})
        candidate_ids=indices[candidate];baseline_ids=indices['All measured baselines']
        for target in QUALITY_TARGETS:
            entry={'metric':metric,'target_accuracy':target,'candidate_family':candidate};sampled={}
            for key,ids in (('candidate',candidate_ids),('baseline',baseline_ids)):
                value=minimum_cost_at_quality(means[ids,column,None],means[ids,0,None],target)[0]
                entry[key]={'minimum_mean_cost':float(value) if np.isfinite(value) else None}
                if boot is not None:
                    sampled[key]=minimum_cost_at_quality(boot[:,ids,column].T,boot[:,ids,0].T,target)
                    entry[key].update(interval_with_feasibility(sampled[key]))
            a,b=[entry[k]['minimum_mean_cost'] for k in ('candidate','baseline')]
            entry['saving_percent']=100*(1-a/b) if a is not None and b is not None and b>0 else None
            if boot is not None:
                with np.errstate(divide='ignore',invalid='ignore'):saving=100*(1-sampled['candidate']/sampled['baseline'])
                entry['saving_uncertainty']=interval_with_feasibility(saving)
            same_quality.append(entry)
        # The highlight remains the registered lambda=.1, never a test-selected price.
        if highlight in names:
            j=names.index(highlight)
            for group,ids in indices.items():
                if group==candidate:continue
                attainable=fixed_mixture_envelope(means[ids,column,None],means[ids,0,None],np.array([means[j,column]]))[0]
                entry={'metric':metric,'policy':highlight,'baseline_group':group,
                    'policy_resource':float(means[j,column]),'policy_accuracy':float(means[j,0]),
                    'baseline_accuracy_at_same_resource':float(attainable) if np.isfinite(attainable) else None,
                    'accuracy_advantage_pp':100*(float(means[j,0])-float(attainable)) if np.isfinite(attainable) else None}
                if boot is not None:
                    attainable_draws=fixed_mixture_envelope(boot[:,ids,column].T,boot[:,ids,0].T,boot[:,j,column])
                    entry['uncertainty']=interval_with_feasibility(100*(boot[:,j,0]-attainable_draws))
                same_resource.append(entry)
    return {'candidate_family':candidate,'registered_highlight_policy':highlight,'groups':groups,'points':points,
        'same_quality':same_quality,'same_resource':same_resource,'curves':curves,'questions':n,
        'bootstrap':None if boot is None else {'samples':samples,'seed':42,'unit':'paired question after within-question repeat averaging',
            'intervals':'Pointwise percentile95; any infeasible draw suppresses that interval instead of being dropped.'},
        'role':'User-requested descriptive follow-up; original primary contrasts are unchanged.',
        'frontier_scope':'Sample-estimated input-independent mixtures of frozen measured policies; not new evaluated controllers or confirmation of universal superiority.',
        'baseline_scope':'Within-study controls only. Lambda0 is a same-head accuracy-only ablation, not a reproduction of Knowing When to Quit or CoT2-Meta.',
        'raw_files_rewritten':False,'source_sha256':digest(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('analysis','question-means','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();analysis=json.loads(Path(args.analysis).read_text())
    require(analysis['synthetic_or_smoothed_points'] is False and analysis['test_selected_operating_point'] is False,
            'Require audited frozen-policy analysis')
    with Path(args.question_means).open() as handle:rows=list(csv.DictReader(handle))
    report=summarize(analysis['points'],question_rows=rows)
    require(report['questions']==analysis['questions'],'Changed cohort size')
    report.update(parent_analysis_role=analysis['role'],parent_analysis_sha256=digest(args.analysis),
        question_means_sha256=digest(args.question_means),raw_input_sha256=analysis['raw_input_sha256'])
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'questions':report['questions'],'groups':len(report['groups']),'original_endpoint_unchanged':True}))


if __name__=='__main__':main()
