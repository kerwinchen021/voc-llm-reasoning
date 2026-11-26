"""Problem-clustered summaries; repeated cached outcomes are never new examples."""
from __future__ import annotations
from collections import Counter, defaultdict
import math
import numpy as np


def pareto_relation(accuracy,cost,baseline_accuracy,baseline_cost,tolerance=1e-12):
    if abs(accuracy-baseline_accuracy)<=tolerance and abs(cost-baseline_cost)<=tolerance:return 'equal'
    if accuracy>=baseline_accuracy-tolerance and cost<=baseline_cost+tolerance:return 'dominates_greedy'
    if accuracy<=baseline_accuracy+tolerance and cost>=baseline_cost-tolerance:return 'dominated_by_greedy'
    return 'trade_off'


def weighted_quantile(values,weights,p):
    order=np.argsort(values,kind='stable')
    v=np.asarray(values)[order];w=np.asarray(weights,dtype=float)[order]
    return float(v[min(len(v)-1,int(np.searchsorted(np.cumsum(w),p*w.sum(),side='left')))])


def summarize_records(rows):
    if not rows:raise ValueError('Cannot summarize zero attempts')
    cost_complete=all(r.get('cost_complete',False) for r in rows)
    counts=Counter(r['action'] for r in rows if r.get('action'))
    seeds=defaultdict(list)
    for r in rows:seeds[r['policy_seed']].append(r)
    return {
        'attempts':len(rows),'problems':len({r['problem_id'] for r in rows}),
        'accuracy':float(np.mean([r['correct'] for r in rows])),
        'mean_generated_tokens':float(np.mean([r['full_generated_tokens'] for r in rows])) if cost_complete else None,
        'median_generated_tokens':float(np.median([r['full_generated_tokens'] for r in rows])) if cost_complete else None,
        'p90_generated_tokens':float(np.quantile([r['full_generated_tokens'] for r in rows],.9)) if cost_complete else None,
        'mean_controller_s':float(np.mean([r.get('controller_s',0.) for r in rows])),
        'mean_entropy':float(np.mean([r.get('entropy',0.) for r in rows])),
        'mean_controller_decisions':float(np.mean([r.get('controller_decisions',1) for r in rows])),
        'action_frequencies':{a:v/len(rows) for a,v in counts.items()},
        'budget_violation_rate':float(np.mean([r.get('budget_violation',False) for r in rows])),
        'accuracy_by_seed':{str(k):float(np.mean([x['correct'] for x in v])) for k,v in seeds.items()},
        'seed_accuracy_sd':float(np.std([np.mean([x['correct'] for x in v]) for v in seeds.values()],ddof=1)) if len(seeds)>1 else 0.,
        'cost_complete':cost_complete,
    }


def paired_cluster_ci(rows,baseline,*,samples=4000,seed=8501):
    """Resample problems, keeping every repeated trial within its problem.

    This estimates problem uncertainty conditional on the realized seed panel;
    cached repeated draws are never resampled as independent new LLM episodes.
    """
    def grouped(data):
        out=defaultdict(list)
        for r in data:out[r['problem_id']].append(r)
        return out
    left,right=grouped(rows),grouped(baseline)
    if set(left)!=set(right):raise ValueError('Paired policies must use identical problems')
    ids=sorted(left)
    delta=[]
    for pid in ids:
        a,b=left[pid],right[pid]
        if {x['policy_seed'] for x in a}!={x['policy_seed'] for x in b}:
            raise ValueError('Paired seed panel mismatch')
        delta.append([np.mean([x['correct'] for x in a])-np.mean([x['correct'] for x in b]),
                      np.mean([x['full_generated_tokens'] for x in a])-np.mean([x['full_generated_tokens'] for x in b])])
    d=np.asarray(delta,dtype=float);rng=np.random.default_rng(seed)
    means=d[rng.integers(0,len(ids),(samples,len(ids)))].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975],axis=0)
    return {'accuracy_difference':float(d[:,0].mean()),'accuracy_difference_ci95':[float(lo[0]),float(hi[0])],
            'token_difference':float(d[:,1].mean()),'token_difference_ci95':[float(lo[1]),float(hi[1])],
            'unit':'problem; all repeated trials retained in each cluster','bootstrap_samples':samples,
            'seed':seed,'problems':len(ids),'selection_adjusted':False,
            'conditional_on_seed_panel':True}


def scalar_cluster_ci(values,*,samples=4000,seed=8502):
    x=np.asarray(values,dtype=float);rng=np.random.default_rng(seed)
    if not len(x):return None
    b=x[rng.integers(0,len(x),(samples,len(x)))].mean(1)
    return {'mean':float(x.mean()),'ci95':[float(v) for v in np.quantile(b,[.025,.975])],'unit':'problem','bootstrap_samples':samples}
