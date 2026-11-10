"""Compute feasible accuracy envelopes from measured strategy triples.

Blue curves are maximum sample-mean accuracy at a specified mean token count,
under actual dollar and mean-latency caps. Red optima maximize each envelope.
Intermediate points are expected input-independent mixtures of the measured
strategies, not interpolated new LLM observations or a chosen loss function.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from scripts.audit_compare_study import require


FIELDS=('full_generated_tokens','accuracy','gpu_usd_per_query','request_latency_mean_seconds')


def arrays(points):
    require(len(points)>0 and len({p['configuration_id'] for p in points})==len(points),
            'Need unique observed strategy configurations')
    data=np.array([[p[k] for k in FIELDS] for p in points],float)
    require(np.isfinite(data).all() and (data>=0).all() and (data[:,1]<=1).all(),
            'Need finite measured tokens/accuracy/dollar/mean-latency inputs')
    return data


def solve(points,cost_cap,latency_cap,token_target=None):
    data=arrays(points);tokens,accuracy,cost,latency=data.T
    require(np.isfinite(cost_cap) and cost_cap>=0 and
            (latency_cap is None or (np.isfinite(latency_cap) and latency_cap>=0)),
            'Invalid measured-resource budget')
    cost_scale=max(float(cost.max()),cost_cap,1e-12)
    upper=[cost/cost_scale];limits=[cost_cap/cost_scale]
    if latency_cap is not None:
        latency_scale=max(float(latency.max()),latency_cap,1e-12)
        upper.append(latency/latency_scale);limits.append(latency_cap/latency_scale)
    equality=[np.ones(len(points))];targets=[1.]
    if token_target is not None:
        require(np.isfinite(token_target) and token_target>=0,'Invalid exact mean-token target')
        scale=max(float(tokens.max()),token_target,1.)
        equality.append(tokens/scale);targets.append(token_target/scale)
    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
    result=linprog(-accuracy,A_ub=np.array(upper),b_ub=np.array(limits),
        A_eq=np.array(equality),b_eq=np.array(targets),bounds=(0.,None),method='highs',options=options)
    if result.status==2:return None
    require(result.success,'Resource envelope solver failed: '+result.message)
    # Among sample-optimal accuracies use less money, then fewer tokens. This
    # makes repeated optima deterministic without changing the accuracy goal.
    best=float(accuracy@result.x)
    upper.append(-accuracy);limits.append(-best+1e-10)
    refined=linprog(cost/cost_scale,A_ub=np.array(upper),b_ub=np.array(limits),
        A_eq=np.array(equality),b_eq=np.array(targets),bounds=(0.,None),method='highs',options=options)
    require(refined.success,'Accuracy-preserving cost tie resolution failed')
    upper.append(cost/cost_scale);limits.append(float(cost@refined.x)/cost_scale+1e-10)
    final=linprog(tokens/max(float(tokens.max()),1.),A_ub=np.array(upper),b_ub=np.array(limits),
        A_eq=np.array(equality),b_eq=np.array(targets),bounds=(0.,None),method='highs',options=options)
    require(final.success,'Accuracy/cost-preserving token tie resolution failed')
    weights=final.x;means=weights@data
    require((weights>=-1e-8).all() and abs(weights.sum()-1)<1e-7 and
            means[2]<=cost_cap+1e-7*cost_scale and
            (latency_cap is None or means[3]<=latency_cap+1e-7*max(float(latency.max()),latency_cap,1.)) and
            (token_target is None or abs(means[0]-token_target)<=1e-7*max(token_target,1.)),
            'Solver returned a resource-infeasible envelope point')
    return {**{k:float(v) for k,v in zip(FIELDS,means)},'cost_cap':float(cost_cap),
        'mean_latency_cap':None if latency_cap is None else float(latency_cap),
        'weights':{p['configuration_id']:float(w) for p,w in zip(points,weights) if w>1e-9},
        'sample_estimated_expected_mixture':True,'new_measured_configuration':False}


def envelope(points,cost_cap,latency_cap,token_grid):
    return {'cost_cap':cost_cap,'mean_latency_cap':latency_cap,
        'curve':[{'token_target':float(t),'optimum':solve(points,cost_cap,latency_cap,t)} for t in token_grid],
        'peak':solve(points,cost_cap,latency_cap),
        'infeasible_points':'Kept as null; no extrapolation or smoothing.',
        'scope':'Descriptive convex mixtures of measured strategies on one identical question cohort; not an independent validation of a new controller.',
        'latency_constraint':'Mean latency; per-policy p95 values cannot be averaged to obtain mixture p95.',
        'dollar_input':'Must be audited measured resource allocations times verified prices; not the experiment guard rate.',
        'preference_loss_defined':False}
