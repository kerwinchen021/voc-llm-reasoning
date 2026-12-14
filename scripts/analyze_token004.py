"""Paired block uncertainty and attainable mixtures for the three registered comparisons."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binomtest

from scripts.analyze_joint_v2 import interval
from scripts.audit_compare_study import require
from scripts.audit_token004 import read
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.run_token004_cloud import PRIVATE
from scripts.token004_design import NEW_PRIMARY, ORIGINAL, REFERENCE, STUDY, summarize
from voc_controller.pipeline import read_jsonl, write_json


def joint_envelope(tokens, wall, accuracy, t_cap, w_cap):
    """Vertices of the mixture polytope for up to three policies, for every paired draw."""
    n, draws = accuracy.shape
    require(0<n<=3 and tokens.shape==wall.shape==accuracy.shape, 'Expected one to three aligned policies')
    best = np.full(draws,-np.inf)
    def consider(weights, indices):
        nonlocal best
        valid = np.isfinite(weights).all(axis=0) & (weights>=-1e-10).all(axis=0)
        t = (tokens[indices]*weights).sum(0)
        w = (wall[indices]*weights).sum(0)
        valid &= (t<=t_cap+1e-7) & (w<=w_cap+1e-8)
        best = np.maximum(best,np.where(valid,(accuracy[indices]*weights).sum(0),-np.inf))
    for i in range(n):
        consider(np.ones((1,draws)),[i])
    for i,j in combinations(range(n),2):
        for axis,cap in ((tokens,t_cap),(wall,w_cap)):
            d = axis[j]-axis[i]
            frac = np.divide(cap-axis[i],d,out=np.full(draws,np.nan),where=abs(d)>1e-12)
            consider(np.array([1-frac,frac]),[i,j])
    if n==3:
        tx,ty = tokens[1:]-tokens[0]
        wx,wy = wall[1:]-wall[0]
        rt,rw = t_cap-tokens[0],w_cap-wall[0]
        determinant = tx*wy-ty*wx
        u = np.divide(rt*wy-ty*rw,determinant,out=np.full(draws,np.nan),where=abs(determinant)>1e-10)
        v = np.divide(tx*rw-rt*wx,determinant,out=np.full(draws,np.nan),where=abs(determinant)>1e-10)
        consider(np.array([1-u-v,u,v]),[0,1,2])
    return np.where(np.isfinite(best),best,np.nan)


def observed_mixture(rows, names, policy_ids, constraint, target):
    """Independently solve the sample LP and retain the whole-batch deployment proportions."""
    axes = rows[policy_ids]
    if constraint=='accuracy':
        objective, limits, caps = axes[:,1], [-axes[:,0]], [-target[0]]
    elif constraint=='tokens':
        objective, limits, caps = -axes[:,0], [axes[:,1]], [target[1]]
    else:
        objective, limits, caps = -axes[:,0], [axes[:,1],axes[:,2]], [target[1],target[2]]
    solution = linprog(objective,A_ub=limits,b_ub=caps,A_eq=[np.ones(len(axes))],b_eq=[1.],bounds=(0,None),method='highs')
    if solution.status==2:
        return None
    require(solution.success,'Observed resource envelope did not solve')
    return dict(weights={names[i]:float(w) for i,w in zip(policy_ids,solution.x) if w>1e-8},
                accuracy=float(solution.x@axes[:,0]),tokens=float(solution.x@axes[:,1]),
                mean_batch_seconds=float(solution.x@axes[:,2]),mean_latency_seconds=float(solution.x@axes[:,3]))


def csv_rows(path, rows):
    with path.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def comparison(names, values, indices, fixed_rows):
    # Sample 0 is the observation. The remaining entries use common resampled physical blocks.
    ref = names.index(REFERENCE)
    target = values[0,ref]
    acc,tok,wall,_ = values.transpose(2,1,0)
    family_acc = acc[indices]
    costs = minimum_cost_at_quality(tok[indices],family_acc,acc[ref])
    budget = fixed_mixture_envelope(tok[indices],family_acc,tok[ref])
    joint = joint_envelope(tok[indices],wall[indices],family_acc,tok[ref],wall[ref])
    results = {}
    for key, series in [('accuracy',costs),('tokens',budget),('tokens_and_batch_time',joint)]:
        mix = observed_mixture(values[0],names,indices,key,target)
        require((mix is None)==(not np.isfinite(series[0])), 'Observed and vectorized feasibility disagree')
        if mix:
            axis = 'tokens' if key=='accuracy' else 'accuracy'
            require(abs(mix[axis]-series[0])<1e-6,'Observed and vectorized mixtures disagree')
        if key=='accuracy':
            effect = 100*(1-series/tok[ref])
            base = minimum_cost_at_quality(tok[fixed_rows],acc[fixed_rows],acc[ref])
            against_frontier = 100*(1-series/base)
            marginal = dict(tokens_saved_percent=float(against_frontier[0]) if np.isfinite(against_frontier[0]) else None,
                            fixed_frontier_tokens=float(base[0]),**interval(against_frontier[1:]))
        else:
            effect = 100*(series-acc[ref])
            if key=='tokens':
                base = fixed_mixture_envelope(tok[fixed_rows],acc[fixed_rows],tok[ref])
            else:
                base = joint_envelope(tok[fixed_rows],wall[fixed_rows],acc[fixed_rows],tok[ref],wall[ref])
            advantage = 100*(series-base)
            marginal = dict(advantage_pp=float(advantage[0]) if np.isfinite(advantage[0]) else None,
                            fixed_frontier_accuracy=float(base[0]),**interval(advantage[1:]))
        results[key] = dict(observed_optimum=mix,effect_vs_fixed384=float(effect[0]) if np.isfinite(effect[0]) else None,
                            **interval(effect[1:]),vs_fixed_frontier=marginal)
    return results


def analyze(stage, phase, draws=10000):
    raw, public = PRIVATE/stage/'raw'/phase, STUDY/stage
    audit = read(public/'AUDIT.json')
    require(audit['status']=='passed' and phase in audit['phases'], 'Independent replay is required')
    manifest = read(raw/'manifest.json')
    grid = sorted(manifest['configurations'],key=lambda c:c['name'])
    rows, batch_rows, actions, names, cube, flags, decisions = [], [], {}, [], [], [], {}
    forecast_checks = {}
    gpu_rate = read(STUDY/'PRICE.json')['gpu_usd_per_hour']
    for cell in grid:
        name = cell['name']
        records = read_jsonl(raw/name/'batches.jsonl')
        summary = summarize(name,records)
        names.append(name)
        flags.append([q['correct'] for b in records for q in b['queries']])
        benefits, counts, choices = [], Counter(), {}
        length_truth, upper, estimated, batch_wall, tail_wall = [], [], [], [], []
        for b in records:
            queries = b['queries']
            counts.update(q['decision']['action_id'] for q in queries)
            for q in queries:
                choices[q['problem_id']]=(q['state_id'],q['decision']['action_id'],q['correct'],q['full_generated_tokens'])
            worst = max(queries,key=lambda q:q['full_generated_tokens'])
            if cell['family']=='token004_tail':
                metadata = queries[0]['decision']['joint_metadata']
                upper.extend(metadata['chosen_q90_tokens'])
                length_truth.extend(q['full_generated_tokens'] for q in queries)
                estimated.append(metadata['predicted_full_generated_tokens'])
                batch_wall.append(b['wall_seconds'])
                tail_wall.append(queries[0]['decision']['predicted_resources']['tail_batch_seconds'])
            metrics = [np.mean([q['correct'] for q in queries]),np.mean([q['full_generated_tokens'] for q in queries]),
                       b['wall_seconds'],np.mean([q['latency_seconds'] for q in queries])]
            benefits.append(metrics)
            batch_rows.append(dict(name=name,block=b['block_index'],accuracy=metrics[0],tokens=metrics[1],wall_s=metrics[2],
                                   latency_s=metrics[3],longest_request_tokens=worst['full_generated_tokens'],
                                   longest_request_id=worst['problem_id'],longest_request_action=worst['decision']['action_id'],
                                   prefix_s=b['prefix_stage_wall_seconds'],encoder_s=b['feature_stage']['wall_seconds'],
                                   controller_s=b['controller_stage_wall_seconds']))
        actions[name]=dict(counts)
        decisions[name]=choices
        if upper:
            forecast_checks[name]=dict(actual_mean_tokens=float(np.mean(length_truth)),
                predicted_mean_tokens=float(np.mean(estimated)),within_request_q90_fraction=float(np.mean(np.asarray(length_truth)<=upper)),
                actual_mean_batch_seconds=float(np.mean(batch_wall)),predicted_mean_tail_batch_seconds=float(np.mean(tail_wall)),
                within_batch_tail_threshold_fraction=float(np.mean(np.asarray(batch_wall)<=tail_wall)))
        cube.append(benefits)
        rows.append(dict(**summary,gpu_usd_per_1000=summary['batch_mean_s']*gpu_rate*1000/(8*3600)))
    cube = np.asarray(cube)
    block_count = cube.shape[1]
    rng = np.random.default_rng(20261113)
    sampled = rng.integers(block_count,size=(draws,block_count))
    weights = np.stack([np.bincount(ix,minlength=block_count) for ix in sampled])/block_count
    values = np.einsum('db,cbm->dcm',np.vstack([np.full((1,block_count),1/block_count),weights]),cube)
    values[:,:,0] = np.clip(values[:,:,0],0,1)
    ref,primary = names.index(REFERENCE),names.index(NEW_PRIMARY)
    p = values[:,primary]
    target = values[:,ref]
    paired = {}
    for comparator in (REFERENCE,ORIGINAL):
        r = names.index(comparator)
        wins = sum(a and not b for a,b in zip(flags[primary],flags[r]))
        losses = sum(b and not a for a,b in zip(flags[primary],flags[r]))
        result = dict(wins=wins,losses=losses,exact_p_vs_zero=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.)
        for key,series in [('accuracy_difference_pp',100*(p[:,0]-values[:,r,0])),
                           ('tokens_saved_percent',100*(1-p[:,1]/values[:,r,1])),
                           ('batch_time_saved_percent',100*(1-p[:,2]/values[:,r,2])),
                           ('latency_saved_percent',100*(1-p[:,3]/values[:,r,3]))]:
            result[key] = dict(value=float(series[0]),**interval(series[1:]))
        # All slow batches enter the empirical P95 and are resampled as intact blocks.
        p95p = np.quantile(cube[primary,sampled,2],.95,axis=1)
        p95r = np.quantile(cube[r,sampled,2],.95,axis=1)
        result['p95_batch_saved_percent']=dict(value=100*(1-rows[primary]['batch_p95_s']/rows[r]['batch_p95_s']),
                                                **interval(100*(1-p95p/p95r)))
        paired[comparator]=result
    ours = [i for i,n in enumerate(names) if n.startswith('TailVoC_')]
    fixed = [i for i,n in enumerate(names) if n.startswith('Fixed_')]
    report = dict(phase=phase,questions=len(flags[0]),paired_blocks=block_count,seed=manifest['seed'],
                  primary=NEW_PRIMARY,reference=REFERENCE,direct=paired,candidate_actions=actions,tail_forecasts=forecast_checks,
                  primary_mean_tokens_within_2_percent=bool(abs(p[0,1]/target[0,1]-1)<=.02),
                  fixed384_target=dict(accuracy=target[0,0],tokens=target[0,1],mean_batch_seconds=target[0,2]),
                  experiments=comparison(names,values,ours,fixed),measurements=rows,
                  bootstrap=dict(method='joint resampling of the same eight-question blocks',seed=20261113,draws=draws),
                  mixture_scope='Input-independent randomized allocation of whole batches. Sample frontier weights are fitted to observed means. Infeasible resamples remain in the denominator.')
    destination = public/phase
    destination.mkdir(exist_ok=True)
    primary_choices=decisions[NEW_PRIMARY]
    discordant=[]
    for comparator in (REFERENCE,ORIGINAL):
        same_prefix_changed_action=0
        for pid,(state,action,correct,ntokens) in primary_choices.items():
            other,old_action,old_correct,old_tokens=decisions[comparator][pid]
            if state==other and action!=old_action:
                same_prefix_changed_action+=1
            if correct!=old_correct:
                discordant.append(dict(comparator=comparator,problem_id=pid,same_checkpoint=state==other,
                                       primary_action=action,other_action=old_action,primary_correct=correct,
                                       other_correct=old_correct,primary_tokens=ntokens,other_tokens=old_tokens))
        paired[comparator]['same_checkpoint_changed_action']=same_prefix_changed_action
        paired[comparator]['same_checkpoint']=audit['phases'][phase]['paired_vs_fixed384'][NEW_PRIMARY]['same_checkpoint'] if comparator==REFERENCE else sum(
            p[0]==decisions[comparator][pid][0] for pid,p in primary_choices.items())
    write_json(destination/'discordant-questions.json',discordant)
    csv_rows(destination/'measurements.csv',rows)
    csv_rows(destination/'batches.csv',batch_rows)
    write_json(destination/'RESULTS.json',report)
    return report


def matched_seed_repeat():
    """Compare the same sixteen physical blocks under both registered decoding seeds."""
    base=PRIVATE/'confirmation'/'raw'
    result={}
    for phase in ('test512','repeat128'):
        grids={}
        for name in (REFERENCE,ORIGINAL,NEW_PRIMARY):
            rows=read_jsonl(base/phase/name/'batches.jsonl')
            if phase=='test512':
                rows=rows[::4]
            grids[name]=[([q['problem_id'] for q in b['queries']],
                          sum(q['correct'] for q in b['queries'])/8,
                          sum(q['full_generated_tokens'] for q in b['queries'])/8,
                          b['wall_seconds']) for b in rows]
        result[phase]=grids
    ids=[b[0] for b in result['test512'][REFERENCE]]
    require(len(ids)==16 and all([r[0] for r in values]==ids for grid in result.values() for values in grid.values()),
            'Matched decoding-seed comparison lost the original physical blocks')
    indices=np.random.default_rng(20261113).integers(16,size=(10000,16))
    output, effects={}, {}
    for phase,grid in result.items():
        metrics={name:np.asarray([r[1:] for r in rows]) for name,rows in grid.items()}
        gap=100*(metrics[NEW_PRIMARY][:,0]-metrics[REFERENCE][:,0])
        ratio=metrics[NEW_PRIMARY][:,1].mean()/metrics[REFERENCE][:,1].mean()
        output[phase]=dict(accuracy_difference_pp=float(gap.mean()),**interval(gap[indices].mean(1)),
                           token_ratio=float(ratio),within_2_percent=bool(abs(ratio-1)<=.02))
        effects[phase]=gap
    change=effects['repeat128']-effects['test512']
    output['change_in_accuracy_difference_pp']=dict(value=float(change.mean()),**interval(change[indices].mean(1)))
    output['distinct_problems']=128
    output['blocks']=16
    write_json(STUDY/'confirmation'/'matched-seed-repeat.json',output)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['development','confirmation'])
    a = p.parse_args()
    for phase in (('dev64',) if a.stage=='development' else ('test512','repeat128')):
        report=analyze(a.stage,phase)
        print(json.dumps(dict(phase=phase,experiments=report['experiments']),indent=2))
    if a.stage=='confirmation':
        matched_seed_repeat()
