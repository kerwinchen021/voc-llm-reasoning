"""Three registered resource comparisons with paired common-block uncertainty.

All primary contrasts use raw means or exact expected-mixture frontiers.
Bounded smooth fits are a separate descriptive supplement with leave-point-out
error and shared-block uncertainty. Infeasible bootstrap draws are retained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit, logit

from scripts.audit_compare_study import digest, require
from scripts.measure_joint_actions_v2 import configurations, MODEL
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from voc_controller.pipeline import read_jsonl

METRICS = ('accuracy', 'full_generated_tokens', 'gpu_usd_per_query', 'request_latency_mean_seconds')


def groups(points,configurations_fn=configurations):
    cells={c['configuration_id']:c for c in configurations_fn()}
    out={k:[] for k in ('Fixed budgets','Original VoC','Fixed verify/restart','Action ablations','Joint VoC v2','Frozen JointVoC v2','LoRA VoC','Tail VoC pilot','Prior LoRA (shared features)','Risk-aware VoC','Confidence stopping','Advantage VoC','Previous RiskVoC','Matched confidence stopping')}
    names={'fixed':'Fixed budgets','original':'Original VoC','previous':'Original VoC',
        'action':'Fixed verify/restart','ablation':'Action ablations','joint':'Joint VoC v2',
        'joint_v2':'Frozen JointVoC v2','lora':'LoRA VoC','tail':'Tail VoC pilot','lora_old':'Prior LoRA (shared features)',
        'risk':'Risk-aware VoC','risk_accuracy':'Action ablations','risk_ablation':'Action ablations','confidence':'Confidence stopping',
        'advantage':'Advantage VoC','advantage_accuracy':'Action ablations','risk_previous':'Previous RiskVoC',
        'matched_confidence':'Matched confidence stopping'}
    for i,p in enumerate(points):out[names[cells[p['configuration_id']]['family']]].append(i)
    out['All baselines']=sorted(i for k,v in out.items() if k not in ('Joint VoC v2','LoRA VoC','Tail VoC pilot','Risk-aware VoC','Advantage VoC') for i in v)
    return {k:v for k,v in out.items() if v}


def interval(values):
    values = np.asarray(values, float); finite = np.isfinite(values)
    # Do not discard infeasible draws and report a conditional interval as 95%.
    return {'bootstrap_95': np.quantile(values, [.025, .975]).tolist() if finite.all() else None,
            'feasible_resample_fraction': float(finite.mean()), 'total_draws': len(values)}


def objective_groups(points,configurations_fn=configurations):
    """Do not credit accuracy-only or token-only ablations to joint optimization."""
    cells={c['configuration_id']:c for c in configurations_fn()}
    ours=[i for i,p in enumerate(points) if cells[p['configuration_id']]['family'] in ('tail','risk','advantage') or
        (cells[p['configuration_id']]['family'] in ('joint','lora') and
        cells[p['configuration_id']]['mode'] in ('guarded','utility','budgeted'))]
    return ours,[i for i in range(len(points)) if i not in ours]


def objective_comparison(points,observed,draws,baseline,configurations_fn=configurations):
    ours,bases=objective_groups(points,configurations_fn);equal_accuracy=[];equal_budget=[]
    for field in (2,3):
        for target in (.6,.7,.75,.8):
            a,b=[minimum_cost_at_quality(observed[s,field,None],observed[s,0,None],target)[0] for s in (ours,bases)]
            aa,bb=[minimum_cost_at_quality(draws[:,s,field].T,draws[:,s,0].T,target) for s in (ours,bases)]
            equal_accuracy.append({'metric':METRICS[field],'target_accuracy':target,
                'voc_resource':float(a) if np.isfinite(a) else None,'baseline_resource':float(b) if np.isfinite(b) else None,
                'saving_percent':float(100*(1-a/b)) if np.isfinite([a,b]).all() else None,
                'saving_percent_interval':interval(100*(1-aa/bb))})
        cap=observed[baseline,field]
        a,b=[fixed_mixture_envelope(observed[s,field,None],observed[s,0,None],np.array([cap]))[0] for s in (ours,bases)]
        aa,bb=[fixed_mixture_envelope(draws[:,s,field].T,draws[:,s,0].T,draws[:,baseline,field]) for s in (ours,bases)]
        equal_budget.append({'metric':METRICS[field],'resource_cap':float(cap),
            'voc_accuracy':float(a) if np.isfinite(a) else None,'baseline_accuracy':float(b) if np.isfinite(b) else None,
            'advantage_pp':float(100*(a-b)) if np.isfinite([a,b]).all() else None,'advantage_pp_interval':interval(100*(aa-bb))})
    def value(sample,selected):
        return joint_optimum(sample[selected,2],sample[selected,3],sample[selected,0],*sample[baseline,[2,3]])
    a,b=[value(observed,s) for s in (ours,bases)]
    differences=[100*(value(sample,ours)-value(sample,bases)) for sample in draws]
    return {'resource_aware_policy_count':len(ours),'baseline_and_ablation_count':len(bases),
        'resource_aware_ids':[points[i]['configuration_id'] for i in ours],
        'baseline_and_ablation_ids':[points[i]['configuration_id'] for i in bases],
        'equal_accuracy':equal_accuracy,'equal_budget':equal_budget,
        'joint_budget':{'gpu_usd_per_query_cap':float(observed[baseline,2]),'mean_latency_cap_seconds':float(observed[baseline,3]),
            'voc_accuracy':a if np.isfinite(a) else None,'baseline_accuracy':b if np.isfinite(b) else None,
            'advantage_pp':float(100*(a-b)) if np.isfinite([a,b]).all() else None,'advantage_pp_interval':interval(differences)},
        'scope':f'Objective-isolation check: {len(ours)} joint-resource policies versus all{len(bases)} other measured controls, including accuracy-only/token-only where present. Same common-block draws; exploratory expected-mixture comparison, no new observations.'}


def one_dimensional(rows, metric, grid, inverse=False):
    c = np.array([p[metric] for p in rows]); a = np.array([p['accuracy'] for p in rows])
    if inverse:
        return [float(minimum_cost_at_quality(c[:, None], a[:, None], float(q))[0]) for q in grid]
    return fixed_mixture_envelope(np.repeat(c[:, None], len(grid), axis=1),
                                 np.repeat(a[:, None], len(grid), axis=1), np.asarray(grid)).tolist()


def joint_optimum(costs, latencies, accuracy, cost_cap, latency_cap):
    """Exact attainable sample accuracy under BOTH physical-resource caps."""
    c, l, a = (np.asarray(values, float) for values in (costs, latencies, accuracy))
    require(c.ndim == 1 and len(c) > 0 and c.shape == l.shape == a.shape,
            'Joint resources need aligned nonempty policy vectors')
    require(np.isfinite(np.r_[c, l, a, cost_cap, latency_cap]).all() and
            (c > 0).all() and (l > 0).all() and ((a >= -1e-12) & (a <= 1+1e-12)).all() and
            cost_cap >= 0 and latency_cap >= 0, 'Invalid measured joint resources')
    a = np.clip(a, 0., 1.)  # Roundoff in non-binary block weights, never raw grades.
    cs, ls = c.max(), l.max()
    solved = linprog(-a, A_ub=[c/cs, l/ls], b_ub=[cost_cap/cs, latency_cap/ls],
        A_eq=np.ones((1, len(c))), b_eq=[1.], bounds=(0, None), method='highs')
    if solved.status == 2:
        return float('nan')
    require(solved.success, 'Joint envelope optimization failed')
    require(c@solved.x <= cost_cap + 1e-7*cs and l@solved.x <= latency_cap + 1e-7*ls,
            'Joint envelope exceeded a measured resource cap')
    return float(a@solved.x)


def design(x, center=None, scale=None):
    x = np.log(np.asarray(x, float))
    center = float(x.mean()) if center is None else center
    scale = max(float(x.std()), 1e-6) if scale is None else scale
    z = (x - center) / scale
    return np.array([np.ones_like(z), z, z*z]).T, center, scale


def bounded_fit(costs, accuracy, n, ridge, grid):
    x, center, scale = design(costs); target = logit((n*np.asarray(accuracy) + .5)/(n+1))
    penalty = np.diag([0., ridge, ridge]); coefficients = np.linalg.solve(x.T@x + penalty, x.T@target)
    xx, _, _ = design(grid, center, scale)
    return expit(xx@coefficients)


def fitted_slice(points, indices, draws, metric):
    require(len(indices) >= 5, 'Fit needs at least five actual configurations')
    costs = np.array([points[i][metric] for i in indices]); acc = np.array([points[i]['accuracy'] for i in indices])
    n = points[0]['query_count']; grid = np.geomspace(costs.min(), costs.max(), 160)
    scores = []
    for ridge in (.1, 1., 10., 100.):
        errors = []
        for held in range(len(indices)):
            keep = np.arange(len(indices)) != held
            predicted = bounded_fit(costs[keep], acc[keep], n, ridge, [costs[held]])[0]
            errors.append(float((predicted - acc[held])**2))
        scores.append({'ridge': ridge, 'leave_configuration_out_mse': float(np.mean(errors))})
    selected = min(scores, key=lambda r: (r['leave_configuration_out_mse'], -r['ridge']))
    constant = float(np.mean([(np.delete(acc, i).mean() - a)**2 for i, a in enumerate(acc)]))
    curves = []
    field = METRICS.index(metric)
    for sample in draws[:1000]:
        # The measured coordinate can also vary under block resampling. No
        # extrapolation: each band's contribution is restricted to that draw.
        c = sample[indices, field]; a = sample[indices, 0]
        values = bounded_fit(c, a, n, selected['ridge'], grid)
        values[(grid < c.min()) | (grid > c.max())] = np.nan
        curves.append(values)
    curves = np.asarray(curves); band = []
    for j in range(len(grid)):
        feasible = np.isfinite(curves[:, j])
        band.append({'feasible_fraction': float(feasible.mean()),
            'conditional_percentile_band': np.quantile(curves[feasible, j], [.025, .975]).tolist() if feasible.any() else None})
    return {'configuration_ids': [points[i]['configuration_id'] for i in indices], 'metric': metric,
        'grid': grid.tolist(), 'fitted_accuracy': bounded_fit(costs, acc, n, selected['ridge'], grid).tolist(),
        'selected': selected, 'selection_grid': scores, 'constant_leave_configuration_out_mse': constant,
        'improves_over_constant_cv': selected['leave_configuration_out_mse'] < constant,
        'uncertainty': band, 'band_scope': 'Exploratory paired-block percentile bands, conditional on in-range draws; not a confidence guarantee after ridge selection.',
        'range': [float(costs.min()), float(costs.max())], 'forced_monotonicity_or_u_shape': False,
        'model': 'Ridge quadratic in log measured resource with bounded logistic response; fixed controlled policy slice only.'}


def direct_contrast(ids,observed,draws,primary,baseline):
    contrast={'candidate':ids[primary],'baseline':ids[baseline],
        'accuracy_difference_pp':float(100*(observed[primary,0]-observed[baseline,0])),
        'accuracy_difference_pp_interval':interval(100*(draws[:,primary,0]-draws[:,baseline,0]))}
    for j,name in ((1,'token_saving_percent'),(2,'gpu_dollar_saving_percent'),(3,'latency_saving_percent')):
        contrast[name]=float(100*(1-observed[primary,j]/observed[baseline,j]))
        contrast[name+'_interval']=interval(100*(1-draws[:,primary,j]/draws[:,baseline,j]))
    return contrast


def analyze(audit_path, root, samples=10000,configurations_fn=configurations,candidate_label='Joint VoC v2',
            evaluation_directory='test',exploratory_pilot=False):
    audit_path, root = Path(audit_path), Path(root); audit = json.loads(audit_path.read_text())
    require(audit['status'] == 'passed' and not audit['raw_files_rewritten'] and not audit.get('fixture_only',False), 'Require real audited data')
    points = audit['summary']['configurations']; suite = groups(points,configurations_fn); ids = [p['configuration_id'] for p in points]
    blocks = audit['test']['questions'] // 8; matrix = np.zeros((blocks, len(points), len(METRICS)))
    for cell in configurations_fn():
        i = ids.index(cell['configuration_id']); batches = read_jsonl(root / evaluation_directory / cell['name'] / 'batches.jsonl')
        for block in range(blocks):
            values = [b for b in batches if b['block_index'] == block]; queries = [q for b in values for q in b['queries']]
            require(len(queries) == 8 and len({q['problem_id'] for q in queries}) == 8, 'Unbalanced block')
            matrix[block, i] = [np.mean([q['correct'] for q in queries]), np.mean([q['full_generated_tokens'] for q in queries]),
                sum(b['wall_seconds'] for b in values)/8*audit['price']['gpu_usd_per_hour']/3600,
                np.mean([q['latency_seconds'] for q in queries])]
    observed = np.array([[p[k] for k in METRICS] for p in points])
    require(np.max(np.abs(matrix.mean(axis=0) - observed)) < 1e-7, 'Block and whole-cohort means differ')
    require(samples >= 1000 and blocks >= (4 if exploratory_pilot else 8), 'Need adequate common-block draws')
    require(not exploratory_pilot or audit['test']['role']=='fresh_small_pilot', 'Small-pilot flag requires an audited pilot role')
    rng = np.random.default_rng(20261111)
    indices = rng.integers(blocks, size=(samples, blocks))
    # Avoid a samples x blocks x policies x metrics allocation.
    weights = np.array([np.bincount(row, minlength=blocks)/blocks for row in indices])
    draws = np.einsum('sb,bpm->spm', weights, matrix)
    primary = ids.index(audit['primary_configuration']); baseline = ids.index(audit['primary_baseline'])
    contrast=direct_contrast(ids,observed,draws,primary,baseline)
    secondary=[direct_contrast(ids,observed,draws,primary,ids.index(name)) for name in audit.get('secondary_baselines',())]
    equal_accuracy = []; equal_budget = []
    ours = suite[candidate_label]; bases = suite['All baselines']
    for field in (2, 3):
        for target in (.6, .7, .75, .8):
            a = minimum_cost_at_quality(observed[ours, field, None], observed[ours, 0, None], target)[0]
            b = minimum_cost_at_quality(observed[bases, field, None], observed[bases, 0, None], target)[0]
            aa = minimum_cost_at_quality(draws[:, ours, field].T, draws[:, ours, 0].T, target)
            bb = minimum_cost_at_quality(draws[:, bases, field].T, draws[:, bases, 0].T, target)
            equal_accuracy.append({'target_accuracy': target, 'metric': METRICS[field],
                'voc_resource': float(a) if np.isfinite(a) else None, 'baseline_resource': float(b) if np.isfinite(b) else None,
                'saving_percent': float(100*(1-a/b)) if np.isfinite([a,b]).all() else None,
                'saving_percent_interval': interval(100*(1-aa/bb))})
        # Predeclared policy versus the full baseline envelope at the same cap.
        for endpoint in (primary, baseline):
            cap = observed[endpoint, field]
            a = fixed_mixture_envelope(observed[ours, field, None], observed[ours, 0, None], np.array([cap]))[0]
            b = fixed_mixture_envelope(observed[bases, field, None], observed[bases, 0, None], np.array([cap]))[0]
            # Bootstrap cap moves with the named reference; no fixed noisy cap.
            aa = fixed_mixture_envelope(draws[:, ours, field].T, draws[:, ours, 0].T, draws[:, endpoint, field])
            bb = fixed_mixture_envelope(draws[:, bases, field].T, draws[:, bases, 0].T, draws[:, endpoint, field])
            equal_budget.append({'metric': METRICS[field], 'cap_reference': ids[endpoint], 'resource_cap': float(cap),
                'voc_accuracy': float(a) if np.isfinite(a) else None, 'baseline_accuracy': float(b) if np.isfinite(b) else None,
                'advantage_pp': float(100*(a-b)) if np.isfinite([a,b]).all() else None,
                'advantage_pp_interval': interval(100*(aa-bb))})
    joint_budget = []
    for endpoint in (primary, baseline):
        cap = observed[endpoint, [2, 3]]
        def value(sample, selected, caps):
            return joint_optimum(sample[selected, 2], sample[selected, 3], sample[selected, 0], *caps)
        a, b = (value(observed, selected, cap) for selected in (ours, bases))
        # Both noisy caps move together with the same named policy in each
        # common-block draw. Infeasible draws remain NaN for interval().
        differences = [100*(value(sample, ours, sample[endpoint, [2, 3]]) -
                            value(sample, bases, sample[endpoint, [2, 3]])) for sample in draws]
        joint_budget.append({'cap_reference': ids[endpoint], 'gpu_usd_per_query_cap': float(cap[0]),
            'mean_latency_cap_seconds': float(cap[1]),
            'voc_accuracy': a if np.isfinite(a) else None, 'baseline_accuracy': b if np.isfinite(b) else None,
            'advantage_pp': float(100*(a-b)) if np.isfinite([a, b]).all() else None,
            'advantage_pp_interval': interval(differences)})
        print(json.dumps({'joint_budget_bootstrap_complete': ids[endpoint], 'draws': samples}), flush=True)
    cells = {c['configuration_id']: c for c in configurations_fn()}
    slices={'Fixed budgets / batch 8':[i for i,p in enumerate(points) if cells[p['configuration_id']]['family']=='fixed']}
    risk_indices=[i for i,p in enumerate(points) if cells[p['configuration_id']]['family']=='risk']
    if risk_indices:slices['Risk-aware VoC / price sweep']=risk_indices
    advantage_indices=[i for i,p in enumerate(points) if cells[p['configuration_id']]['family']=='advantage']
    if advantage_indices:slices['Stop-relative Advantage VoC / price sweep']=advantage_indices
    fits = {name: {metric: fitted_slice(points, selected, draws, metric) for metric in METRICS[2:]} for name,selected in slices.items() if len(selected)>=5}
    return {'status': 'complete', 'source_audit_sha256': digest(audit_path), 'source_sha256': digest(__file__),
        'points': points, 'groups': {name:[ids[i] for i in selected] for name,selected in suite.items()},
        'primary_direct_contrast': contrast, 'secondary_direct_contrasts':secondary,'equal_accuracy': equal_accuracy, 'equal_budget': equal_budget,
        'joint_budget': joint_budget,
        'fits': fits, 'blocks': blocks, 'questions': audit['test']['questions'], 'bootstrap_draws': samples,'gpu_model':audit['price']['gpu_model'],
        'candidate_label':candidate_label,'objective_isolation':objective_comparison(points,observed,draws,baseline,configurations_fn),
        'bootstrap_unit': f'The same eight-question block resampled jointly across all {len(points)} configurations, same batch8.',
        'frontier_scope': 'Sample-estimated input-independent expected mixtures, no fitted superiority, switching/loading overhead excluded.',
        'selection_scope': 'One predeclared direct primary contrast. Matched frontiers and fitted slices exploratory; no simultaneous significance claim.',
        'fitted_values_used_for_advantage_metrics': False, 'infeasible_resamples_dropped': False,
        'exploratory_pilot':bool(exploratory_pilot),
        'interval_interpretation':'Four-block pilot percentile summaries are descriptive and do not establish population equality/noninferiority.' if exploratory_pilot else 'Pointwise paired-block bootstrap; no simultaneous guarantee.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('audit', 'root', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--samples', type=int, default=10000); args=parser.parse_args()
    report=analyze(args.audit,args.root,args.samples)
    with Path(args.output).open('x') as handle:
        handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['primary_direct_contrast']))


if __name__=='__main__':
    main()
