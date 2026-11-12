"""Inference trade-offs of frozen policies, with jointly resampled frontiers.

Run on an analysis copy: strict validation regenerates its summary.json.
Mixture weights estimated from test outcomes are exploratory diagnostics, not
new online policies or evidence of test-independent weight selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.plot_comparison import fixed_mixture_envelope, interval, save_figure
from voc_controller.compare import summarize
from voc_controller.pipeline import read_jsonl
from voc_controller.tradeoff import _fixed, _replay, randomized_frontier

OURS = 'VoC_GainCost_'
PRIMARY = OURS + 'lambda_0.1'
METRICS = ('full_generated_tokens', 'full_solver_s')
QUALITY_TARGETS = (.6, .7, .8)
ROLE_LABELS={'primary':'Primary','supplementary':'Supplementary',
             'pooled-supplementary':'Supplementary pooled','followup-pilot':'Follow-up pilot'}
FAMILIES = {
    'GainCost': ('#2563eb', '*', 'VoC gain/cost (ours)'),
    'Confidence': ('#a16207', '^', 'Learned confidence'),
    'LegacyNewData': ('#7c3aed', 'D', 'Legacy, same training data'),
    'LegacyFrozen20': ('#94a3b8', 'P', 'Legacy, old 20-question data'),
    'SelfAssess': ('#0d9488', 's', 'LLM self-assessment'),
    'Fixed': ('#475569', 'o', 'Fixed action rules'),
}


def family(name):
    if name.startswith(OURS):
        return 'GainCost'
    return next((key for key in FAMILIES if name.startswith(key)), 'Fixed')


def minimum_cost_at_quality(costs, accuracies, target):
    """LP optimum for input-independent mixtures, vectorized over joint draws.

    One accuracy constraint implies an optimum using at most two policies.
    Include pure policies exceeding the target; do not extrapolate a frontier.
    Infeasible columns return NaN and remain present in feasibility accounting.
    """
    costs, accuracies = np.asarray(costs, float), np.asarray(accuracies, float)
    if costs.ndim != 2 or costs.shape != accuracies.shape or not len(costs):
        raise ValueError('Expected matching nonempty policy-by-draw matrices')
    target = np.asarray(target, float)
    if target.ndim > 1 or (target.ndim == 1 and target.shape != (costs.shape[1],)):
        raise ValueError('Targets must be scalar or one per joint draw')
    if (not np.isfinite(costs).all() or not np.isfinite(accuracies).all() or (costs < 0).any()
            or (accuracies < 0).any() or (accuracies > 1).any()
            or not np.isfinite(target).all() or (target < 0).any() or (target > 1).any()):
        raise ValueError('Costs and accuracies must be finite; costs nonnegative')
    best = np.full(costs.shape[1], np.inf)
    for cost, accuracy in zip(costs, accuracies):
        best = np.minimum(best, np.where(accuracy >= target-1e-12, cost, np.inf))
    for a, b in combinations(range(len(costs)), 2):
        difference = accuracies[b]-accuracies[a]
        weight = np.divide(target-accuracies[a], difference,
                           out=np.full_like(best, np.nan), where=np.abs(difference) > 1e-12)
        feasible = (weight >= 0) & (weight <= 1)
        cost = costs[a]+weight*(costs[b]-costs[a])
        best = np.minimum(best, np.where(feasible, cost, np.inf))
    return np.where(np.isfinite(best), best, np.nan)


def finite_interval(draws):
    finite = np.isfinite(draws)
    return {'bootstrap_95': interval(draws) if finite.all() else None,
            'feasible_resample_fraction': float(finite.mean())}


def analyze(directory, samples=20000, fixture_preview=False):
    if type(samples) is not int or samples <= 0:
        raise ValueError('Use a positive number of question-bootstrap draws')
    directory = Path(directory)
    summary = summarize(directory, bootstrap_samples=samples)
    manifest = json.loads((directory/'manifest.json').read_text())
    if not summary['score_ready_for_reporting'] and not (
            fixture_preview and manifest['fixture_only'] and manifest['status'] == 'complete'):
        raise ValueError('Refuse final plots from incomplete or failed comparison')
    items = read_jsonl(directory/'states.jsonl')
    outcomes = {}
    for row in read_jsonl(directory/'rollouts.jsonl'):
        outcomes.setdefault((row['state_id'], row['action']), []).append(row)
    policies = _fixed(items, outcomes)
    for name in manifest['frozen_models']:
        policies[name] = _replay(items, outcomes, lambda item, n=name: (
            item['policies'][n]['action'], item['policies'][n]['controller_s'],
            item['policies'][n].get('overhead', {})))
    # Charge eligibility and the complete dispatch/LLM-controller call exactly once.
    for rows in policies.values():
        for item, row in zip(items, rows):
            row['full_solver_s'] += item['eligibility_s']+row['controller_s_cpu']
        rows.sort(key=lambda row: row['question_key'])
    keys = [r['question_key'] for r in next(iter(policies.values()))]
    if len(set(keys)) != len(keys) or any([r['question_key'] for r in rows] != keys for rows in policies.values()):
        raise ValueError('Need the same unique sorted questions for every policy')
    ours = [name for name in policies if name.startswith(OURS)]
    baselines = [name for name in policies if name not in ours]
    if not ours or not baselines or (not fixture_preview and PRIMARY not in ours):
        raise ValueError('Missing preregistered candidate or reference family')
    n = len(keys)
    rng = random.Random(42)
    indices = np.asarray([rng.choices(range(n), k=n) for _ in range(samples)])
    means, draws, points = {}, {}, []
    reported = {p['name']: p for p in summary['policies']}
    for name, rows in policies.items():
        means[name], draws[name] = {}, {}
        for metric in ('accuracy', *METRICS):
            values = np.asarray([row[metric] for row in rows], float)
            means[name][metric] = float(values.mean())
            draws[name][metric] = values[indices].mean(axis=1)
            summary_key = metric if metric == 'accuracy' else 'mean_'+metric
            if not np.isclose(means[name][metric], reported[name][summary_key], atol=1e-12, rtol=0):
                raise ValueError('Analysis and official cost accounting disagree')
        point = {'name': name, 'family': family(name), 'questions': n, **means[name],
                 'pointwise_bootstrap_95': {m: interval(v) for m, v in draws[name].items()},
                 'actions': reported[name]['action_counts_questions']}
        points.append(point)
    for name in summary['paired_vs_continue']:
        actual = interval(draws[name]['accuracy']-draws['CONTINUE_ELSE_STOP']['accuracy'])
        expected = summary['paired_vs_continue'][name]['accuracy']['bootstrap_95']
        if not all(np.isclose(actual[k], expected[k], atol=1e-12, rtol=0) for k in ('low', 'high')):
            raise ValueError('Sorted paired question intervals disagree')

    def matrix(names, metric, sampled):
        return np.asarray([draws[a][metric] if sampled else [means[a][metric]] for a in names])

    for point in points:
        name = point['name']
        if name not in ours:
            continue
        point['same_budget_gap_vs_all_baseline_mixtures'] = {}
        for metric in METRICS:
            empirical = fixed_mixture_envelope(matrix(baselines, metric, False),
                matrix(baselines, 'accuracy', False), np.asarray([means[name][metric]]))[0]
            resampled = fixed_mixture_envelope(matrix(baselines, metric, True),
                matrix(baselines, 'accuracy', True), draws[name][metric])
            point['same_budget_gap_vs_all_baseline_mixtures'][metric] = {
                'mean_accuracy_gap': means[name]['accuracy']-float(empirical) if np.isfinite(empirical) else None,
                **finite_interval(draws[name]['accuracy']-resampled)}

    quality = []
    for metric in METRICS:
        for target in QUALITY_TARGETS:
            row = {'cost_metric': metric, 'target_accuracy': target}
            samples_by_group = {}
            for key, names in (('ours', ours), ('all_baselines', baselines)):
                value = minimum_cost_at_quality(matrix(names, metric, False), matrix(names, 'accuracy', False), target)[0]
                sampled = minimum_cost_at_quality(matrix(names, metric, True), matrix(names, 'accuracy', True), target)
                row[key] = {'minimum_mean_cost': float(value) if np.isfinite(value) else None,
                            **finite_interval(sampled)}
                samples_by_group[key] = sampled
            a, b = row['ours']['minimum_mean_cost'], row['all_baselines']['minimum_mean_cost']
            with np.errstate(divide='ignore', invalid='ignore'):
                savings = 1-samples_by_group['ours']/samples_by_group['all_baselines']
            row['saving_fraction'] = {'mean': 1-a/b if a is not None and b is not None and b > 0 else None,
                                      **finite_interval(savings)}
            quality.append(row)
    paired = {}
    if PRIMARY in means:
        for name in ('LegacyNewData_lambda_0.1', 'Confidence_lambda_0.1',
                     'SelfAssess_lambda_0.1', 'CONTINUE_ELSE_STOP'):
            if name not in means:
                continue
            delta = {m: {'mean_difference': means[PRIMARY][m]-means[name][m],
                         'bootstrap_95': interval(draws[PRIMARY][m]-draws[name][m])}
                     for m in ('accuracy', *METRICS)}
            utility = (draws[PRIMARY]['accuracy']-draws[name]['accuracy']-.1*
                       (draws[PRIMARY]['full_generated_tokens']-draws[name]['full_generated_tokens'])/1024)
            delta['utility'] = {'penalty_per_1024_generated_tokens': .1,
                'mean_difference': delta['accuracy']['mean_difference']-.1*delta['full_generated_tokens']['mean_difference']/1024,
                'bootstrap_95': interval(utility)}
            paired[name] = delta
    return {'fixture_preview': bool(manifest['fixture_only']), 'questions': n, 'points': points,
        'paired_repeats_per_action':manifest['settings']['repeats'],
        'analysis_role':manifest.get('analysis_role','primary'),
        'primary_policy': PRIMARY, 'baseline_names': baselines, 'quality_targets': quality,
        'all_recorded_costs': summary['policies'],
        'prespecified_primary_paired_comparisons': paired,
        'bootstrap': {'samples': samples, 'seed': 42, 'unit': 'question, paired repeats averaged',
            'ordering': 'Sorted normalized question text; shared Python random.Random draws',
            'note': 'Pointwise descriptive intervals, not simultaneous. Zero-width empirical resampling is not population certainty. Infeasible draws never silently dropped; any infeasibility suppresses interval.'},
        'mixture_note': 'All baseline and candidate hulls are sample-estimated exploratory input-independent mixtures. Test outcomes estimate mixture weights; weights were not selected before deployment.',
        'cost_note': 'Inference only: checkpoint once + chosen action + tools + eligibility + complete controller overhead. Training collection, model loading, idle time and billing separate. Tokens are a proxy; solo measured seconds also shown.',
        'input_sha256': {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                         for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')},
        'plot_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def hull(points, metric):
    return randomized_frontier([{'name': p['name'], 'accuracy': p['accuracy'],
                                'mean_full_generated_tokens': p[metric]} for p in points])


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelcolor': '#334155', 'text.color': '#0f172a',
        'axes.edgecolor': '#cbd5e1', 'grid.color': '#e2e8f0',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white'})


def draw_interval(axis, x, bounds, *, scale=1., color='#2563eb', capsize=4, lw=1.2, zorder=4):
    """Draw the actual percentile bounds even when they exclude the estimate.

    An optimized-frontier bootstrap interval need not contain its point
    estimate. Anchoring a symmetric errorbar at the interval midpoint avoids
    clipping a negative error length and silently changing an endpoint.
    The point estimate is drawn separately by the caller.
    """
    if bounds is None:
        return
    low, high = scale*bounds['low'], scale*bounds['high']
    if not np.isfinite([low, high]).all() or low > high:
        raise ValueError('Need finite ordered interval endpoints')
    axis.errorbar(x, (low+high)/2, yerr=(high-low)/2, fmt='none',
                  color=color, capsize=capsize, lw=lw, zorder=zorder)


def plot_frontier(report, metric, output):
    style()
    points = report['points']
    ours = [p for p in points if p['family'] == 'GainCost']
    baseline = [p for p in points if p['family'] != 'GainCost']
    fig, (ax, gap_ax) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={'width_ratios': [1.2, 1]})
    fig.subplots_adjust(left=.065, right=.98, top=.79, bottom=.23, wspace=.28)
    title = 'Inference cost–accuracy trade-off'
    if report['fixture_preview']:
        title = 'FIXTURE PREVIEW — '+title
    fig.suptitle(title, x=.065, y=.965, ha='left', fontsize=21, fontweight='bold')
    role=ROLE_LABELS[report['analysis_role']]
    fig.text(.065, .91, f"{role} · {report['questions']} held-out questions · {report['paired_repeats_per_action']} repeats/action · frozen policies · full overhead", color='#475569')
    for group, color, ls in ((baseline, '#475569', '--'), (ours, '#2563eb', '-')):
        frontier = hull(group, metric)
        ax.plot([p['mean_full_generated_tokens'] for p in frontier], [100*p['accuracy'] for p in frontier],
                ls, color=color, lw=1.8, zorder=2)
    xx = np.linspace(min(p[metric] for p in points), max(p[metric] for p in points)*1.06, 300)
    envelope = fixed_mixture_envelope(np.asarray([[p[metric]]*len(xx) for p in baseline]),
        np.asarray([[p['accuracy']]*len(xx) for p in baseline]), xx)
    ax.fill_between(xx, 0, 100*envelope, color='#e2e8f0', alpha=.35, zorder=0)
    for key, (color, marker, label) in FAMILIES.items():
        group = [p for p in points if p['family'] == key]
        if not group:
            continue
        ax.scatter([p[metric] for p in group], [100*p['accuracy'] for p in group],
            c=color, marker=marker, s=145 if key == 'GainCost' else 43,
            edgecolors='white', linewidths=.7, zorder=5 if key == 'GainCost' else 3)
    primary = next((p for p in ours if p['name'] == PRIMARY), None)
    if primary:
        ci = primary['pointwise_bootstrap_95']['accuracy']
        draw_interval(ax, primary[metric], ci, scale=100)
        gap = primary['same_budget_gap_vs_all_baseline_mixtures'][metric]['mean_accuracy_gap']
        if gap is not None:
            x, y = primary[metric], 100*primary['accuracy']
            ax.annotate('', xy=(x, y), xytext=(x, y-100*gap),
                arrowprops={'arrowstyle': '<->', 'color': '#0f172a', 'lw': 1.3}, zorder=6)
        label = f'Same-cost gap {100*gap:+.2f} pp' if gap is not None else 'Same-cost gap N/A'
        ax.annotate('Prespecified λ=0.1\n'+label, (primary[metric], 100*primary['accuracy']),
            xytext=(12, 28), textcoords='offset points', fontsize=9,
            arrowprops={'arrowstyle': '-', 'color': '#64748b'},
            bbox={'boxstyle': 'round,pad=.35', 'fc': 'white', 'ec': '#e2e8f0', 'alpha': .94})
    gap_groups = {}
    missing = []
    for p in ours:
        gap = p['same_budget_gap_vs_all_baseline_mixtures'][metric]
        value = gap['mean_accuracy_gap']
        if value is None:
            missing.append(p['name'].rsplit('_',1)[1])
            continue
        bounds = gap['bootstrap_95']
        gap_ax.plot(p[metric], 100*value, '*', ms=15 if p['name'] == PRIMARY else 11,
                    color='#2563eb', zorder=5)
        draw_interval(gap_ax, p[metric], bounds, scale=100)
        key = (round(p[metric], 6), round(value, 8))
        group = gap_groups.setdefault(key, {'x':p[metric], 'y':100*value, 'lambdas':[]})
        group['lambdas'].append(p['name'].rsplit('_',1)[1])
    # Separate labels for nearby cost points without jittering measurements.
    groups = sorted(gap_groups.values(), key=lambda group: group['x'])
    span = max((group['x'] for group in groups), default=1)-min((group['x'] for group in groups), default=0)
    clusters = []
    for group in groups:
        if not clusters or group['x']-clusters[-1][-1]['x'] > .08*span:
            clusters.append([])
        clusters[-1].append(group)
    midpoint = (min((g['x'] for g in groups), default=0)+max((g['x'] for g in groups), default=1))/2
    for cluster in clusters:
        for index, group in enumerate(sorted(cluster, key=lambda group: group['y'])):
            labels = [', '.join(group['lambdas'][j:j+3]) for j in range(0,len(group['lambdas']),3)]
            left = group['x'] > midpoint
            offset = 10 if len(cluster)==1 else 28*(index-(len(cluster)-1)/2)
            gap_ax.annotate('λ='+',\n'.join(labels), (group['x'],group['y']),
                xytext=(-8 if left else 8, offset), textcoords='offset points', fontsize=8,
                ha='right' if left else 'left', va='center',
                arrowprops={'arrowstyle':'-', 'color':'#94a3b8', 'lw':.6})
    gap_ax.axhline(0, color='#475569', lw=1.2)
    if missing:
        gap_ax.text(.02,.98,'N/A at λ='+', '.join(missing)+'\nNo baseline meets these measured budgets.',
                    transform=gap_ax.transAxes,va='top',fontsize=8,color='#64748b')
    gap_ax.set_ylabel('Accuracy above all-baseline mixture frontier (pp)')
    gap_ax.set_title('B  |  Accuracy difference at the same budget', loc='left', fontsize=12, pad=15)
    ax.set_title('A  |  Accuracy and cost of every frozen policy', loc='left', fontsize=12, pad=15)
    ax.set_ylabel('Answer accuracy (%)')
    low = min(p['accuracy'] for p in points)*100
    high = max(p['accuracy'] for p in points)*100
    if primary:
        low = min(low,100*primary['pointwise_bootstrap_95']['accuracy']['low'])
        high = max(high,100*primary['pointwise_bootstrap_95']['accuracy']['high'])
    ax.set_ylim(max(0,low-7), min(100.5, high+8))
    xlabel = 'Mean generated tokens per question' if metric == 'full_generated_tokens' else 'Mean solo inference time per question (s)'
    for axis in (ax,gap_ax):
        axis.set_xlabel(xlabel, labelpad=10)
        axis.grid(True, alpha=.65, lw=.6)
        axis.set_axisbelow(True)
        axis.margins(x=.1)
    low_cost,high_cost=min(p[metric] for p in ours),max(p[metric] for p in ours)
    cost_margin=max(.05*(high_cost-low_cost),.05*max(high_cost,1e-9))
    gap_ax.set_xlim(low_cost-cost_margin,high_cost+cost_margin)
    handles = [Line2D([],[],linestyle='none',color=c,marker=m,markersize=10 if key=='GainCost' else 7,label=label)
               for key,(c,m,label) in FAMILIES.items() if any(p['family']==key for p in points)]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.055,.085), ncol=3, frameon=False, fontsize=9)
    fig.text(.065,.04,'Lines: sample-estimated policy mixtures. Shading: region dominated by baseline mixtures. All points, including losses, retained.', fontsize=8,color='#64748b')
    fig.text(.065,.014,'Bars: pointwise 95% question bootstrap (prespecified point on left); exploratory comparisons. Zero-width intervals do not imply population certainty.', fontsize=8,color='#64748b')
    save_figure(fig, Path(output)/('inference-tradeoff-tokens' if metric == 'full_generated_tokens' else 'inference-tradeoff-latency'))
    plt.close(fig)


def plot_quality(report, output):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    fig.subplots_adjust(left=.075, right=.98, top=.78, bottom=.22, wspace=.27)
    fig.suptitle(('FIXTURE PREVIEW — ' if report['fixture_preview'] else '')+'Cost needed for the same answer quality',
                 x=.075,y=.96,ha='left',fontsize=20,fontweight='bold')
    role=ROLE_LABELS[report['analysis_role']]
    fig.text(.075,.9,role+' · predeclared accuracy targets · minimum sample-estimated mixture cost · lower is better',color='#475569')
    for ax, metric in zip(axes,METRICS):
        rows = [r for r in report['quality_targets'] if r['cost_metric']==metric]
        finite = [r[k]['minimum_mean_cost'] for r in rows for k in ('ours','all_baselines') if r[k]['minimum_mean_cost'] is not None]
        finite += [r[k]['bootstrap_95']['high'] for r in rows for k in ('ours','all_baselines') if r[k]['bootstrap_95']]
        upper = max(finite,default=1)*1.4
        for i,row in enumerate(rows):
            for offset,key,color,label in ((-.18,'all_baselines','#64748b','All baselines'),(.18,'ours','#2563eb','VoC gain/cost')):
                point = row[key]; value=point['minimum_mean_cost']
                if value is None:
                    ax.text(i+offset,upper*.065,'N/A',ha='center',color=color,fontweight='bold',fontsize=9)
                    continue
                ax.bar(i+offset,value,width=.31,color=color,alpha=.9,label=label if i==0 else None)
                bounds=point['bootstrap_95']
                draw_interval(ax, i+offset, bounds, color='#334155', capsize=3, lw=1)
                ax.text(i+offset,value+upper*.02,f'{value:.1f}',ha='center',fontsize=9)
            saving=row['saving_fraction']['mean']
            ax.text(i,upper*.9,'Saving N/A' if saving is None else f'Saving {saving*100:+.1f}%',ha='center',fontsize=9)
        ax.set_xticks(range(len(rows)),[f'{r["target_accuracy"]:.0%} accuracy' for r in rows])
        ax.set_xlim(-.6,len(rows)-.4)
        ax.set_ylim(0,upper)
        ax.set_ylabel('Mean generated tokens per question' if metric==METRICS[0] else 'Mean solo inference seconds per question')
        ax.grid(axis='y',alpha=.65,lw=.6); ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([],[],color='#64748b',lw=9,label='All-baseline mixtures'),
                        Line2D([],[],color='#2563eb',lw=9,label='VoC gain/cost mixtures')],
               loc='lower left',bbox_to_anchor=(.065,.09),ncol=2,frameon=False)
    fig.text(.075,.045,'N/A means the target was not reached; it is never treated as zero cost. Bars use exploratory test-estimated mixture weights.',fontsize=8,color='#64748b')
    fig.text(.075,.016,'95% bootstrap cost intervals shown only when all resamples are feasible. Feasibility fractions and savings intervals are in the analysis JSON.',fontsize=8,color='#64748b')
    save_figure(fig,Path(output)/'same-quality-cost'); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--samples',type=int,default=20000)
    parser.add_argument('--fixture-preview',action='store_true')
    parser.add_argument('--role',choices=('primary','supplementary','pooled-supplementary'))
    args=parser.parse_args()
    destination=Path(args.output); destination.mkdir(parents=True,exist_ok=False)
    report=analyze(args.input,args.samples,args.fixture_preview)
    if args.role:
        if report['analysis_role']=='pooled-supplementary' and args.role!='pooled-supplementary':
            raise ValueError('Cannot relabel a derived pooled analysis as the primary endpoint')
        report['analysis_role']=args.role
    (destination/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (destination/'policy-points.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['name','family','questions','accuracy',*METRICS])
        writer.writeheader();writer.writerows({k:p[k] for k in writer.fieldnames} for p in report['points'])
    for metric in METRICS: plot_frontier(report,metric,destination)
    plot_quality(report,destination)
    print(json.dumps({'questions':report['questions'],'points':len(report['points']), 'output':str(destination)}))


if __name__=='__main__':
    main()
