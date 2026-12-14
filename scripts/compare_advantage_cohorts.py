"""Show both fixed official-test cohorts separately; never pool to select a winner."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.audit_compare_study import digest, require


BASE = 'Qwen/Qwen3-0.6B::Fixed_512_batch_8'
PRIMARY = 'Qwen/Qwen3-0.6B::AdvantageVoC_price_0.05_batch_8'
METRICS = ('full_generated_tokens', 'gpu_usd_per_query', 'request_latency_mean_seconds')
NAMES = dict(zip(METRICS, ('Tokens', 'GPU dollars', 'Mean time')))
PARENTS = {'A64': Path('artifacts/advantage-voc-20261112'),
           'B64': Path('artifacts/advantage-replication-20261112')}


def read(path):
    return json.loads(path.read_text())


def collect():
    rows, inputs, direct, ids, model_hashes = [], {}, {}, {}, []
    for label, parent in PARENTS.items():
        audit = read(parent/'AUDIT.json')
        valid = read(parent/'RESULTS_VALIDATION.json')
        analysis = read(parent/'analysis.json')
        tokens = read(parent/'TOKEN_EXPERIMENTS.json')
        ops = read(parent/'OPERATING_POINT_CONTRASTS.json')
        require(audit['status'] == valid['status'] == 'passed'
            and analysis['source_audit_sha256'] == digest(parent/'AUDIT.json')
            and valid['files']['analysis.json'] == digest(parent/'analysis.json')
            and tokens['source_analysis_sha256'] == ops['source_analysis_sha256'] == digest(parent/'analysis.json')
            and all(valid['files'][name] == digest(parent/name) for name in
                ('TOKEN_EXPERIMENTS.json', 'OPERATING_POINT_CONTRASTS.json'))
            and audit['test']['questions'] == analysis['questions'] == 64
            and len(analysis['points']) == 22 and len(analysis['groups']['All baselines']) == 14,
            'Require both complete, audited, validated frozen endpoints')
        ids[label] = set(read(parent/'run/test/manifest.json')['dataset']['ids'])
        model_hashes.append({name: digest(parent/'run/model'/name) for name in
            ('head.json', 'resource-model.json', 'PRIMARY_LOCK.json')})
        inputs[label] = {name: digest(parent/name) for name in
            ('AUDIT.json', 'RESULTS_VALIDATION.json', 'analysis.json',
             'TOKEN_EXPERIMENTS.json', 'OPERATING_POINT_CONTRASTS.json')}
        direct[label] = ops['direct_contrasts']

        def add(experiment, reference, metric, row, value, interval):
            rows.append(dict(cohort=label, experiment=experiment, reference=reference,
                metric=metric, benefit=value, unit='percent_saved' if experiment == 1 else 'accuracy_pp',
                bootstrap_95=interval['bootstrap_95'],
                feasible_resample_fraction=interval['feasible_resample_fraction'],
                source_record=row))

        for r in tokens['equal_accuracy']:
            if r['target_reference'] in ('60%', '70%', '75%', '80%'):
                add(1, r['target_reference'], r['metric'], r, r['saving_percent'], r['saving_percent_interval'])
        for r in tokens['equal_token_budget']:
            add(2, r['cap_reference'], METRICS[0], r, r['advantage_pp'], r['advantage_pp_interval'])
        for r in analysis['equal_budget']:
            add(2, r['cap_reference'], r['metric'], r, r['advantage_pp'], r['advantage_pp_interval'])
        for r in analysis['joint_budget']:
            add(3, r['cap_reference'], 'joint_gpu_dollars_mean_time', r,
                r['advantage_pp'], r['advantage_pp_interval'])

    require(not ids['A64'] & ids['B64'] and model_hashes[0] == model_hashes[1],
            'Replication must use disjoint questions and identical model bytes')
    return dict(status='complete_separate_cohort_comparison', source_sha256=digest(__file__),
        source_artifacts=inputs, questions_per_cohort=64, question_overlap=0,
        frozen_models_identical=True, pooled_inference=False,
        uncertainty='Original within-cohort common-eight-question-block 10,000-draw intervals; no cross-cohort significance test.',
        scope='A64-informed fixed B64 replication. All targets/caps retained. Family frontiers are exploratory expected batch-policy mixtures, not new measured controllers. Caps named after reference policies have cohort-specific measured values.',
        comparisons=rows, all_direct_operating_point_contrasts=direct)


def lookup(report, label, experiment, reference, metric):
    rows = [r for r in report['comparisons'] if
        (r['cohort'], r['experiment'], r['reference'], r['metric']) ==
        (label, experiment, reference, metric)]
    require(len(rows) == 1, 'Missing or duplicated cohort comparison')
    return rows[0]


def figure(report, destination):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelcolor': '#26364a', 'text.color': '#26364a',
        'axes.edgecolor': '#c3ccd7', 'savefig.facecolor': 'white'})
    specs = [
        ('a  Equal sample accuracy', '% resources saved vs baseline envelope',
         [(1, target, metric, target+' · '+NAMES[metric])
          for target in ('75%', '80%') for metric in METRICS]),
        ('b  Equal resource budgets', 'Accuracy advantage (percentage points)',
         [(2, BASE, metric, NAMES[metric]+' cap') for metric in METRICS]),
        ('c  Both constraints', 'Accuracy advantage (percentage points)',
         [(3, ref, 'joint_gpu_dollars_mean_time', name)
          for ref, name in ((BASE, 'Fixed512 caps'), (PRIMARY, 'Primary caps'))]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 7.1),
        gridspec_kw={'width_ratios': [1.22, 1, 1]})
    fig.subplots_adjust(left=.105, right=.975, bottom=.255, top=.79, wspace=.47)
    colors = {'A64': '#6b7f98', 'B64': '#c23b49'}
    for ax, (title, xlabel, comparisons) in zip(axes, specs):
        ax.axvline(0, color='#677587', lw=1, zorder=1)
        finite = [0.]
        for label, offset in (('A64', -.12), ('B64', .12)):
            for i, (experiment, ref, metric, _) in enumerate(comparisons):
                row = lookup(report, label, experiment, ref, metric)
                value, interval = row['benefit'], row['bootstrap_95']
                y = i+offset
                if value is None:
                    ax.text(.985, y, label+' infeasible', transform=ax.get_yaxis_transform(),
                        ha='right', va='center', color=colors[label], fontsize=8.3)
                    continue
                finite.append(value)
                if interval is not None:
                    low, high = interval
                    ax.plot([low, high], [y, y], color=colors[label], lw=1.7, alpha=.7)
                    finite.extend(interval)
                ax.scatter([value], [y], s=48, color=colors[label], marker='o' if label == 'A64' else 'D',
                    edgecolors='white', linewidths=.6, zorder=4)
                ax.annotate(f'{value:+.2f}', (value, y), xytext=(0, -14 if label == 'B64' else 9),
                    textcoords='offset points', ha='center', fontsize=8, color=colors[label])
        lo, hi = min(finite), max(finite)
        span = max(hi-lo, 10.)
        ax.set_xlim(lo-.12*span, hi+.12*span)
        ax.set_yticks(range(len(comparisons)), [x[3] for x in comparisons])
        ax.set_ylim(len(comparisons)-.35, -.65)
        ax.tick_params(axis='y', length=0, pad=8, labelsize=9)
        ax.grid(axis='x', color='#e7ebf0', lw=.7)
        ax.set_axisbelow(True)
        ax.set_title(title, loc='left', fontsize=13, fontweight='bold', pad=18)
        ax.set_xlabel(xlabel, labelpad=15)
    fig.suptitle('Does the resource advantage repeat on fresh questions?', x=.105, y=.96,
        ha='left', fontsize=21, fontweight='bold')
    fig.text(.105, .885, 'Frozen Qwen3-0.6B · identical controller weights · 22 measured policies per cohort · 8 candidates vs all 14 controls',
        fontsize=11.5, color='#586b83')
    handles = [plt.Line2D([], [], marker='o' if label == 'A64' else 'D', color=color,
        ls='', markersize=7, label=label+' · separate 64 questions') for label, color in colors.items()]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.10, .075), frameon=False, ncol=2, fontsize=10)
    fig.text(.105, .145, 'Negative values favor the baseline envelope; positive values favor VoC.',
        fontsize=9, color='#63748a')
    fig.text(.105, .059, 'Lines: within-cohort paired 95% intervals when available; missing intervals reflect infeasible resamples. All gains are exploratory family envelopes.',
        fontsize=8.4, color='#63748a')
    fig.text(.105, .027, 'Reference-policy caps use each cohort’s own measured resources. No pooling, additional observations, fitted gains or imposed curve shapes.',
        fontsize=8.4, color='#63748a')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(destination/('three-experiment-replication.'+extension), dpi=240)
    plt.close(fig)


def export(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    report = collect()
    (destination/'COMPARISON.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (destination/'all-cohort-comparisons.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report['comparisons'][0]))
        writer.writeheader()
        for row in report['comparisons']:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                for k, v in row.items()})
    lines = ['# Separate A64/B64 resource comparisons', '',
        'Same frozen models, disjoint official-test questions. Positive values favor VoC; retain negative and infeasible results. These are exploratory expected batch-policy frontiers against all 14 controls, not a replacement for the registered primary. Reference-policy caps have cohort-specific measured values.', '',
        '| Experiment | Target/cap | Metric | A64 benefit | B64 benefit |',
        '| --- | --- | --- | ---: | ---: |']
    source_rows = [r for r in report['comparisons'] if r['cohort'] == 'A64']
    for row in source_rows:
        other = lookup(report, 'B64', row['experiment'], row['reference'], row['metric'])
        def display(r):
            return 'Infeasible' if r['benefit'] is None else f"{r['benefit']:+.3f}{'%' if r['experiment'] == 1 else 'pp'}"
        lines.append(f"| {row['experiment']} | {row['reference'].split('::')[-1]} | {row['metric']} | {display(row)} | {display(other)} |")
    lines += ['', 'Numerical caps, original comparison records, both 95% intervals/reachability and every direct operating-point contrast are retained in COMPARISON.json/CSV. No pooled significance is computed.']
    (destination/'three-experiment-comparison.md').write_text('\n'.join(lines)+'\n')
    figure(report, destination)
    files = {p.name: digest(p) for p in sorted(destination.iterdir())
        if p.is_file() and p.name not in ('PROVENANCE.json', 'VALIDATION.json')}
    (destination/'PROVENANCE.json').write_text(json.dumps(dict(source_sha256=digest(__file__),
        source_artifacts=report['source_artifacts'], compared_cohorts=2, actual_policies_per_cohort=22,
        question_overlap=0, pooled_inference=False, observations_added=False,
        visual_qa_pending=True, files=files), indent=2)+'\n')
    return report


def validate(destination, visual_qa_confirmed):
    from PIL import Image
    import xml.etree.ElementTree as ET
    destination = Path(destination)
    require(visual_qa_confirmed, 'Inspect the final comparison PNG before confirming visual QA')
    expected = collect()
    require(read(destination/'COMPARISON.json') == expected, 'Cohort comparison differs from audited endpoints')
    proof = read(destination/'PROVENANCE.json')
    require(proof['source_sha256'] == digest(__file__) and len(proof['files']) == 6
        and not proof['pooled_inference'] and not proof['observations_added'], 'Comparison provenance changed')
    for name, sha in proof['files'].items():
        require(digest(destination/name) == sha, 'A derived comparison export changed')
    with (destination/'all-cohort-comparisons.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    strings = [{k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list))
        else '' if v is None else str(v) for k, v in row.items()}
        for row in expected['comparisons']]
    require(rows == strings and len(rows) == 46, 'All 46 cohort comparisons must be retained exactly')
    with Image.open(destination/'three-experiment-replication.png') as im:
        require(im.width >= 2000 and im.height >= 1000, 'Low-resolution comparison PNG')
        im.verify()
    require((destination/'three-experiment-replication.pdf').read_bytes().startswith(b'%PDF-')
        and ET.parse(destination/'three-experiment-replication.svg').getroot().tag.endswith('svg'),
        'Invalid vector comparison companion')
    result = dict(status='passed', source_sha256=digest(__file__),
        compared_cohorts=2, comparisons_verified=46, question_overlap=0,
        frozen_models_identical=True, pooled_inference=False, observations_added=False,
        png_visual_qa_confirmed=True, files=proof['files'])
    (destination/'VALIDATION.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='artifacts/advantage-comparison-20261112')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--visual-qa-confirmed', action='store_true')
    args = parser.parse_args()
    if args.validate_only:
        result = validate(args.output, args.visual_qa_confirmed)
        print(json.dumps(dict(status=result['status'], comparisons=result['comparisons_verified'])))
    else:
        result = export(args.output)
        print(json.dumps(dict(status=result['status'], comparisons=len(result['comparisons']))))
