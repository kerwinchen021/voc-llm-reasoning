"""Explain actual batch8 cost/latency and fallback from the audited full pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.tail_stage_design import configurations
from voc_controller.pipeline import read_jsonl

COMPONENTS = ('checkpoint', 'encoder', 'controller', 'action_and_bookkeeping')


def components(batches, gpu_rate):
    """Amortize allocated GPU time; preserve each request's shared latency."""
    n = sum(len(b['queries']) for b in batches)
    wall_parts = np.zeros(4); latency_parts = np.zeros(4)
    for b in batches:
        k = len(b['queries'])
        shared = np.array([b['prefix_stage_wall_seconds'], b['feature_stage']['wall_seconds'],
            b['controller_stage_wall_seconds']])
        residual = b['wall_seconds']-shared.sum()
        per_request_residual = sum(q['latency_seconds']-shared.sum() for q in b['queries'])
        require(k > 0 and np.isfinite(shared).all() and (shared >= 0).all()
            and residual >= -1e-6 and per_request_residual >= -1e-6,
            'Stage boundaries exceed the observed paid wall/latency')
        wall_parts += np.r_[shared, residual]
        latency_parts += np.r_[k*shared, per_request_residual]
    require(n > 0 and np.isfinite(gpu_rate) and gpu_rate > 0, 'Invalid physical cost input')
    return dict(zip(COMPONENTS, wall_parts/n*gpu_rate/3600*1000)), dict(zip(COMPONENTS, latency_parts/n))


def diagnose(root, audit_path):
    root = Path(root); audit = json.loads(Path(audit_path).read_text())
    require(audit['status'] == 'passed' and audit['test']['questions'] == 32
        and audit['test']['role'] == 'fresh_small_pilot' and not audit['fixture_only'], 'Require the full audited real pilot')
    proof = json.loads((root.parent/'IMPORT_FULL.json').read_text())
    rows = []; inputs = {}
    expected = {p['configuration_id']: p for p in audit['summary']['configurations']}
    for cell in configurations():
        path = root/'smoke32'/cell['name']/'batches.jsonl'
        sha = digest(path); name = path.relative_to(root).as_posix()
        require(proof['imported_raw_sha256'][name] == sha, 'Raw measurement changed since the immutable import')
        inputs[name] = sha; batches = read_jsonl(path)
        cost, latency = components(batches, audit['price']['gpu_usd_per_hour'])
        point = expected[cell['configuration_id']]
        require(abs(sum(cost.values())-1000*point['gpu_usd_per_query']) < 1e-12
            and abs(sum(latency.values())-point['request_latency_mean_seconds']) < 1e-8,
            'Decomposition does not conserve audited physical cost and latency')
        counts = {}; predictions = []
        for b in batches:
            for q in b['queries']:
                a = q['decision']['action_id']; counts[a] = counts.get(a, 0)+1
            d = b['queries'][0]['decision']; meta = d['joint_metadata']; pred = d['predicted_resources']
            if pred is not None:
                predictions.append({'batch_id': b['batch_id'], 'predicted_wall_seconds': pred['batch_seconds'],
                    'actual_wall_seconds': b['wall_seconds'],
                    'predicted_mean_latency_seconds': pred['mean_latency_seconds'],
                    'actual_mean_latency_seconds': float(np.mean([q['latency_seconds'] for q in b['queries']])),
                    'fallback': bool(meta['fallback'])})
        rows.append({'configuration_id': cell['configuration_id'], 'name': cell['name'], 'family': cell['family'],
            'accuracy': point['accuracy'], 'query_count': point['query_count'],
            'gpu_usd_per_1000_components': cost, 'mean_latency_seconds_components': latency,
            'action_counts': counts, 'fallback_batches': sum(p['fallback'] for p in predictions) if predictions else None,
            'batch_resource_predictions': predictions,
            'mean_encoder_seconds_per_batch': float(np.mean([b['feature_stage']['wall_seconds'] for b in batches])),
            'mean_controller_seconds_per_batch': float(np.mean([b['controller_stage_wall_seconds'] for b in batches]))})
    return {'scope': 'Descriptive breakdown of the same32-question, four-block exploratory pilot; '
        'not an additional experiment, scheduler comparison or significance test.',
        'cost_scope': 'GPU-only allocated deployment cost, not full VM or the complete training session.',
        'residual_scope': 'Action generation/tool work plus measured persistence/bookkeeping between stage boundaries. '
            'The stored ledger cannot further separate those components.',
        'latency_scope': 'Each request retains the full shared checkpoint, encoder and controller time; never divided by eight.',
        'audit_sha256': digest(audit_path), 'input_sha256': inputs, 'source_sha256': digest(__file__), 'configurations': rows}


def label(row):
    name = row['name'].removesuffix('_batch_8')
    if name.startswith('Fixed_'): return 'Fixed '+name.split('_')[1]
    if name == 'FixedVerify512': return 'Fixed Verify512'
    if name.startswith('PublishedLoRA'): return 'Prior LoRA / shared encoder'
    if name.startswith('TailVoC_point'): return 'TailVoC / cost cap '+name.rsplit('_', 1)[1]+'x'
    return 'TailVoC / risk floor'


def plot(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.plot_budget_trial import configure, save, INK, MUTED, BLUE
    configure(); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = report['configurations']; y = np.arange(len(rows)); colors = ('#c9d6e8', '#e6b56a', '#b681ae', '#477bbb')
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 8.5))
    fig.subplots_adjust(left=.24, right=.965, top=.75, bottom=.24, wspace=.30)
    fig.text(.065, .96, 'VALUE OF COMPUTATION / BATCH8 COST DIAGNOSTICS', color=BLUE, fontsize=8, weight='bold')
    fig.text(.065, .90, 'Where the measured resources go', color=INK, fontsize=22, weight='bold')
    fig.text(.065, .835, '32 fresh pilot questions / 4 common blocks / all 10 configurations / exploratory', fontsize=10, color=MUTED)
    for ax, key, title, xlabel in zip(axes, ('gpu_usd_per_1000_components', 'mean_latency_seconds_components'),
            ('A   GPU allocation is amortized across the batch', 'B   Shared work remains in each response'),
            ('GPU cost (USD / 1,000 questions)', 'Mean response time (seconds)')):
        left = np.zeros(len(rows))
        for field, color in zip(COMPONENTS, colors):
            values = np.array([r[key][field] for r in rows])
            ax.barh(y, values, left=left, color=color, height=.66, edgecolor='white', linewidth=.4,
                label={'checkpoint': 'Checkpoint', 'encoder': 'Feature encoder', 'controller': 'CPU controller',
                    'action_and_bookkeeping': 'Action + bookkeeping'}[field])
            left += values
        ax.set_title(title, fontsize=10, loc='left', pad=18)
        ax.set_xlabel(xlabel); ax.set_yticks(y, [label(r) for r in rows] if ax is axes[0] else [])
        ax.invert_yaxis(); ax.set_xlim(0, max(left)*1.20); ax.grid(axis='x', color='#e9edf3', linewidth=.7)
        ax.set_axisbelow(True); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
        for j, (total, r) in enumerate(zip(left, rows)):
            ax.text(total+max(left)*.015, j, f'{100*r["accuracy"]:.1f}%', va='center', fontsize=8, color=MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.58, .145), ncol=4, frameon=False, fontsize=9)
    fig.text(.065, .10, 'Labels at bar ends show observed answer accuracy. Components sum exactly to the audited deployment totals.', color=MUTED, fontsize=8.5)
    fig.text(.065, .065, 'Action + bookkeeping is a measured residual, not a finer GPU-kernel attribution. Model loading and session idle time are separate.', color=MUTED, fontsize=8.5)
    fig.text(.065, .03, 'Both learned controllers use the same batched feature implementation; this figure cannot estimate the unmeasured old serial backend.', color=MUTED, fontsize=8.5)
    save(fig, output/'batch8-resource-breakdown')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('root', 'audit', 'output', 'figures'): p.add_argument('--'+name, required=True)
    a = p.parse_args(); result = diagnose(a.root, a.audit)
    Path(a.output).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    csv_path = Path(a.output).with_suffix('.csv')
    with csv_path.open('w') as f:
        writer = csv.writer(f); writer.writerow(['configuration', 'accuracy', 'fallback_batches',
            *('gpu_usd_per_1000_'+k for k in COMPONENTS), *('mean_latency_seconds_'+k for k in COMPONENTS)])
        for r in result['configurations']:
            writer.writerow([r['configuration_id'], r['accuracy'], r['fallback_batches'],
                *r['gpu_usd_per_1000_components'].values(), *r['mean_latency_seconds_components'].values()])
    plot(result, a.figures)
    print(json.dumps({'configurations': len(result['configurations']), 'diagnostics': a.output, 'csv': str(csv_path)}))
