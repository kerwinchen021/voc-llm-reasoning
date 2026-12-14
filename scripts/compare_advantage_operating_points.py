"""Retain every registered positive-price operating point, including losses."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.advantage_design import configurations
from scripts.analyze_advantage_tokens import FIELDS
from scripts.analyze_joint_v2 import direct_contrast, interval
from scripts.audit_compare_study import digest, require
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from voc_controller.pipeline import read_jsonl


def compare(analysis_path, root):
    data = json.loads(Path(analysis_path).read_text())
    root = Path(root)
    require(data['status'] == 'complete' and data['registered_advantage_voc']
        and data['bootstrap_draws'] == 10000, 'Require complete audited advantage analysis')
    points = data['points']
    ids = [p['configuration_id'] for p in points]
    observed = np.array([[p[k] for k in FIELDS] for p in points])
    blocks = data['questions']//8
    matrix = np.zeros((blocks, len(points), len(FIELDS)))
    for cell in configurations():
        i = ids.index(cell['configuration_id'])
        price = points[i]['gpu_usd_per_query']/points[i]['allocated_gpu_seconds_per_query']
        for batch in read_jsonl(root/'test'/cell['name']/'batches.jsonl'):
            qs = batch['queries']
            matrix[batch['block_index'], i] = [
                np.mean([q['correct'] for q in qs]),
                np.mean([q['full_generated_tokens'] for q in qs]),
                batch['wall_seconds']/8*price,
                np.mean([q['latency_seconds'] for q in qs]),
            ]
    require(np.max(abs(matrix.mean(0)-observed)) < 1e-7, 'Operating means differ from audit')
    indexes = np.random.default_rng(20261111).integers(blocks, size=(10000, blocks))
    weights = np.array([np.bincount(row, minlength=blocks)/blocks for row in indexes])
    draws = np.einsum('sb,bpm->spm', weights, matrix)
    ours = [ids.index(x) for x in data['groups']['Advantage VoC']]
    bases = [ids.index(x) for x in data['groups']['All baselines']]
    references = [data['primary_direct_contrast']['baseline'],
        'Qwen/Qwen3-0.6B::ConfidenceStop80_batch_8',
        'Qwen/Qwen3-0.6B::MatchedConfidenceStop80_batch_8']
    direct = [direct_contrast(ids, observed, draws, i, ids.index(ref))
        for i in ours for ref in references]
    matched, budgets = [], []
    for i in ours:
        for field in (1, 2, 3):
            a, b = [minimum_cost_at_quality(observed[s, field, None], observed[s, 0, None],
                observed[i, 0])[0] for s in (ours, bases)]
            aa, bb = [minimum_cost_at_quality(draws[:, s, field].T, draws[:, s, 0].T,
                draws[:, i, 0]) for s in (ours, bases)]
            with np.errstate(invalid='ignore', divide='ignore'):
                effect = 100*(1-aa/bb)
            matched.append(dict(accuracy_reference=ids[i], target_accuracy=float(observed[i, 0]),
                metric=FIELDS[field], candidate_resource=float(a) if np.isfinite(a) else None,
                baseline_resource=float(b) if np.isfinite(b) else None,
                saving_percent=float(100*(1-a/b)) if np.isfinite([a, b]).all() else None,
                saving_percent_interval=interval(effect)))
            a, b = [fixed_mixture_envelope(observed[s, field, None], observed[s, 0, None],
                np.array([observed[i, field]]))[0] for s in (ours, bases)]
            aa, bb = [fixed_mixture_envelope(draws[:, s, field].T, draws[:, s, 0].T,
                draws[:, i, field]) for s in (ours, bases)]
            budgets.append(dict(cap_reference=ids[i], metric=FIELDS[field],
                resource_cap=float(observed[i, field]),
                candidate_accuracy=float(a) if np.isfinite(a) else None,
                baseline_accuracy=float(b) if np.isfinite(b) else None,
                advantage_pp=float(100*(a-b)) if np.isfinite([a, b]).all() else None,
                advantage_pp_interval=interval(100*(aa-bb))))
    return dict(source_analysis_sha256=digest(analysis_path), source_sha256=digest(__file__),
        questions=data['questions'], candidate_count=len(ours), baseline_count=len(bases),
        direct_contrasts=direct, matched_candidate_accuracy=matched, candidate_resource_caps=budgets,
        scope='Every registered positive-price policy versus Fixed512, frozen Confidence80 and same-training MatchedConfidence80. Frontiers use all fourteen controls, with no test-based policy refit. Expected-mixture comparisons and operating-point summaries are exploratory; pointwise paired-block intervals do not establish simultaneous superiority or population equality.')


def export(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ('direct_contrasts', 'matched_candidate_accuracy', 'candidate_resource_caps'):
        rows = report[name]
        with (output/(name+'.csv')).open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows({k: json.dumps(v) if isinstance(v, dict) else v for k, v in row.items()}
                             for row in rows)
    (output/'PROVENANCE.json').write_text(json.dumps(dict(
        source_analysis_sha256=report['source_analysis_sha256'], source_sha256=digest(__file__),
        files={p.name: digest(p) for p in sorted(output.iterdir())}), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('analysis', 'root', 'output', 'tables'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    report = compare(args.analysis, args.root)
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    export(report, args.tables)
    print(json.dumps(dict(questions=report['questions'], direct_contrasts=len(report['direct_contrasts']))))
