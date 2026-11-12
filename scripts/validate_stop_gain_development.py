"""Validate development labels, decisions and mixture gates with scalar formulas."""
import json
from pathlib import Path

import numpy as np

from scripts.advantage_head import budget_accuracy
from scripts.advantage_policy import plan
from scripts.analyze_stop_gain_lora import ART, PARENT, controls
from scripts.audit_compare_study import digest, require
from scripts.joint_actions_v2 import REFERENCE, available
from scripts.transition_gain_data import paired_items
from scripts.validate_transition_gain import value_metrics
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def minimum_tokens(rows, quality):
    x = np.asarray([r['mc_full_generated_tokens'] for r in rows])
    y = np.asarray([r['mc_accuracy'] for r in rows])
    best = min(x[y >= quality-1e-12], default=np.inf)
    for i in range(len(x)):
        for j in range(i):
            if abs(y[i]-y[j]) < 1e-12: continue
            weight = (quality-y[j])/(y[i]-y[j])
            if 0 <= weight <= 1: best = min(best, x[j]+weight*(x[i]-x[j]))
    return float(best) if np.isfinite(best) else None


def validate():
    report = json.loads((ART/'DEVELOPMENT_REPORT.json').read_text())
    preflight = json.loads((ART/'ANALYSIS_PREFLIGHT.json').read_text())
    require(digest('scripts/analyze_stop_gain_lora.py') == preflight['analysis_source_sha256'] == report['source_sha256'],
        'Analysis changed after historical preflight')
    require(not report['independent_test_results'] and not report['physical_costs_newly_measured'], 'Development scope changed')
    require(json.loads((ART/'TRAINING_AUDIT.json').read_text())['status'] == 'passed', 'Neural weights/heads not audited')
    batches = read_jsonl(PARENT/'training/resource-batches.jsonl')
    new = paired_items(json.loads((PARENT/'training/new-training-items.json').read_text()), batches)
    states = [State.from_dict(r['state']) for r in new]
    saved = json.loads((ART/'run/model/OOF_PREDICTIONS.json').read_text())
    values = [saved[s.problem_id] for s in states]
    baseline, hashes = controls(new); require(report['earlier_report_sha256'] == hashes, 'Earlier controls changed')
    cost = json.loads((PARENT/'model/resource-model.json').read_text())
    require(digest(PARENT/'model/resource-model.json') == report['cost_model_sha256'], 'Physical model changed')
    decision_count = 0
    for point in report['operating_points']:
        actions = []; resources = []
        for block in range(32):
            sl = slice(8*block, 8*block+8); evidence = batches[12*block]
            chosen, resources_row, _ = plan(values[sl], states[sl], cost, point['price'],
                prefix_seconds=evidence['prefix_wall_seconds'], feature_seconds=evidence['feature_stage']['wall_seconds'])
            actions += chosen; resources.append([resources_row['batch_seconds'], resources_row['mean_latency_seconds']])
        require(actions == point['actions'], 'New LoRA decisions differ'); decision_count += len(actions)
        quality = np.mean([row['observed'][action][0] for row, action in zip(new, actions)])
        tokens = np.mean([len(row['state']['reasoning'])+1024*row['observed'][action][1] for row, action in zip(new, actions)])
        require(abs(quality-point['mc_accuracy']) < 1e-12 and abs(tokens-point['mc_full_generated_tokens']) < 1e-9,
            'Observed MC quality/tokens differ')
        require(np.max(abs(np.mean(resources, 0)-[point['predicted_batch_wall_seconds'],
            point['predicted_mean_latency_seconds']])) < 1e-10, 'Predicted resource summaries differ')
    require(len(report['baseline']) == 312 and report['baseline'][:308] == baseline, 'Incomplete control pool')
    for threshold, point in zip((.7, .8, .9), report['baseline'][308:311]):
        actions = ['STOP' if row['STOP']['probability'] >= threshold or REFERENCE not in available(state)
                   else REFERENCE for row, state in zip(values, states)]
        quality = np.mean([r['observed'][a][0] for r, a in zip(new, actions)])
        tokens = np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r, a in zip(new, actions)])
        require(abs(quality-point['mc_accuracy']) < 1e-12 and abs(tokens-point['mc_full_generated_tokens']) < 1e-9,
            'Same-head confidence control differs')
    zero = report['operating_points'][0]
    require(report['baseline'][-1]['mc_accuracy'] == zero['mc_accuracy']
        and report['baseline'][-1]['mc_full_generated_tokens'] == zero['mc_full_generated_tokens'], 'Zero-price control omitted')
    positive = [r for r in report['operating_points'] if r['price'] > 0]
    cap = report['reference']['mc_full_generated_tokens']; baseline = report['baseline']
    x = [r['mc_full_generated_tokens'] for r in positive]; y = [r['mc_accuracy'] for r in positive]
    bx = [r['mc_full_generated_tokens'] for r in baseline]; by = [r['mc_accuracy'] for r in baseline]
    advantage = 100*(budget_accuracy(x, y, cap)-budget_accuracy(bx, by, cap))
    require((not np.isfinite(advantage) and report['fixed512_token_cap_accuracy_advantage_pp'] is None)
        or abs(advantage-report['fixed512_token_cap_accuracy_advantage_pp']) < 1e-9, 'Same-token contrast differs')
    passed = bool(np.isfinite(advantage) and advantage >= 2.)
    for point, witness in zip(positive, report['gate_witnesses']):
        minimum = minimum_tokens(baseline, point['mc_accuracy'])
        saving = None if minimum is None else 100*(1-point['mc_full_generated_tokens']/minimum)
        require((saving is None) == (witness['token_saving_percent'] is None)
            and (saving is None or abs(saving-witness['token_saving_percent']) < 1e-8), 'Pairwise equal-quality optimum differs')
        gate = bool(saving is not None and saving >= 5. and point['mc_accuracy'] >= report['reference']['mc_accuracy'])
        require(gate == witness['passes_fixed_quality_5percent_gate'], 'Quality gate differs'); passed |= gate
    require(passed == report['engineering_gate_passed'] and decision_count == 2304
        and report['value_diagnostics'] == value_metrics(new, values), 'Development gate/diagnostic differs')
    return dict(status='passed', source_sha256=digest(__file__), report_sha256=digest(ART/'DEVELOPMENT_REPORT.json'),
        training_audit_sha256=digest(ART/'TRAINING_AUDIT.json'), decisions_reproduced=decision_count,
        mc_operating_points=9, complete_control_points=312, equal_quality_scalar_pair_checks=8,
        engineering_gate_passed=passed, new_independent_serving_results=False, deployed=False)


if __name__ == '__main__':
    result = validate(); (ART/'DEVELOPMENT_VALIDATION.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: result[key] for key in ('status', 'decisions_reproduced', 'engineering_gate_passed')}))
