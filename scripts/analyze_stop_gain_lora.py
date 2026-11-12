"""Training-OOF replay of one fixed LoRA update, retaining every earlier control."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.advantage_design import PRICES
from scripts.advantage_head import budget_accuracy
from scripts.advantage_policy import plan
from scripts.audit_compare_study import digest, require
from scripts.probe_shrunk_gain import confidence, observed_point
from scripts.shrink_gain_data import historical_controls
from scripts.transition_gain_data import paired_items
from scripts.validate_nonlinear_gain import accuracy, minimum
from scripts.validate_transition_gain import value_metrics
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

ART = Path('artifacts/stop-gain-lora-20261112')
PARENT = Path('artifacts/advantage-voc-20261112/run')


def controls(new):
    earlier, hashes = historical_controls(new)
    path = Path('artifacts/shrunk-gain-development-20261112/run/REPORT.json')
    report = json.loads(path.read_text()); require(len(report['trials']) == 2, 'Fixed shrink grid changed')
    for trial in report['trials']:
        for point in trial['operating_points']:
            measured = observed_point(new, point['actions'])
            require(abs(measured['mc_accuracy']-point['mc_accuracy']) < 1e-12
                and abs(measured['mc_full_generated_tokens']-point['mc_full_generated_tokens']) < 1e-9, 'Earlier point changed')
            earlier.append(dict(name=f"shrink{trial['index']}:price{point['price']}", **measured))
    require(len(earlier) == 288, 'Do not remove earlier candidates')
    hashes[str(path)] = digest(path)
    return report['controls'][:20]+earlier, hashes


def evaluate(new, batches, values, baseline, cost):
    states = [State.from_dict(row['state']) for row in new]; points = []
    for price in PRICES:
        actions = []; resources = []
        for block in range(32):
            sl = slice(8*block, 8*block+8); evidence = batches[12*block]
            aa, predicted, _ = plan(values[sl], states[sl], cost, price,
                prefix_seconds=evidence['prefix_wall_seconds'], feature_seconds=evidence['feature_stage']['wall_seconds'])
            actions += aa; resources.append([predicted['batch_seconds'], predicted['mean_latency_seconds']])
        points.append(dict(price=price, **observed_point(new, actions), actions=actions,
            predicted_batch_wall_seconds=float(np.mean(resources, 0)[0]),
            predicted_mean_latency_seconds=float(np.mean(resources, 0)[1])))
    matched = [dict(name='NewMatchedConfidence'+str(threshold),
        **observed_point(new, confidence(states, values, threshold))) for threshold in (.7, .8, .9)]
    baseline = baseline+matched+[dict(name='NewAccuracyOnly', **observed_point(new, points[0]['actions']))]
    reference = next(row for row in baseline if row['name'] == 'Uniform_CONTINUE512')
    positive = [point for point in points if point['price'] > 0]
    advantage = 100*(accuracy(positive, reference['mc_full_generated_tokens'])-
        accuracy(baseline, reference['mc_full_generated_tokens']))
    witnesses = []
    for point in positive:
        tokens = minimum(baseline, point['mc_accuracy'])
        saving = None if tokens is None else 100*(1-point['mc_full_generated_tokens']/tokens)
        witnesses.append(dict(price=point['price'], mc_accuracy=point['mc_accuracy'],
            baseline_min_tokens=tokens, token_saving_percent=saving,
            passes_fixed_quality_5percent_gate=bool(saving is not None and saving >= 5.
                and point['mc_accuracy'] >= reference['mc_accuracy'])))
    scores = [budget_accuracy([p['mc_full_generated_tokens'] for p in positive],
        [p['mc_accuracy'] for p in positive], reference['mc_full_generated_tokens']*fraction)
        for fraction in (.6, .8, 1., 1.2)]
    return dict(operating_points=points, baseline=baseline, reference=reference,
        fixed512_token_cap_accuracy_advantage_pp=float(advantage) if np.isfinite(advantage) else None,
        gate_witnesses=witnesses, engineering_gate_passed=bool((np.isfinite(advantage) and advantage >= 2.)
            or any(w['passes_fixed_quality_5percent_gate'] for w in witnesses)),
        cap_accuracies=[float(score) if np.isfinite(score) else None for score in scores],
        training_token_frontier_score=float(np.mean([score if np.isfinite(score) else 0. for score in scores])))


def analyze(root):
    root = Path(root); require(json.loads((root/'model/TRAINING_REPORT.json').read_text())['status'] == 'complete', 'Training incomplete')
    batches = read_jsonl(PARENT/'training/resource-batches.jsonl')
    new = paired_items(json.loads((PARENT/'training/new-training-items.json').read_text()), batches)
    saved = json.loads((root/'model/OOF_PREDICTIONS.json').read_text())
    values = [saved[row['state']['problem_id']] for row in new]
    baseline, hashes = controls(new); cost = json.loads((PARENT/'model/resource-model.json').read_text())
    result = evaluate(new, batches, values, baseline, cost)
    require(len(result['baseline']) == 312, 'Full312-point development controls required')
    return dict(status='training_oof_replay_complete', **result, value_diagnostics=value_metrics(new, values),
        source_sha256=digest(__file__), input_model_sha256=digest(root/'model/OOF_PREDICTIONS.json'),
        training_report_sha256=digest(root/'model/TRAINING_REPORT.json'), earlier_report_sha256=hashes,
        cost_model_sha256=digest(PARENT/'model/resource-model.json'),
        fresh_serving_results=False, independent_test_results=False, physical_costs_newly_measured=False,
        scope='One registered LoRA configuration, nine prices. New-question OOF development replay on existing two-repeat labels, including all32 earlier CPU settings and same-head controls. Existing all-data physical calibration is not wholly nested; predicted dollars/time are not reported as realized savings. A64/B64 remain unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--root', default=str(ART/'run'))
    args = parser.parse_args(); result = analyze(args.root)
    (ART/'DEVELOPMENT_REPORT.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: result[key] for key in ('status', 'fixed512_token_cap_accuracy_advantage_pp',
        'engineering_gate_passed', 'value_diagnostics')}))
