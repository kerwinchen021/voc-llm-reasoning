"""Prospective correction/harm development after the separate A64/B64 studies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from scripts.advantage_design import PRICES, TRAIN_ACTIONS
from scripts.advantage_head import budget_accuracy
from scripts.advantage_policy import plan
from scripts.audit_compare_study import digest, require
from scripts.joint_actions_v2 import REFERENCE, available
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.transition_gain_head import fit, predict
from scripts.transition_gain_data import paired_items, historical_controls
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


GRID = tuple(dict(alpha=alpha, feature_mode=mode)
    for mode in ('causal', 'semantic_full') for alpha in (10., 100., 1000., 10000.))


def observed_point(new, actions):
    require(len(actions) == len(new), 'Incomplete training action sequence')
    require(all(a in r['observed'] for r, a in zip(new, actions)), 'Never impute an unobserved action')
    return dict(mc_accuracy=float(np.mean([r['observed'][a][0] for r, a in zip(new, actions)])),
        mc_full_generated_tokens=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1]
            for r, a in zip(new, actions)])))


def confidence(states, values, threshold):
    return ['STOP' if v['STOP']['probability'] >= threshold or REFERENCE not in available(s)
        else REFERENCE for s, v in zip(states, values)]


def probe(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    primary = json.loads((root/'model/PRIMARY_LOCK.json').read_text())
    require(primary['primary_kind'] == 'full_ridge1000' and not primary['fresh_outcomes_used'],
            'Transition development preserves historical serving models')
    new = json.loads((root/'training/new-training-items.json').read_text())
    n = len(new); require(n == 256, 'Use the fixed new-question paired bank')
    batches = read_jsonl(root/'training/resource-batches.jsonl')
    new = paired_items(new, batches); items = new
    priors = json.loads((root/'model/PRIOR_VALUES.json').read_text())[640:]
    h = np.load(root/'training/features.npy', allow_pickle=False)
    served = json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text())
    serving = [served[r['state']['problem_id']] for r in new]
    require(len(priors) == len(h) == len(serving) == n, 'Incomplete new-only prior/features')
    cost = json.loads((root/'model/resource-model.json').read_text())
    states = [State.from_dict(r['state']) for r in new]
    earlier_controls, earlier_hashes = historical_controls(new)
    controls = []
    for action in TRAIN_ACTIONS:
        aa = [action if action in available(s) else 'STOP' for s in states]
        controls.append(dict(name='Uniform_'+action, **observed_point(new, aa)))
    for source, values in (('FrozenConfidence', priors), ('CurrentMatchedConfidence', serving)):
        for threshold in (.7, .8, .9):
            aa = confidence(states, values, threshold)
            controls.append(dict(name=source+str(threshold), **observed_point(new, aa)))
    selected = next(x for x in primary['all_models'] if x['kind'] == 'full_ridge1000')
    controls += [dict(name='CurrentVoC_'+str(row['price']), **observed_point(new, row['actions']))
                 for row in selected['operating_points']]
    controls += earlier_controls
    reference = next(x for x in controls if x['name'] == 'Uniform_CONTINUE512')
    summaries = []
    for index, config in enumerate(GRID):
        folder = output/('candidate-'+str(index)); folder.mkdir()
        predictions = {}; membership = []
        for fold in range(4):
            held = [i for i in range(n) if (i//8)%4 == fold]
            ids = [i for i in range(n) if (i//8)%4 != fold]
            model = fit([items[i] for i in ids], [priors[i] for i in ids], h[ids], **config)
            values = predict(model, [items[i]['state'] for i in held], [priors[i] for i in held],
                [serving[i] for i in held], h[held])
            predictions.update({items[i]['state']['problem_id']: v for i, v in zip(held, values)})
            (folder/f'fold-{fold}.json').write_text(json.dumps(model)+'\n')
            membership.append(dict(fitting_ids=[items[i]['state']['problem_id'] for i in ids],
                held_ids=[items[i]['state']['problem_id'] for i in held]))
        values = [predictions[s.problem_id] for s in states]
        rows = []
        for price in PRICES:
            actions = []; resources = []
            for block in range(n//8):
                sl = slice(8*block, 8*(block+1)); evidence = batches[12*block]
                aa, rr, _ = plan(values[sl], states[sl], cost, price,
                    prefix_seconds=evidence['prefix_wall_seconds'],
                    feature_seconds=evidence['feature_stage']['wall_seconds'])
                actions += aa; resources.append([rr['batch_seconds'], rr['mean_latency_seconds']])
            rows.append(dict(price=price, **observed_point(new, actions),
                predicted_batch_wall_seconds=float(np.mean(resources, 0)[0]),
                predicted_mean_latency_seconds=float(np.mean(resources, 0)[1]), actions=actions))
        matched = [dict(name='NewMatchedConfidence'+str(t),
            **observed_point(new, confidence(states, values, t))) for t in (.7, .8, .9)]
        positive = [r for r in rows if r['price'] > 0]
        baseline = controls+matched+[dict(name='NewAccuracyOnly', **{k: rows[0][k]
            for k in ('mc_accuracy', 'mc_full_generated_tokens')})]
        x = [r['mc_full_generated_tokens'] for r in positive]
        y = [r['mc_accuracy'] for r in positive]
        bx = np.array([r['mc_full_generated_tokens'] for r in baseline])
        by = np.array([r['mc_accuracy'] for r in baseline])
        scores = [budget_accuracy(x, y, reference['mc_full_generated_tokens']*q) for q in (.6, .8, 1., 1.2)]
        witness = []
        for row in positive:
            minimum = minimum_cost_at_quality(bx[:, None], by[:, None], row['mc_accuracy'])[0]
            saving = float(100*(1-row['mc_full_generated_tokens']/minimum)) if np.isfinite(minimum) else None
            witness.append(dict(price=row['price'], mc_accuracy=row['mc_accuracy'],
                baseline_min_tokens=float(minimum) if np.isfinite(minimum) else None,
                token_saving_percent=saving,
                passes_fixed_quality_5percent_gate=bool(saving is not None and saving >= 5.
                    and row['mc_accuracy'] >= reference['mc_accuracy'])))
        a = budget_accuracy(x, y, reference['mc_full_generated_tokens'])
        b = budget_accuracy(bx, by, reference['mc_full_generated_tokens'])
        advantage = float(100*(a-b)) if np.isfinite([a, b]).all() else None
        area = float(np.mean([s if np.isfinite(s) else 0. for s in scores]))
        summaries.append(dict(index=index, config=config, training_token_frontier_score=area,
            cap_accuracies=[float(v) if np.isfinite(v) else None for v in scores],
            operating_points=rows, matched_controls=matched, gate_witnesses=witness,
            fixed512_token_cap_accuracy_advantage_pp=advantage,
            engineering_gate_passed=any(r['passes_fixed_quality_5percent_gate'] for r in witness)
                or (advantage is not None and advantage >= 2.)))
        final = fit(items, priors, h, **config)
        for name, value in [('head.json', final), ('FOLDS.json', membership), ('OOF_PREDICTIONS.json', predictions)]:
            (folder/name).write_text(json.dumps(value, allow_nan=False)+'\n')
        print(json.dumps(dict(candidate=index, config=config, oof_score=area,
            fixed512_token_cap_accuracy_advantage_pp=advantage,
            gate=summaries[-1]['engineering_gate_passed'])), flush=True)
    chosen = max(summaries, key=lambda r: (r['engineering_gate_passed'], r['training_token_frontier_score'], -r['index']))
    return dict(status='training_diagnostic_complete', source_sha256=digest(__file__),
        model_source_sha256=digest('scripts/transition_gain_head.py'),
        source_primary_lock_sha256=digest(root/'model/PRIMARY_LOCK.json'),
        fitting_input_sha256={p.relative_to(root).as_posix(): digest(p) for p in (
            root/'training/new-training-items.json', root/'training/features.npy',
            root/'training/resource-batches.jsonl',
            root/'model/PRIOR_VALUES.json', root/'model/full_ridge1000/OOF_PREDICTIONS.json',
            root/'model/resource-model.json')},
        old_questions_used_as_joint_labels=0, frozen_encoder_old_questions=640, new_questions=n, trials=summaries, controls=controls,
        earlier_development_report_sha256=earlier_hashes, historical_test_outcomes_precede_registration=True,
        reference=reference, selected_index=chosen['index'],
        engineering_gate_passed=chosen['engineering_gate_passed'],
        wall_seconds=time.perf_counter()-start, gpu_compute_started=False,
        test_outcomes_read_by_probe=False, physical_serving_costs_measured=False,
        scope='Training-only four-fold paired transition development, registered after A64/B64 were known. Joint correction/harm labels use only new256 fitting questions and actual two-seed outcomes; old640 supply only a frozen encoder/prior. Includes all189 replayed operating points of21 earlier CPU candidates, current VoC, uniform, confidence and same-head/zero-price controls. Parent head selection and resource calibration are not wholly nested. No test outcomes are read by this program. Any positive development gate requires a new unused-question serving confirmation; it cannot change A64/B64 results.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = probe(args.root, args.output)
    (Path(args.output)/'REPORT.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(selected=report['selected_index'], gate=report['engineering_gate_passed'])))
