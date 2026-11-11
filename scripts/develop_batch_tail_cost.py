"""CPU-only batch-cost development on the original128 TRAINING questions.

No confirmation outcome directory is an input. Resource folds hold out all
contexts of a question block. The upstream LoRA OOF predictions are frozen, not
refitted inside these folds, so this is not nested whole-pipeline validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.batch_tail_cost import fit, batch_arrays, reference_indices, TARGETS
from scripts.batch_tail_allocator import plan
from scripts.joint_actions_v2 import REFERENCE
from voc_controller.state import State

TRAINING = Path('artifacts/joint-voc-20261111/run/training')
OOF = Path('artifacts/lora-voc-20261111/run/model/OOF_PREDICTIONS.json')
VALUE_MODEL = Path('artifacts/lora-voc-20261111/run/model/controller.json')
CANDIDATES = tuple((family, paired) for family in ('legacy', 'tail') for paired in (False, True))


def matrix_predictions(model, batches, predictions):
    x, _ = batch_arrays(batches, predictions, model['feature_family'])
    y = np.maximum(.001, x@np.array([model['heads'][n] for n in TARGETS]).T)
    y[:, 1] = np.minimum(y[:, 1], y[:, 0])
    return y


def resource_buffer(batches, predictions, family, paired):
    """Calibrate without the outer held blocks; upstream encoder stays fixed."""
    blocks = sorted({b['block_index'] for b in batches})
    estimates = np.empty((len(batches), 2))
    for fold in range(3):
        held = set(blocks[fold::3])
        locations = [i for i, b in enumerate(batches) if b['block_index'] in held]
        inner = fit([b for b in batches if b['block_index'] not in held], predictions, family, paired)
        estimates[locations] = matrix_predictions(inner, [batches[i] for i in locations], predictions)
    _, actual = batch_arrays(batches, predictions, family); refs = reference_indices(batches)
    errors = (actual-actual[refs])-(estimates-estimates[refs])
    mask = np.arange(len(batches)) != refs
    radius = np.maximum(0., np.quantile(errors[mask], .8, axis=0, method='higher'))
    return dict(zip(('wall', 'latency'), radius.tolist()))


def develop(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    paths = [TRAINING/'resource-batches.jsonl', TRAINING/'new-training-items.json', OOF, VALUE_MODEL]
    batches = [json.loads(s) for s in paths[0].read_text().splitlines()]
    items = json.loads(paths[1].read_text()); predictions = json.loads(OOF.read_text())
    value_model = json.loads(VALUE_MODEL.read_text())
    require(len(items) == 128 and len(batches) == 608 and len(predictions) == 128,
        'Require complete original training contexts and frozen LoRA OOF predictions')
    require({s['state']['problem_id'] for s in items} == set(predictions), 'OOF/training cohort differs')
    require(all(b.get('cost_role', '').startswith('Training-only') for b in batches), 'Non-training input')
    blocks = sorted({b['block_index'] for b in batches})
    require(len(blocks) == 16, 'Changed training question blocks')
    _, actual = batch_arrays(batches, predictions, 'legacy'); refs = reference_indices(batches)
    actual_delta = actual-actual[refs]
    results = {}; models_by_fold = {}
    for family, paired in CANDIDATES:
        name = family+('_paired' if paired else '_absolute')
        estimated = np.empty_like(actual); folds = []
        for fold in range(4):
            held = set(blocks[fold::4]); fitting = [b for b in batches if b['block_index'] not in held]
            locations = [i for i, b in enumerate(batches) if b['block_index'] in held]
            model = fit(fitting, predictions, family, paired)
            model['difference_error_radius_seconds'] = resource_buffer(fitting, predictions, family, paired)
            models_by_fold[name, fold] = model
            estimated[locations] = matrix_predictions(model, [batches[i] for i in locations], predictions)
            folds.append({'held_blocks': sorted(held), 'fitting_blocks': sorted(set(blocks)-held)})
        error = estimated-actual
        delta_error = estimated-estimated[refs]-actual_delta
        # Empirical one-sided error penalties are not coverage guarantees.
        mask = np.arange(len(batches)) != refs
        radius = np.maximum(0., np.quantile(-delta_error[mask], .8, axis=0, method='higher'))
        false_savings = (estimated[:, 0]-estimated[refs, 0] < 0) & (actual_delta[:, 0] > 0)
        results[name] = {'feature_family': family, 'paired_training': paired,
            'absolute_rmse_seconds': np.sqrt((error**2).mean(0)).tolist(),
            'difference_rmse_seconds': np.sqrt((delta_error[mask]**2).mean(0)).tolist(),
            'wall_saving_sign_accuracy': float(np.mean(
                ((estimated[:, 0]-estimated[refs, 0]) < 0)[mask] == (actual_delta[:, 0] < 0)[mask])),
            'false_wall_saving_fraction_of_nonreference_contexts': float(false_savings[mask].mean()),
            'difference_error_radius_seconds': dict(zip(('wall', 'latency'), radius.tolist())),
            'folds': folds}
        (output/(name+'-resource-predictions.json')).write_text(json.dumps({
            'scope': 'Grouped resource-head development folds; upstream LoRA OOF features fixed, '
                'not nested as a complete pipeline. Resource buffers use inner training folds.',
            'estimated_seconds': estimated.tolist(), 'actual_seconds': actual.tolist(),
            'block_indices': [b['block_index'] for b in batches]}, indent=2)+'\n')
    base = np.array(results['legacy_absolute']['difference_rmse_seconds'])
    for row in results.values():
        row['selection_score'] = float(np.mean(np.array(row['difference_rmse_seconds'])/np.maximum(base, 1e-6)))
    selected = min(results, key=lambda k: (results[k]['selection_score'], k))
    winner = results[selected]
    final = fit(batches, predictions, winner['feature_family'], winner['paired_training'])
    final.update(difference_error_radius_seconds=winner['difference_error_radius_seconds'],
        input_sha256={str(p): digest(p) for p in paths},
        training_question_ids=sorted(predictions), value_model_sha256=digest(VALUE_MODEL),
        oof_prediction_sha256=digest(OOF), selected_candidate=selected,
        serving_status='unmeasured_development',
        selection_scope='Development selection on repeated training resource contexts; not fresh serving evidence.')
    (output/'resource-model.json').write_text(json.dumps(final, indent=2)+'\n')
    # Replay labels assess selected actions only. No fabricated physical resource label.
    replay = []
    for block in blocks:
        group = items[8*block:8*(block+1)]
        states = [State.from_dict(r['state']) for r in group]
        require([s.problem_id for s in states] == [q['state']['problem_id']
            for q in next(b for b in batches if b['block_index'] == block)['queries']], 'Block mismatch')
        vals = [predictions[s.problem_id] for s in states]
        evidence = next(b for b in batches if b['block_index'] == block)
        cost_model = models_by_fold[selected, block % 4]
        policies = ('current_budgeted', 'new_point_quality_floor', 'new_risk_quality_floor')
        for policy in policies:
            if policy != 'current_budgeted':
                started = time.perf_counter()
                actions, resources, meta = plan(vals, states, cost_model,
                    gpu_rate=value_model['gpu_usd_per_hour'], radii=value_model['gain_error_radius'],
                    quality_risk=.1 if policy == 'new_risk_quality_floor' else 0.,
                    prefix_seconds=evidence['prefix_wall_seconds'], feature_seconds=.5)
                cpu_seconds = time.perf_counter()-started
            else:
                # Existing allocator, supplied identical frozen OOF action values.
                from unittest.mock import patch
                from scripts.joint_budgeted_v3 import choose
                started = time.perf_counter()
                with patch('scripts.joint_budgeted_v3.predict', side_effect=vals):
                    actions, _, resources, meta = choose(value_model, states, np.zeros((8, 1024)),
                        prefix_seconds=evidence['prefix_wall_seconds'], feature_seconds=.5)
                cpu_seconds = time.perf_counter()-started
            observed = [r['observed'][a] for r, a in zip(group, actions)]
            reference = [r['observed'].get(REFERENCE, r['observed']['STOP']) for r in group]
            replay.append({'block_index': block, 'policy': policy, 'actions': actions,
                'mc_accuracy': float(np.mean([r[0] for r in observed])),
                'fixed512_mc_accuracy': float(np.mean([r[0] for r in reference])),
                'full_generated_tokens': float(np.mean([len(s.reasoning)+r[1]*1024 for s, r in zip(states, observed)])),
                'fixed512_full_generated_tokens': float(np.mean([len(s.reasoning)+r[1]*1024 for s, r in zip(states, reference)])),
                'predicted_resources_not_new_measurements': resources, 'decision': meta,
                'cpu_planning_seconds': cpu_seconds, 'new_mixed_plan_gpu_measurement': False})
    summaries = {}
    for name in policies:
        rows = [r for r in replay if r['policy'] == name]
        summaries[name] = {key: float(np.mean([r[key] for r in rows])) for key in (
            'mc_accuracy', 'fixed512_mc_accuracy', 'full_generated_tokens',
            'fixed512_full_generated_tokens', 'cpu_planning_seconds')}
        summaries[name]['fallback_blocks'] = sum(r['decision']['fallback'] for r in rows)
    report = {'status': 'complete', 'training_only': True, 'gpu_started': False,
        'training_questions': 128, 'resource_contexts': 608, 'grouped_resource_folds': 4,
        'whole_pipeline_nested_validation': False, 'upstream_features': 'Frozen LoRA OOF action predictions.',
        'source_sha256': {p: digest(p) for p in ('scripts/batch_tail_cost.py',
            'scripts/batch_tail_allocator.py', 'scripts/develop_batch_tail_cost.py')},
        'input_sha256': final['input_sha256'], 'candidates': results,
        'selected_candidate': selected, 'policy_replay_summary': summaries,
        'policy_replay': replay, 'new_physical_gpu_saving_measured': False,
        'scope': 'All resource contexts are training data. Grouped head-only folds and candidate '
            'selection are development diagnostics, not unbiased whole-pipeline confirmation. Replay '
            'uses uniform MC action labels; resources of new mixed plans are predictions only. '
            'The current-policy replay retains its published all-training resource calibration; '
            'the new-policy replay uses grouped resource heads with inner-fold resource buffers. '
            'Their comparison is diagnostic, not a matched independent experiment.'}
    (output/'DEVELOPMENT_REPORT.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', required=True)
    report = develop(parser.parse_args().output)
    print(json.dumps({'selected': report['selected_candidate'],
        'candidates': {k: {'difference_rmse_seconds': v['difference_rmse_seconds'],
            'score': v['selection_score']} for k, v in report['candidates'].items()},
        'replay': report['policy_replay_summary'], 'new_gpu_measurement': False}))
