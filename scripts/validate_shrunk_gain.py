"""Replay every nested fit, shrink parameter, decision and engineering gate."""
import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.advantage_models import fit as parent_fit, predict as parent_predict
from scripts.advantage_policy import plan
from scripts.audit_compare_study import digest, require
from scripts.shrink_gain_data import historical_controls
from scripts.shrunk_gain_control import fit, predict
from scripts.train_restart_risk import cached
from scripts.transition_gain_data import paired_items
from scripts.validate_nonlinear_gain import accuracy, minimum
from scripts.validate_transition_gain import value_metrics
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def compare_values(expected, actual):
    maximum = 0.; scalars = 0
    require(expected.keys() == actual.keys(), 'Different prediction actions')
    for action, values in expected.items():
        for key in ('probability', 'gain_over_stop', 'action_tokens', 'submitted_tokens'):
            maximum = max(maximum, abs(values[key]-actual[action][key])); scalars += 1
    return maximum, scalars


def validate():
    public = Path('artifacts/shrunk-gain-development-20261112')
    root = Path('artifacts/advantage-voc-20261112/run'); run = public/'run'
    registration = json.loads((public/'REGISTRATION.json').read_text())
    report = json.loads((run/'REPORT.json').read_text())
    require(all(digest(k) == v for k, v in registration['source_sha256'].items()), 'Registered source changed')
    require(all(digest(root/k) == v for k, v in report['fitting_input_sha256'].items()), 'Training inputs changed')
    batches = read_jsonl(root/'training/resource-batches.jsonl')
    new = paired_items(json.loads((root/'training/new-training-items.json').read_text()), batches)
    old = cached(); items = old+new
    priors = json.loads((root/'model/PRIOR_VALUES.json').read_text())
    hidden = np.r_[np.load(root/'model/old-features.npy'), np.load(root/'training/features.npy')]
    states = [State.from_dict(r['state']) for r in new]
    serving = json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text())
    cost = json.loads((root/'model/resource-model.json').read_text())
    past, hashes = historical_controls(new)
    require(report['earlier_development_report_sha256'] == hashes and len(report['controls']) == 290
            and report['controls'][-270:] == past, 'Dropped earlier controls')
    proof = json.loads((run/'nested-calibration/FOLDS.json').read_text())
    require(len(proof) == 12 and len(report['trials']) == 2, 'Wrong fixed design')
    maximum = 0.; parameter_maximum = 0.; scalars = 0; nested = {}
    for outer in range(4):
        train_blocks = [b for b in range(32) if b % 4 != outer]
        membership = {b: j % 3 for j, b in enumerate(train_blocks)}
        inner_saved = json.loads((run/f'nested-calibration/outer-{outer}/OOF_PREDICTIONS.json').read_text())
        seen = set()
        for inner in range(3):
            row = proof[3*outer+inner]
            held = [i for i in range(256) if i//8 in membership and membership[i//8] == inner]
            new_fit = [i for i in range(256) if i//8 in membership and membership[i//8] != inner]
            ids = list(range(640))+[640+i for i in new_fit]; target = [640+i for i in held]
            outer_held = [i for i in range(256) if (i//8) % 4 == outer]
            require(len(held) == 64 and len(new_fit) == 128
                    and not set(outer_held).intersection(new_fit+held), 'Outer holdout leaked')
            require(row['outer_fold'] == outer and row['inner_fold'] == inner
                    and row['new_fit_ids'] == [states[i].problem_id for i in new_fit]
                    and row['inner_held_ids'] == [states[i].problem_id for i in held]
                    and row['outer_held_ids'] == [states[i].problem_id for i in outer_held], 'Fold proof differs')
            path = run/'nested-calibration'/row['model_path']
            require(digest(path) == row['model_sha256'], 'Nested parent changed')
            model = json.loads(path.read_text())
            expected = parent_fit([items[i] for i in ids], [priors[i] for i in ids],
                                  'full_ridge1000', hidden=hidden[ids])
            require({k: v for k, v in model.items() if k != 'heads'} ==
                    {k: v for k, v in expected.items() if k != 'heads'}, 'Nested parent metadata differs')
            for action, head in model['heads'].items():
                require(head['observed_labels'] == expected['heads'][action]['observed_labels'], 'Parent target mask differs')
                difference = float(np.max(np.abs(np.asarray(head['coefficients'])-
                                                expected['heads'][action]['coefficients'])))
                parameter_maximum = max(parameter_maximum, difference)
                require(difference < 1e-12, 'Nested parent coefficients differ beyond numerical tolerance')
            values = parent_predict(model, [items[i]['state'] for i in target],
                                    [priors[i] for i in target], hidden=hidden[target])
            for i, value in zip(held, values):
                key = states[i].problem_id; delta, count = compare_values(value, inner_saved[key])
                maximum = max(maximum, delta); scalars += count; seen.add(key)
        require(seen == set(inner_saved) and len(seen) == 192, 'Incomplete inner held-out predictions')
        nested[outer] = inner_saved
    decisions = 0; passes = []
    for trial in report['trials']:
        folder = run/f"candidate-{trial['index']}"
        saved = json.loads((folder/'OOF_PREDICTIONS.json').read_text())
        folds = json.loads((folder/'FOLDS.json').read_text())
        for fold, proof_row in enumerate(folds):
            ids = [i for i in range(256) if (i//8) % 4 != fold]
            held = [i for i in range(256) if (i//8) % 4 == fold]
            model = json.loads((folder/f'fold-{fold}.json').read_text())
            expected = fit([new[i] for i in ids], [nested[fold][states[i].problem_id] for i in ids], **trial['config'])
            require(model == expected and proof_row['fitting_ids'] == model['fitting_question_ids']
                    and proof_row['held_ids'] == [states[i].problem_id for i in held], 'Outer shrink fit differs')
            values = predict(model, [serving[states[i].problem_id] for i in held])
            for i, value in zip(held, values):
                delta, count = compare_values(value, saved[states[i].problem_id])
                maximum = max(maximum, delta); scalars += count
        require(json.loads((folder/'head.json').read_text()) == fit(new,
                [serving[s.problem_id] for s in states], **trial['config']), 'Final shrink fit differs')
        values = [saved[s.problem_id] for s in states]
        for point in trial['operating_points']:
            actions = []
            for block in range(32):
                sl = slice(8*block, 8*block+8); evidence = batches[12*block]
                chosen, _, _ = plan(values[sl], states[sl], cost, point['price'],
                    prefix_seconds=evidence['prefix_wall_seconds'], feature_seconds=evidence['feature_stage']['wall_seconds'])
                actions += chosen
            require(actions == point['actions'], 'Shrink planner decisions differ'); decisions += len(actions)
            quality = np.mean([r['observed'][a][0] for r, a in zip(new, actions)])
            tokens = np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r, a in zip(new, actions)])
            require(abs(quality-point['mc_accuracy']) < 1e-12 and abs(tokens-point['mc_full_generated_tokens']) < 1e-9, 'MC score differs')
        positive = [p for p in trial['operating_points'] if p['price'] > 0]
        baseline = report['controls']+trial['matched_controls']+[trial['operating_points'][0]]
        cap = report['reference']['mc_full_generated_tokens']
        advantage = 100*(accuracy(positive, cap)-accuracy(baseline, cap))
        require(abs(advantage-trial['fixed512_token_cap_accuracy_advantage_pp']) < 1e-10, 'Same-token gate differs')
        passed = advantage >= 2.
        for point, witness in zip(positive, trial['gate_witnesses']):
            base_tokens = minimum(baseline, point['mc_accuracy'])
            saving = None if base_tokens is None else 100*(1-point['mc_full_generated_tokens']/base_tokens)
            require((saving is None) == (witness['token_saving_percent'] is None)
                    and (saving is None or abs(saving-witness['token_saving_percent']) < 1e-8), 'Same-quality gate differs')
            passed |= saving is not None and saving >= 5. and point['mc_accuracy'] >= report['reference']['mc_accuracy']
        require(passed == trial['engineering_gate_passed'], 'Engineering gate differs'); passes.append(bool(passed))
    require(maximum < 1e-9 and scalars == 30720 and decisions == 4608, 'Incomplete shrink replay')
    chosen = max(report['trials'], key=lambda r: (r['engineering_gate_passed'], r['training_token_frontier_score'], -r['index']))
    require(chosen['index'] == report['selected_index'] and chosen['engineering_gate_passed'] == report['engineering_gate_passed'], 'Selection differs')
    return dict(status='passed', source_sha256=digest(__file__),
        fit_source_commit=subprocess.check_output(['git', 'rev-parse', '90ccbc0'], text=True).strip(),
        nested_parent_models_refitted=12, shrink_models_refitted=10,
        maximum_refitted_parameter_difference=parameter_maximum,
        refitted_coefficient_absolute_tolerance=1e-12, prediction_absolute_tolerance=1e-9,
        prediction_scalars_reproduced=scalars, maximum_prediction_difference=maximum,
        decisions_reproduced=decisions, mc_points_reproduced=18, gates_passed=passes,
        baseline_operating_points_per_setting=294, outer_holdouts_excluded_from_inner_calibration=True,
        whole_pipeline_nested=False, new_gpu_started=False, new_serving_results=False, deployed=False,
        selected_value_diagnostics=value_metrics(new, [json.loads((run/f"candidate-{chosen['index']}/OOF_PREDICTIONS.json").read_text())[s.problem_id] for s in states]),
        files={p.relative_to(public).as_posix(): digest(p) for p in sorted(run.rglob('*')) if p.is_file()})


if __name__ == '__main__':
    result = validate()
    Path('artifacts/shrunk-gain-development-20261112/VALIDATION.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: result[k] for k in ('status', 'maximum_prediction_difference', 'gates_passed')}))
