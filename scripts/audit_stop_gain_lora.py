"""Independently reproduce saved neural heads from serialized tensors and features."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.audit_lora_study import tensors
from scripts.lora_value_math import numeric, predict as head_predict
from scripts.stop_gain_lora import ART, INPUT, folds, utility_loss
from scripts.train_restart_risk import cached
from voc_controller.state import State


def audit(root):
    root = Path(root); model_root = root/'model'
    require((root/'exit_code.txt').read_text().strip() == '0', 'GPU training exited unsuccessfully')
    registration = json.loads((ART/'REGISTRATION.json').read_text())
    source = json.loads((ART/'SOURCE_BUNDLE.json').read_text())
    report = json.loads((model_root/'TRAINING_REPORT.json').read_text())
    require(report['status'] == 'complete' and report['source_commit'] == source['source_commit']
        and report['registration_sha256'] == digest(ART/'REGISTRATION.json')
        and report['oof_question_count'] == 256 and not report['test_outcomes_read']
        and report['fresh_labels_collected'] == 0, 'Training source/scope differs')
    require(all(digest(k) == checksum for k, checksum in
        {**registration['source_sha256'], **registration['training_input_sha256']}.items()), 'Registered source/input changed')
    old = cached(); new = json.loads(INPUT.read_text()); items = old+new
    require(len(items) == 896 and len({row['state']['problem_id'] for row in items}) == 896, 'Training bank changed')
    saved = json.loads((model_root/'OOF_PREDICTIONS.json').read_text())
    final = json.loads((model_root/'FINAL_FITTING_PREDICTIONS.json').read_text())
    proof = json.loads((model_root/'FOLDS.json').read_text())
    require(len(proof) == 4 and set(saved) == {r['state']['problem_id'] for r in new}
        and set(final) == {r['state']['problem_id'] for r in items}, 'OOF/final question coverage differs')
    jobs = [(f'outer-{i}', fold['fit'], fold['held'], saved) for i, fold in enumerate(folds())]
    jobs.append(('final', list(range(896)), list(range(896)), final))
    maximum = dict(probability=0., gain_over_stop=0., action_tokens=0., submitted_tokens=0.)
    scalar_count = 0; tensor_parameters = 0; model_records = []
    for number, (name, fitting, held, predictions) in enumerate(jobs):
        folder = model_root/name; record = json.loads((folder/'controller.json').read_text())
        require(record['model_id'] == registration['model'] and record['revision'] == registration['revision']
            and record['epochs'] == 4 and record['seed'] == (342+number if number < 4 else 342)
            and record['trainable_parameters'] == 1216850 and record['frozen_base_gradients_absent']
            and not record['acting_reasoner_modified'] and len(record['adapter_modules']) == 56
            and record['training_loss'] == utility_loss.__doc__.strip(), 'Model configuration/freeze evidence differs')
        require(record['source_sha256'] == source['file_sha256']['scripts/lora_value_controller.py']
            and record['math_source_sha256'] == source['file_sha256']['scripts/lora_value_math.py'], 'Helper source differs')
        require(record['training_questions'] == [items[i]['question_key'] for i in fitting], 'Fit questions differ')
        require(len(record['history']) == 4 and [h['epoch'] for h in record['history']] == [1, 2, 3, 4]
            and all(h['minibatch_steps'] == len(fitting)//8 and np.isfinite(h['loss']) for h in record['history']), 'Missing/nonfinite optimizer epoch')
        if number < 4:
            require(not set(fitting).intersection(held)
                and proof[number]['fit_ids'] == [items[i]['state']['problem_id'] for i in fitting]
                and proof[number]['held_ids'] == [items[i]['state']['problem_id'] for i in held], 'Held-out question leaked')
        weight_file = folder/'adapter_and_head.safetensors'
        require(digest(weight_file) == record['adapter_and_head_sha256'], 'Adapter bytes changed')
        weights = tensors(weight_file)
        require(set(weights) == set(record['optimizer_parameter_names']) and len(weights) == 118
            and all('.lora_' in key or key.startswith('head.') for key in weights)
            and all(np.isfinite(value).all() and value.dtype == np.float32 for value in weights.values()), 'Invalid/frozen serialized parameter')
        count = sum(value.size for value in weights.values()); tensor_parameters += count
        require(count == record['trainable_parameters'], 'Parameter count differs')
        for exported, tensor_name in (('norm_weight', 'norm.weight'), ('norm_bias', 'norm.bias'),
                ('linear1_weight', 'linear1.weight'), ('linear1_bias', 'linear1.bias'),
                ('linear2_weight', 'linear2.weight'), ('linear2_bias', 'linear2.bias')):
            require(np.array_equal(np.asarray(record['value_head'][exported]), weights['head.'+tensor_name]), 'Head JSON differs from tensor bytes')
        raw_numeric = np.asarray([numeric(State.from_dict(items[i]['state'])) for i in fitting])
        scale = raw_numeric.std(0); scale[scale < 1e-6] = 1.
        require(np.max(abs(raw_numeric.mean(0)-record['numeric_mean'])) < 1e-10
            and np.max(abs(scale-record['numeric_scale'])) < 1e-10, 'Numeric standardizer used held-out questions')
        features = np.load(folder/'held-features.npy' if number < 4 else model_root/'FINAL_FITTING_FEATURES.npy', allow_pickle=False)
        require(features.shape == (len(held), 1024) and features.dtype == np.float32 and np.isfinite(features).all(), 'Invalid saved causal feature bank')
        for i, embedding in zip(held, features):
            expected = head_predict(record, State.from_dict(items[i]['state']), embedding)
            stop = expected['STOP']['probability']; actual = predictions[items[i]['state']['problem_id']]
            for action, values in expected.items():
                values['gain_over_stop'] = 0. if action == 'STOP' else values['probability']-stop
                for key in maximum:
                    maximum[key] = max(maximum[key], abs(values[key]-actual[action][key])); scalar_count += 1
        model_records.append(dict(name=name, fitting_questions=len(fitting), held_or_fitting_predictions=len(held),
            epochs=4, wall_seconds=record['wall_seconds'], final_epoch_loss=record['history'][-1]['loss'],
            adapter_sha256=digest(weight_file), controller_sha256=digest(folder/'controller.json')))
    require(scalar_count == 27648 and maximum['probability'] < 2e-6 and maximum['gain_over_stop'] < 2e-6
        and maximum['action_tokens'] < .03 and maximum['submitted_tokens'] < .03, 'Independent NumPy head reproduction failed')
    return dict(status='passed', source_sha256=digest(__file__), source_commit=source['source_commit'],
        models=model_records, tensor_parameters_checked=tensor_parameters, prediction_scalars_reproduced=scalar_count,
        maximum_prediction_difference=maximum, train_questions=896, new_oof_questions=256,
        solver_frozen=True, optimizer_excludes_base=True, recorded_base_gradients_absent=True,
        head_reproduced_from_serialized_weights_and_features=True,
        full_pretrained_encoder_forward_recomputed_locally=False, new_gpu_started_by_audit=False,
        independent_test_accuracy_result=False, physical_serving_efficiency_result=False,
        files={path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob('*')) if path.is_file()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--root', default=str(ART/'run')); args = parser.parse_args()
    result = audit(args.root); (ART/'TRAINING_AUDIT.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: result[k] for k in ('status', 'prediction_scalars_reproduced', 'maximum_prediction_difference')}))
