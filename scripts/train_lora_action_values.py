"""Fixed-design LoRA action-value fitting from existing TRAINING rollouts only.

This module never allocates or restarts a cloud VM. Its GPU entry point is a
function for a separately protected study driver, not an unguarded CLI. Fitting
and resource calibration do not read independent evaluation outcomes.
"""
from __future__ import annotations
import gc
import json
from pathlib import Path
import time
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, available
from scripts.train_joint_actions_v2 import folds, positions, scores, attach_resources
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def design(package, old_training):
    package, old_training = Path(package), Path(old_training)
    manifest = json.loads((package/'manifest.json').read_text())
    require(manifest['status'] == 'complete' and manifest['purpose'] == 'joint_voc_v2_training'
            and not manifest.get('partial_source_derivative', False), 'Require the complete original training collection')
    old = json.loads(old_training.read_text())['items']
    new = json.loads((package/'new-training-items.json').read_text())
    items = old + new
    require(len(old) == 384 and len(new) == 128 and len({r['question_key'] for r in items}) == 512,
            'Changed fixed 384+128 training design')
    require(len({r['state']['problem_id'] for r in items}) == len(items), 'Ambiguous prediction identities')
    partitions = []
    for held in folds(items, len(old), list(range(16)), 4):
        fit = positions(len(old), set(range(16))-set(held))
        validation = [len(old)+8*b+i for b in sorted(held) for i in range(8)]
        require(not set(fit)&set(validation), 'A validation question enters adapter fitting')
        partitions.append({'fit': fit, 'validation': validation, 'held_blocks': held})
    require(sorted(i for f in partitions for i in f['validation']) == list(range(384, 512)),
            'Outer folds do not cover each new training question exactly once')
    return manifest, items, partitions


def accuracy_only_diagnostic(items, predicted, ids):
    """OOF MC action quality, without fitting another deployment policy."""
    selected = []; reference = []; tokens = []; ref_tokens = []; counts = {a: 0 for a in ACTION_IDS}
    for i in ids:
        item = items[i]; state = State.from_dict(item['state']); value = predicted[state.problem_id]
        eligible = [a for a in available(state) if a in item['observed']]
        # Fixed tie-break: highest predicted success, then lower generated work,
        # then the registered action order. No observed outcome breaks a tie.
        chosen = min(eligible, key=lambda a: (-value[a]['probability'], value[a]['action_tokens'], ACTION_IDS.index(a)))
        ref = REFERENCE if REFERENCE in item['observed'] else 'STOP'; counts[chosen] += 1
        selected.append(item['observed'][chosen][0]); reference.append(item['observed'][ref][0])
        tokens.append(len(state.reasoning)+1024*item['observed'][chosen][1])
        ref_tokens.append(len(state.reasoning)+1024*item['observed'][ref][1])
    return {'mc_accuracy': float(np.mean(selected)), 'reference_mc_accuracy': float(np.mean(reference)),
        'accuracy_delta_pp': float(100*np.mean(np.array(selected)-reference)), 'action_counts': counts,
        'full_token_saving_percent': float(100*(1-np.mean(tokens)/np.mean(ref_tokens))),
        'scope': 'Fixed accuracy-only action rule on held TRAINING labels; no new mixed-plan money or latency measurement.'}


def train(package, old_training, output, *, gpu_rate, deadline_epoch, epochs=4):
    # A hard bound here is additional protection; the outer driver must carry the
    # cumulative account and independently enforce provider/guest shutdown.
    require(epochs == 4 and 0 < deadline_epoch-time.time() <= 3600 and np.isfinite(gpu_rate) and gpu_rate > 0,
            'Require the fixed four-epoch design and a protected deadline within one hour')
    import torch
    from scripts.lora_value_controller import train_one, predict_items
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Require exactly one protected GPU')
    free, total = torch.cuda.mem_get_info()
    require(free >= 14*1024**3, 'Do not train alongside the live reasoning worker')
    manifest, items, partitions = design(package, old_training)
    output = Path(output); output.mkdir(parents=True, exist_ok=False); started = time.perf_counter(); predicted = {}; fold_records = []
    for number, fold in enumerate(partitions):
        net, record = train_one(items, fold['fit'], output/f'outer-{number}', epochs=4,
            seed=42+number, deadline=deadline_epoch)
        held, hidden = predict_items(net, record, items, fold['validation'])
        require(not set(record['training_questions']) & {items[i]['question_key'] for i in fold['validation']},
                'Held training questions leaked into LoRA fitting')
        require(not set(predicted)&set(held), 'Duplicated outer prediction')
        predicted.update(held)
        np.save(output/f'outer-{number}'/'held-features.npy', hidden, allow_pickle=False)
        fold_records.append({'held_blocks': fold['held_blocks'], 'held_problem_ids': list(held),
            'fit_question_count': len(fold['fit']), 'fit_controller_sha256': digest(output/f'outer-{number}'/'controller.json')})
        del net, hidden; gc.collect(); torch.cuda.empty_cache()
    ids = list(range(384, 512))
    report = {'fixed_design': {'epochs': 4, 'rank': 8, 'alpha': 16, 'adapter_lr': .0001, 'head_lr': .0005,
                              'old_fit_only': 384, 'new_training': 128, 'outer_question_block_folds': 4},
        'oof_prediction_scores': scores(items, predicted, ids),
        'accuracy_only_training_diagnostic': accuracy_only_diagnostic(items, predicted, ids),
        'outer_folds': fold_records, 'hyperparameters_selected_using_validation_or_test': False,
        'input_sha256':{str(p):digest(p) for p in (Path(old_training),Path(package)/'manifest.json',
            Path(package)/'new-training-items.json',Path(package)/'resource-batches.jsonl')},
        'independent_test_outcomes_used': False, 'acting_reasoner_modified': False,
        'resource_calibration_scope': 'Remaining-action resources use only the original training batches and four-fold OOF action values. This is calibration, not an independent measured policy result.'}
    (output/'OOF_PREDICTIONS.json').write_text(json.dumps(predicted, allow_nan=False)+'\n')
    # Freeze one final encoder fit to every training question. No observed test
    # results, OOF quality threshold or candidate search chooses its settings.
    net, record = train_one(items, list(range(512)), output/'final', epochs=4, seed=42, deadline=deadline_epoch)
    del net; gc.collect(); torch.cuda.empty_cache()
    batches = read_jsonl(Path(package)/'resource-batches.jsonl')
    attach_resources(record, batches, predicted, items, ids, gpu_rate)
    record.update(family='joint_lora_action_values', encoder={'family': 'semantic_math', 'semantic_width': 1024},
        solver_model=manifest['model'], sampling=manifest['run_config']['sampling'], training_question_count=512,
        training_questions=[r['question_key'] for r in items], requires_learned_features=True,
        resource_scope=report['resource_calibration_scope'], gain_scope='Empirical OOF residuals; no noninferiority or actual budget guarantee.',
        trainer_source_sha256=digest(__file__), training_manifest_sha256=digest(Path(package)/'manifest.json'))
    final = output/'final/controller.json'; final.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n'); final.chmod(0o444)
    report.update(wall_seconds=time.perf_counter()-started, frozen_controller_sha256=digest(final),
                  deadline_epoch=deadline_epoch, source_sha256=digest(__file__))
    (output/'TRAINING_REPORT.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return record, report
