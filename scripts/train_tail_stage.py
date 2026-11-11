"""Train direct paired gains on new training labels; never read smoke outcomes."""
from __future__ import annotations
import gc
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.batch_tail_cost import fit
from scripts.develop_batch_tail_cost import resource_buffer
from scripts.tail_stage_design import ART
from scripts.train_joint_actions_v2 import gain_radii
from voc_controller.pipeline import read_jsonl


def paired_loss(raw, target, mask, price=0.):
    """Masked BCE +0.1 cost Huber +0.5 paired reference gain MSE +0.1 gain-sign ranking."""
    import torch
    from torch.nn import functional as F
    from scripts.lora_value_controller import combine
    from scripts.lora_value_math import REF
    logits, cost = combine(raw); weights = mask.float(); denominator = weights.sum().clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logits, target[:, :, 0], reduction='none')*weights).sum()/denominator
    regression = (F.smooth_l1_loss(cost, target[:, :, 1:], reduction='none').mean(-1)*weights).sum()/denominator
    predicted_gain = logits.sigmoid()-logits[:, REF:REF+1].sigmoid()
    actual_gain = target[:, :, 0]-target[:, REF:REF+1, 0]
    paired = mask & mask[:, REF:REF+1]; paired = paired.clone(); paired[:, REF] = False
    gain = ((predicted_gain-actual_gain).square()*paired).sum()/paired.sum().clamp_min(1)
    rank_weight = actual_gain.abs()*paired
    ranking = (F.softplus(-actual_gain.sign()*predicted_gain/.1)*rank_weight).sum()/rank_weight.sum().clamp_min(1)
    loss = bce+.1*regression+.5*gain+.1*ranking
    return loss, {'probability_loss': float(bce.detach()), 'cost_loss': float(regression.detach()),
        'paired_gain_loss': float(gain.detach()), 'gain_sign_ranking': float(ranking.detach())}


def partitions(old_count, new_count):
    require(old_count == 512 and new_count in (64, 96, 128), 'Changed pilot training size')
    blocks = list(range(new_count//8)); result = []
    for fold in range(4):
        held = set(blocks[fold::4]); validation = [old_count+8*b+j for b in sorted(held) for j in range(8)]
        fitting = list(range(old_count))+[old_count+8*b+j for b in blocks if b not in held for j in range(8)]
        result.append({'fit': fitting, 'validation': validation, 'held_blocks': sorted(held)})
    return result


def train(package, output, gpu_rate, deadline):
    import torch
    from scripts.lora_value_controller import train_one, predict_items
    require(torch.cuda.is_available() and 0 < deadline-time.time() <= 1800, 'Require protected single GPU training')
    package, output = Path(package), Path(output); output.mkdir(parents=True, exist_ok=False)
    m = json.loads((package/'manifest.json').read_text()); require(m['status'] == 'complete', 'Require complete training collection')
    old = json.loads((ART/'old512-training-items.json').read_text())['items']
    new = json.loads((package/'new-training-items.json').read_text()); items = old+new
    require(len({r['question_key'] for r in items}) == len(items), 'Training question overlap')
    predicted = {}; records = []; started = time.perf_counter()
    for number, fold in enumerate(partitions(len(old), len(new))):
        net, record = train_one(items, fold['fit'], output/f'outer-{number}', epochs=4,
            seed=142+number, deadline=deadline, loss_fn=paired_loss)
        values, hidden = predict_items(net, record, items, fold['validation']); predicted.update(values)
        np.save(output/f'outer-{number}'/'held-features.npy', hidden, allow_pickle=False)
        records.append({**fold, 'model_sha256': digest(output/f'outer-{number}'/'controller.json')})
        del net, hidden; gc.collect(); torch.cuda.empty_cache()
    net, record = train_one(items, list(range(len(items))), output/'final', epochs=4,
        seed=142, deadline=deadline, loss_fn=paired_loss)
    del net; gc.collect(); torch.cuda.empty_cache()
    batches = read_jsonl(package/'resource-batches.jsonl')
    physical = fit(batches, predicted, 'tail', paired=True)
    physical['difference_error_radius_seconds'] = resource_buffer(batches, predicted, 'tail', True)
    ids = list(range(512, len(items))); radii = gain_radii(items, predicted, ids)
    record.update(family='joint_lora_action_values', encoder={'family': 'semantic_math', 'semantic_width': 1024},
        solver_model=m['model'], sampling=m['run_config']['sampling'], gpu_usd_per_hour=gpu_rate,
        training_question_count=len(items), gain_error_radius=radii, requires_learned_features=True,
        tail_trainer_source_sha256=digest(__file__), training_manifest_sha256=digest(package/'manifest.json'))
    (output/'final/controller.json').write_text(json.dumps(record, indent=2)+'\n')
    shutil.copyfile(output/'final/controller.json', output/'controller.json')
    shutil.copyfile(output/'final/adapter_and_head.safetensors', output/'adapter_and_head.safetensors')
    physical.update(value_model_sha256=digest(output/'controller.json'), training_question_ids=sorted(predicted),
        source_sha256=digest('scripts/batch_tail_cost.py'), scope='Training-only OOF resource calibration; no guaranteed coverage.')
    (output/'resource-model.json').write_text(json.dumps(physical, indent=2)+'\n')
    (output/'OOF_PREDICTIONS.json').write_text(json.dumps(predicted)+'\n')
    report = {'status': 'complete', 'old_fit_only_questions': 512, 'new_training_questions': len(new),
        'total_training_questions': len(items), 'outer_folds': records, 'epochs': 4, 'loss': paired_loss.__doc__,
        'acting_reasoner_modified': False, 'smoke_outcomes_used': False, 'hyperparameters_selected_using_smoke': False,
        'controller_sha256': digest(output/'controller.json'), 'resource_sha256': digest(output/'resource-model.json'),
        'tensor_sha256': digest(output/'adapter_and_head.safetensors'), 'wall_seconds': time.perf_counter()-started,
        'source_sha256': digest(__file__), 'input_sha256': {str(p): digest(p) for p in
            (ART/'old512-training-items.json', package/'manifest.json', package/'resource-batches.jsonl', package/'new-training-items.json')},
        'scope': 'Four-fold new-question OOF values and empirical resource buffers; not nested whole-pipeline or independent performance evidence.'}
    (output/'TRAINING_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    for name in ('package', 'output'): p.add_argument('--'+name, required=True)
    p.add_argument('--gpu-rate', type=float, required=True); p.add_argument('--deadline', type=float, required=True)
    a = p.parse_args(); print(json.dumps(train(a.package, a.output, a.gpu_rate, a.deadline)))
