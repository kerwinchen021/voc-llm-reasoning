"""One fixed representation update emphasizing the value of acting over STOP."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.train_restart_risk import cached

ART = Path('artifacts/stop-gain-lora-20261112')
INPUT = Path('artifacts/advantage-voc-20261112/run/training/new-training-items.json')


def utility_loss(raw, target, mask, price=0.):
    """0.5 STOP BCE +0.25 masked action BCE +0.1 cost Huber +1 STOP-relative gain MSE +0.5 utility ranking."""
    import torch
    from torch.nn import functional as F
    from scripts.lora_value_controller import combine
    logits, cost = combine(raw); probabilities = logits.sigmoid()
    weight = mask.float(); denominator = weight.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(logits, target[:, :, 0], reduction='none')
    absolute = (bce*weight).sum()/denominator
    stop = (bce[:, 0]*weight[:, 0]).sum()/weight[:, 0].sum().clamp_min(1)
    huber = (F.smooth_l1_loss(cost, target[:, :, 1:], reduction='none').mean(-1)*weight).sum()/denominator
    paired = mask & mask[:, :1]; paired = paired.clone(); paired[:, 0] = False
    truth_gain = target[:, :, 0]-target[:, :1, 0]
    gain = probabilities-probabilities[:, :1]
    relative = ((gain-truth_gain).square()*paired).sum()/paired.sum().clamp_min(1)
    truth = target[:, :, 0]-price*target[:, :, 1]
    estimate = probabilities-price*cost[:, :, 0]
    difference = truth[:, :, None]-truth[:, None, :]
    prediction = estimate[:, :, None]-estimate[:, None, :]
    pair_weight = difference.abs()*(mask[:, :, None] & mask[:, None, :])
    ranking = (F.softplus(-difference.sign()*prediction/.1)*pair_weight).sum()/pair_weight.sum().clamp_min(1)
    loss = .5*stop+.25*absolute+.1*huber+relative+.5*ranking
    return loss, dict(stop=float(stop.detach()), absolute=float(absolute.detach()),
        cost=float(huber.detach()), gain=float(relative.detach()), ranking=float(ranking.detach()))


def folds():
    return [dict(fit=list(range(640))+[640+i for i in range(256) if (i//8) % 4 != fold],
        held=[640+i for i in range(256) if (i//8) % 4 == fold]) for fold in range(4)]


def add_gains(predictions):
    for row in predictions.values():
        stop = row['STOP']['probability']
        for action, value in row.items():
            value['gain_over_stop'] = 0. if action == 'STOP' else value['probability']-stop
    return predictions


def train(output, deadline):
    import torch
    from scripts.advantage_design import PRICES
    from scripts.lora_value_controller import train_one, predict_items
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    registration = json.loads((ART/'REGISTRATION.json').read_text())
    for path, checksum in {**registration['source_sha256'], **registration['training_input_sha256']}.items():
        require(digest(path) == checksum, 'Registered code or training data changed')
    old = cached(); new = json.loads(INPUT.read_text()); items = old+new
    require(len(old) == 640 and len(new) == 256 and len({r['state']['problem_id'] for r in items}) == 896,
        'Require the registered disjoint896-question fitting bank')
    require(torch.cuda.is_available() and 600 < deadline-time.time() <= 1760, 'Protected training window unavailable')
    predictions = {}; membership = []; start = time.perf_counter()
    for number, fold in enumerate(folds()):
        net, record = train_one(items, fold['fit'], output/f'outer-{number}', epochs=4,
            seed=342+number, deadline=deadline, loss_fn=utility_loss, prices=PRICES)
        values, hidden = predict_items(net, record, items, fold['held']); predictions.update(add_gains(values))
        np.save(output/f'outer-{number}/held-features.npy', hidden, allow_pickle=False)
        membership.append(dict(fit_ids=[items[i]['state']['problem_id'] for i in fold['fit']],
            held_ids=[items[i]['state']['problem_id'] for i in fold['held']]))
        (output/'OOF_PREDICTIONS.json').write_text(json.dumps(predictions, allow_nan=False)+'\n')
        (output/'FOLDS.json').write_text(json.dumps(membership, indent=2)+'\n')
        del net, hidden; gc.collect(); torch.cuda.empty_cache()
        print(json.dumps(dict(outer_complete=number, oof_questions=len(predictions))), flush=True)
    net, record = train_one(items, list(range(896)), output/'final', epochs=4,
        seed=342, deadline=deadline, loss_fn=utility_loss, prices=PRICES)
    values, hidden = predict_items(net, record, items, list(range(896)))
    (output/'FINAL_FITTING_PREDICTIONS.json').write_text(json.dumps(add_gains(values), allow_nan=False)+'\n')
    np.save(output/'FINAL_FITTING_FEATURES.npy', hidden, allow_pickle=False)
    del net, hidden; gc.collect(); torch.cuda.empty_cache()
    report = dict(status='complete', questions=896, old_aggregate_questions=640, new_two_repeat_questions=256,
        outer_models=4, final_models=1, epochs=4, final_seed=342,
        trainable_parameters=record['trainable_parameters'], frozen_solver_unchanged=True,
        fresh_labels_collected=0, test_outcomes_read=False, serving_efficiency_measured=False,
        oof_question_count=len(predictions), training_loss=utility_loss.__doc__, prices=list(PRICES),
        source_commit=Path('SOURCE_COMMIT').read_text().strip(), registration_sha256=digest(ART/'REGISTRATION.json'),
        elapsed_seconds=time.perf_counter()-start,
        scope='One fixed training-only LoRA representation update; OOF new-question development, not independent model selection or new held-out accuracy. Existing physical calibration requires new on-policy validation before deployment.')
    (output/'TRAINING_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(training_complete=True, elapsed_seconds=report['elapsed_seconds'])), flush=True)
    return report


if __name__ == '__main__':
    plan = json.loads(Path('EXECUTION_PLAN.json').read_text())
    require(plan['project_total_limit_usd'] == 70. and not plan['allowance_reset'], 'Budget cap changed')
    train('outputs/stop-gain-lora/model', plan['guest_deadline_epoch'])
