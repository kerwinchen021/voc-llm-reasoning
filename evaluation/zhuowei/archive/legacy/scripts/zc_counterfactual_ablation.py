"""Compare paired and one-action-per-prefix supervision on saved rollout tables."""
from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from statistics import mean

from scripts.audit_compare_study import audit_collection
from voc_controller.model import fit
from voc_controller.pipeline import new_output, targets, write_json
from voc_controller.state import ACTIONS, State
from voc_controller.tradeoff import _replay


def matched_masks(items, seed):
    """Allocate labels using IDs and eligibility only. Each arm gets the same action counts."""
    strata = defaultdict(list)
    support = Counter()
    for item in items:
        if item['partition'] == 'train':
            actions = tuple(a for a in ACTIONS if a in item['eligible'])
            strata[actions].append(item['state_id'])
            support.update(actions)
    rng = random.Random(seed)
    paired, single = {}, {}
    for available, ids in sorted(strata.items()):
        ids.sort()
        rng.shuffle(ids)
        for start in range(0, len(ids), len(available)):
            block = ids[start:start + len(available)]
            if len(block) < 2:
                continue
            # In a short final block, retain rarer eligible actions first.
            actions = list(available)
            rng.shuffle(actions)
            actions.sort(key=support.get)
            actions = actions[:len(block)]
            rng.shuffle(actions)
            paired[rng.choice(block)] = actions
            single.update({state: [action] for state, action in zip(block, actions)})
    counts = Counter(a for actions in paired.values() for a in actions)
    if 'STOP' not in counts or len(counts) < 2:
        raise ValueError('Insufficient eligible fitting states for a matched comparison')
    if counts != Counter(a for actions in single.values() for a in actions):
        raise ValueError('Unbalanced action allocation')
    return {'paired': paired, 'single': single}


def masked_fit(items, mask, model_seed, penalty):
    rows = []
    for item in items:
        observed = list(item['q']) if item['partition'] == 'validation' else mask.get(item['state_id'], [])
        if observed:
            rows.append({**{k: item[k] for k in ('state', 'features', 'partition')},
                         'q': {a: item['q'][a] for a in observed},
                         'standard_error': {a: item['standard_error'][a] for a in observed}})
    model, _ = fit(rows, seed=model_seed, penalty=penalty, partial_training_labels=True)
    return model


def training_cost(mask, states, raw):
    selected = [r for r in raw if r['action'] in mask.get(r['state_id'], ())]
    prefix_tokens = sum(len(s['state']['reasoning']) for s in states if s['state_id'] in mask)
    return {'prefixes': len(mask), 'state_action_labels': sum(map(len, mask.values())),
            'rollouts': len(selected), 'rollouts_by_action': dict(Counter(r['action'] for r in selected)),
            'training_generated_tokens_with_prefix': prefix_tokens + sum(r['cost']['generated_tokens'] for r in selected)}


def validate_protocol(train, test, items, held):
    for section, keys in [('model', ('backend', 'model_id', 'resolved_revision', 'chat_template_sha256', 'dtype')),
                          ('settings', ('actions', 'checkpoints', 'remaining_tokens', 'remaining_budgets', 'step_tokens')),
                          ('run_config', ('sampling', 'answer_budget'))]:
        for key in keys:
            if train[section][key] != test[section][key]:
                raise ValueError(f'Incompatible {section}.{key}')
    if train.get('verification_protocol', 1) != test.get('verification_protocol', 1):
        raise ValueError('Incompatible verification protocol')
    for key in ('source', 'revision'):
        if train['run_config']['data'][key] != test['run_config']['data'][key]:
            raise ValueError(f'Incompatible dataset {key}')
    if train['dataset'].get('resolved_revision') != test['dataset'].get('resolved_revision'):
        raise ValueError('Dataset snapshots differ')
    if train['run_config']['data']['split'] != 'train' or test['run_config']['data']['split'] != 'test':
        raise ValueError('Use a training collection and a separate test comparison')
    question = lambda item: ' '.join(item['state']['question'].split())
    fit_keys, test_keys = set(map(question, items)), set(map(question, held))
    if len(fit_keys) != len(items) or len(test_keys) != len(held) or fit_keys & test_keys:
        raise ValueError('Expected one state per question and disjoint training/test questions')


def delta_summary(per_question, bootstrap_seed=42, draws=5000):
    """Average allocations within each question before resampling questions."""
    rng = random.Random(bootstrap_seed)
    metrics = ('accuracy', 'tokens', 'utility')
    rows = [{k: mean(r[k] for r in reps) for k in metrics} for reps in per_question.values()]
    samples = {k: [] for k in metrics}
    for _ in range(draws):
        draw = rng.choices(rows, k=len(rows))
        for key in metrics:
            samples[key].append(mean(r[key] for r in draw))
    result = {}
    for key in metrics:
        samples[key].sort()
        result[key] = {'mean': mean(row[key] for row in rows),
                       'question_bootstrap_95': [samples[key][int(.025 * draws)], samples[key][int(.975 * draws)]]}
    return result


def run(training, comparison, output, seeds=(11, 23, 37, 53, 71), model_seed=42, penalty=.1):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide distinct allocation seeds')
    train, _, train_raw, train_audit = audit_collection(training, 'collect')
    items, _ = targets(training, penalty, 0.)
    test, held, test_raw, test_audit = audit_collection(comparison, 'compare')
    validate_protocol(train, test, items, held)
    outcomes = defaultdict(list)
    for row in test_raw:
        outcomes[row['state_id'], row['action']].append(row)
    report = {'scope': 'Post-hoc held-out offline replay of the legacy linear-Q controller',
              'penalty_per_1024_generated_tokens': penalty, 'model_seed': model_seed,
              'allocation_seeds': list(seeds), 'train_hashes': train_audit['sha256'], 'test_hashes': test_audit['sha256'],
              'fitting_questions_available': sum(i['partition'] == 'train' for i in items),
              'shared_calibration_questions': sum(i['partition'] == 'validation' for i in items),
              'test_questions': len(held), 'runs': []}
    masks_by_seed, choices_by_seed = {}, {}
    per_question = defaultdict(list)
    for seed in seeds:
        masks = matched_masks(items, seed)
        masks_by_seed[str(seed)] = masks
        run_info = {'seed': seed}
        rows = {}
        for arm, mask in masks.items():
            controller = masked_fit(items, mask, model_seed, penalty)
            controller.artifact['collection_manifest'] = train
            decisions = {h['state_id']: controller.choose(State.from_dict(h['state']), h['eligible'])[0] for h in held}
            rows[arm] = _replay(held, outcomes, lambda h: (decisions[h['state_id']], 0.))
            choices_by_seed.setdefault(str(seed), {})[arm] = decisions
            run_info[arm] = {'label_budget': training_cost(mask, items, train_raw),
                             'actions': dict(Counter(decisions.values())),
                             'accuracy': mean(r['accuracy'] for r in rows[arm]),
                             'mean_full_tokens': mean(r['full_generated_tokens'] for r in rows[arm])}
        if run_info['paired']['label_budget']['rollouts_by_action'] != run_info['single']['label_budget']['rollouts_by_action']:
            raise ValueError('Realized training rollout counts differ')
        for paired, single in zip(rows['paired'], rows['single']):
            if paired['question_key'] != single['question_key']:
                raise ValueError('Replay membership mismatch')
            d_acc = paired['accuracy'] - single['accuracy']
            d_tokens = paired['full_generated_tokens'] - single['full_generated_tokens']
            per_question[paired['question_key']].append({'accuracy': d_acc, 'tokens': d_tokens,
                                                        'utility': d_acc - penalty * d_tokens / 1024})
        report['runs'].append(run_info)
    report['paired_minus_single'] = delta_summary(per_question)
    destination = new_output(output)
    write_json(destination / 'report.json', report)
    write_json(destination / 'fit_masks.json', masks_by_seed)
    write_json(destination / 'test_choices.json', choices_by_seed)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', required=True)
    parser.add_argument('--comparison', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = run(args.training, args.comparison, args.output)
    print(report['paired_minus_single'])


if __name__ == '__main__':
    main()
