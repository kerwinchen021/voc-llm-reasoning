"""Retrospective workload accounting on the audited five-budget corpus."""
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from stochastic_voc.data import digest, write
from stochastic_voc.scale_study import BASELINE, predictions
from voc_controller.model import Controller
from voc_controller.pipeline import read_jsonl, targets


ROOT = Path('artifacts/stochastic-budget-v6')
OUT = Path('artifacts/stochastic-budget-workload-v1')
DESIGN = Path('research/stochastic_voc/BUDGET_V6_COST_DIAGNOSTIC.md')
FIELDS = ['accuracy', 'output', 'input', 'inference_calls', 'verifier_calls']
FIXED = {'always_stop': 'STOP', 'fixed_CONTINUE': 'CONTINUE',
         'fixed_VERIFY': 'VERIFY', 'fixed_RESTART': 'RESTART'}
FROZEN_POLICY = 'mode__reference-c2'


def read(path):
    return json.loads(path.read_text())


def reconstructed_actions(folder, audit):
    for name, sha in audit['source_hashes'].items():
        assert digest(folder / name) == sha, name
    states = {r['state_id']: r for r in read_jsonl(folder / 'states.jsonl')}
    by_action = defaultdict(dict)
    for row in read_jsonl(folder / 'rollouts.jsonl'):
        assert row['cost']['complete'] and not row['fixture_only']
        state = states[row['state_id']]['state']
        cost = row['cost']
        repeat_key = (row['state_id'], row['action'])
        assert row['repeat'] not in by_action[repeat_key]
        by_action[repeat_key][row['repeat']] = [
            float(row['correct']), len(state['reasoning']) + cost['generated_tokens'],
            len(state['prompt']) + cost['input_tokens_submitted'],
            1 + cost['inference_calls'], cost['tool_calls']]
    assert all(set(rows) == {0, 1} for rows in by_action.values())
    actions = {key: np.array([rows[0], rows[1]]) for key, rows in by_action.items()}
    assert set(actions) == {(sid, action) for sid, row in states.items() for action in row['eligible']}
    assert len(states) == audit['questions'] and len(actions) * 2 == audit['rollouts']
    return states, actions


def evaluate(states, actions, ids, probabilities):
    assert len(set(ids)) == len(ids) == len(probabilities)
    results = []
    for state_id, weights in zip(ids, probabilities):
        assert set(weights) == set(states[state_id]['eligible'])
        assert min(weights.values()) >= 0 and abs(sum(weights.values()) - 1) < 1e-10
        results.append(sum(w * actions[state_id, a] for a, w in weights.items()))
    return np.asarray(results)


def means(records):
    return dict(zip(FIELDS, records.mean(axis=(0, 1)).tolist()))


def attributable_setup(states, actions, fit):
    train, validation = set(fit['train_ids']), set(fit['validation_ids'])
    assert len(train) == fit['training_questions'] and not train & validation
    sums = {partition: np.zeros(4) for partition in ('train', 'validation')}
    rows = {r['state']['problem_id']: (sid, r) for sid, r in states.items()}
    for partition, ids in [('train', train), ('validation', validation)]:
        for qid in sorted(ids):
            sid, row = rows[qid]
            state = row['state']
            assert row['partition'] == partition
            prefix = np.array([len(state['reasoning']), len(state['prompt']), 1, 0])
            sums[partition] += prefix
            for action in row['eligible']:
                sums[partition] += (actions[sid, action][:, 1:] - prefix).sum(axis=0)
    return {**{k: dict(zip(FIELDS[1:], v.astype(int).tolist())) for k, v in sums.items()},
            'local_fit_cpu_wall_s_including_auxiliaries': fit['local_fit_wall_s'],
            'total': dict(zip(FIELDS[1:], sum(sums.values()).astype(int).tolist()))}


def weighted_cost(row, weight):
    return row['output'] + weight * row['input']


def optimum_fixed(fixed, floor, weight=0.):
    """Enumerate single controls and all intersections with the accuracy floor."""
    options = [(row,) for row in fixed if row['accuracy'] >= floor - 1e-12]
    weights = [(1.,)] * len(options)
    for pair in combinations(fixed, 2):
        lo, hi = sorted(pair, key=lambda row: row['accuracy'])
        if lo['accuracy'] < floor < hi['accuracy']:
            w = (floor - lo['accuracy']) / (hi['accuracy'] - lo['accuracy'])
            options.append((lo, hi))
            weights.append((1 - w, w))
    if not options:
        return None
    best = min(range(len(options)), key=lambda i: sum(
        w * weighted_cost(r, weight) for r, w in zip(options[i], weights[i])))
    rows, shares = options[best], weights[best]
    result = {field: sum(float(w * r[field]) for r, w in zip(rows, shares)) for field in FIELDS}
    c = [weighted_cost(row, weight) for row in fixed]
    lp = linprog(c, A_ub=[[-r['accuracy'] for r in fixed]], b_ub=[-floor],
                 A_eq=[np.ones(len(fixed))], b_eq=[1.], bounds=(0, 1), method='highs')
    assert lp.success and abs(lp.fun - weighted_cost(result, weight)) < 1e-7
    return {**result, 'weighted_cost': weighted_cost(result, weight),
            'mix': [{'id': r['id'], 'probability': w} for r, w in zip(rows, shares)],
            'lp_verified': True}


def workload_table(fixed, feasible, floor):
    def candidate_cost(row, workload, weight):
        setup = row['setup']['total']
        return weighted_cost(setup, weight) + workload * weighted_cost(row, weight)

    rows = []
    for weight in [0., .25, 1., 4.]:
        comparator = optimum_fixed(fixed, floor, weight)
        for workload in [100, 1000, 10000, 100000, 1000000]:
            best = min(feasible, key=lambda row: candidate_cost(row, workload, weight)) if feasible else None
            rows.append(dict(input_weight=weight, workload=workload, fixed=comparator,
                             fixed_total=workload * comparator['weighted_cost'],
                             best_learned_id=best['id'] if best else None,
                             best_learned_total=candidate_cost(best, workload, weight) if best else None))
    return rows


def main():
    assert not OUT.exists(), 'Retain the immutable diagnostic'
    summary = read(ROOT / 'summary.json')
    audit = read(ROOT / 'AUDIT_AND_DIAGNOSTICS.json')
    source = Path(read(ROOT / 'RUN.json')['source'])
    raw = read(source / 'AUDIT.json')
    prior = read(ROOT / 'GLOBAL_REFERENCE.json')
    acq = read(ROOT / 'ACQUISITION_COST.json')
    assert audit['status'] == raw['status'] == 'passed' and summary['status'] == 'complete'
    assert digest(ROOT / 'summary.json') == audit['summary_sha256'] == prior['summary_sha256']
    assert digest(source / 'AUDIT.json') == acq['raw_audit_sha256']
    assert digest(BASELINE) == prior['original_checkpoint_sha256']
    fixed, learned, frozen = [], [], []
    original, verified = None, 0
    for check in raw['budgets']:
        budget = check['budget']
        states, actions = reconstructed_actions(source / f'B{budget}', check)
        ids = [key for key, row in states.items() if row['partition'] == 'validation']
        assert len(ids) == 32
        fixed_arrays = {}
        for name, action in FIXED.items():
            probs = [{a: float(a == (action if action in states[s]['eligible'] else 'STOP'))
                      for a in states[s]['eligible']} for s in ids]
            arr = evaluate(states, actions, ids, probs)
            fixed_arrays[name] = dict(zip(ids, arr))
            fixed.append(dict(id=f'B{budget}/{name}', budget=budget, policy=name, **means(arr)))
        if budget == 4608:
            items, _ = targets(source / 'B4608', .1, 0.)
            rows = predictions(Controller(read(BASELINE)), [r for r in items if r['partition'] == 'validation'])
            probs = [{a: float(a == row['greedy']) for a in row['item']['eligible']} for row in rows]
            original = means(evaluate(states, actions, [row['item']['state_id'] for row in rows], probs))
            assert abs(original['accuracy'] - prior['original_at_B4608']['accuracy']) < 1e-12
            assert abs(original['output'] - prior['original_at_B4608']['full_tokens']) < 1e-9
        for fit in [x for x in summary['configurations'] if x['budget'] == budget]:
            assert fit['status'] == 'complete'
            assert digest(Path(fit['checkpoint'])) == fit['checkpoint_sha256']
            setup = attributable_setup(states, actions, fit)
            saved = {r['id']: r['metrics'] for r in fit['policy_grid']}
            for point in read(ROOT / fit['id'] / 'POLICY_POINTS.json'):
                name, order = point['id'], point['state_ids']
                assert set(order) == set(ids)
                arr = evaluate(states, actions, order, point['probabilities'])
                assert np.allclose(arr[:, :, :2], np.array(point['per_repeat'])[:, :, :2], rtol=0., atol=1e-10)
                verified += 1
                metric = means(arr)
                assert abs(metric['accuracy'] - saved[name]['accuracy']) < 1e-12
                assert abs(metric['output'] - saved[name]['full_tokens']) < 1e-9
                if name in fixed_arrays:
                    assert np.array_equal(arr, np.array([fixed_arrays[name][s] for s in order]))
                    continue
                rec = dict(id=f"{fit['id']}/{name}", budget=budget, training_questions=fit['training_questions'],
                           seed=fit['seed'], policy=name, entropy=saved[name]['entropy'], setup=setup, **metric)
                learned.append(rec)
                if budget == 4000 and fit['training_questions'] == 24 and name == FROZEN_POLICY:
                    frozen.append(rec)
    assert len(fixed) == 20 and len(frozen) == 3 and original is not None
    mean_frozen = {k: float(np.mean([r[k] for r in frozen])) for k in FIELDS}
    floors = {'old_accuracy': original['accuracy'], 'old_plus_0_1pp': original['accuracy'] + .001,
              'frozen_candidate_mean_accuracy': mean_frozen['accuracy']}
    outcomes = {}
    menu2 = [r for r in fixed if r['budget'] in {4000, 4608}]
    for label, floor in floors.items():
        feasible = [r for r in learned if r['accuracy'] >= floor - 1e-12]
        grouped = defaultdict(list)
        for r in learned:
            grouped[r['budget'], r['training_questions'], r['policy']].append(r)
        stable = [dict(ids=[r['id'] for r in group], mean_output=float(np.mean([r['output'] for r in group])),
                       worst_output=max(r['output'] for r in group)) for group in grouped.values()
                  if len(group) == 3 and all(r['accuracy'] >= floor - 1e-12 for r in group)]
        stable_best = min(stable, key=lambda r: r['mean_output']) if stable else None
        best = min(feasible, key=lambda r: r['output']) if feasible else None
        best_fixed = min((r for r in fixed if r['accuracy'] >= floor - 1e-12), key=lambda r: r['output'])
        fixed_mix = optimum_fixed(fixed, floor)
        best_output = min(x['output'] for x in [best, fixed_mix] if x is not None)
        outcomes[label] = dict(accuracy_floor=floor, feasible_individual_learned=len(feasible),
            best_individual_learned=best, stable_three_fit_count=len(stable), stable_three_fit_best=stable_best,
            best_fixed=best_fixed, fixed_mix_all= fixed_mix, fixed_mix_online_menu=optimum_fixed(menu2, floor),
            lowest_output_in_tested_comparison=best_output,
            best_output_saving_relative_to_original=1 - best_output / original['output'],
            output_thresholds={str(f): {'max_output': (1-f) * original['output'],
                'met': best_output <= (1-f) * original['output']} for f in [.3, .4]},
            workloads=workload_table(fixed, feasible, floor))
    contrasts = []
    for candidate in frozen:
        comparator = optimum_fixed(fixed, candidate['accuracy'])
        saving = original['output'] - candidate['output']
        eligible = candidate['accuracy'] >= floors['old_plus_0_1pp'] and saving > 0
        setup = candidate['setup']['total']['output']
        contrasts.append(dict(candidate=candidate, matched_fixed_mix=comparator,
            output_excess_vs_fixed=candidate['output']-comparator['output'],
            lower_bound_output_crossing_vs_sunk_old=setup / saving if eligible else None,
            empirical_accuracy_floor_met=candidate['accuracy'] >= floors['old_plus_0_1pp']))
    OUT.mkdir()
    result = dict(utc=datetime.now(timezone.utc).isoformat(), status='complete',
        study_sha256=digest(DESIGN), source_summary_sha256=digest(ROOT / 'summary.json'),
        raw_audit_sha256=digest(source / 'AUDIT.json'), code_sha256=digest(__file__),
        reconstructed_policy_arrays=verified, fixed_controls=fixed, learned_records=len(learned),
        frozen_candidate_mean=mean_frozen, frozen_candidate_contrasts=contrasts,
        frozen_mean_matched_fixed_mix=optimum_fixed(fixed, mean_frozen['accuracy']),
        original70=original, outcomes=outcomes,
        physical_acquisition_recorded=acq['physical_acquisition']['recorded'],
        physical_acquisition_recorded_complete=acq['physical_acquisition']['recorded_token_totals_complete'],
        total_v6_fit_analysis_cpu_s=summary['local_fit_and_analysis_wall_s'],
        scope='32 reused development questions and one frozen Qwen3-0.6B. Retrospective accuracy and expected token/call counts.',
        missing=['Valid population accuracy feasibility', 'Compatible measured total compute',
                 'Complete historical software fitting and search costs', 'Independent workload validation'],
        no_new_inference=True, confirmation_used=False, online_protocol_changed=False)
    write(OUT / 'SUMMARY.json', result)
    write(OUT / 'LEARNED_POINTS.json', learned)
    print(json.dumps({k: {'floor': v['accuracy_floor'], 'best_saving': v['best_output_saving_relative_to_original'],
        'fixed': v['fixed_mix_all'], 'best_learned_id': (v['best_individual_learned'] or {}).get('id')}
        for k,v in outcomes.items()}, indent=2))


if __name__ == '__main__':
    main()
