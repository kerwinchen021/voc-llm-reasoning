"""Audit and summarize the frozen fresh-development online experiment.

No fitting, temperature search, cohort filtering or confirmation-set access.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

import numpy as np

from stochastic_voc.budget_online import causal_diagnostics, choose, load_plan
from stochastic_voc.data import digest
from stochastic_voc.mechanism import decomposition
from stochastic_voc.metrics import scalar_cluster_ci
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade, read_jsonl, write_json
from voc_controller.state import State, eligible

METRICS = ('correct', 'full_generated_tokens', 'fresh_latency_component_sum_s',
           'input_tokens_submitted', 'inference_calls', 'tool_calls', 'controller_s')


def assert_numeric_equal(left, right):
    """Permit only cross-platform floating-point roundoff in frozen replay."""
    if isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            assert_numeric_equal(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_numeric_equal(a, b)
    elif isinstance(left, (float, int)) and not isinstance(left, bool):
        assert np.isclose(left, right, rtol=1e-12, atol=1e-10)
    else:
        assert left == right


def question_matrix(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['problem_id']].append([r[k] for k in METRICS])
    ids = sorted(grouped)
    return ids, np.asarray([np.mean(grouped[pid], axis=0) for pid in ids])


def point(rows):
    ids, matrix = question_matrix(rows)
    means = matrix.mean(axis=0)
    result = dict(zip(METRICS, (float(v) for v in means)))
    result.update(questions=len(ids), records=len(rows), question_first_aggregation=True,
                  fit_replicates_are_not_models=True)
    action_counts = Counter(r.get('action') for r in rows if r.get('action'))
    result['realized_action_frequencies'] = {a: n / len(rows) for a, n in action_counts.items()}
    return result


def contrast(left, right, *, samples=4000, seed=87101):
    ids, x = question_matrix(left)
    other, y = question_matrix(right)
    if ids != other:
        raise ValueError('Paired question cohorts differ')
    if len(ids) < 2:
        raise ValueError('At least two independent question clusters required')
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(samples, len(ids)))
    a, b = x[draws].mean(axis=1), y[draws].mean(axis=1)
    result = dict(questions=len(ids), unit='question; retain all prefix seeds and fits in each cluster',
                  conditional_on_seed_fit_panel=True, pointwise=True, selection_adjusted=False)
    for index, key in enumerate(METRICS):
        d = a[:, index] - b[:, index]
        result[key + '_difference'] = dict(mean=float((x[:, index] - y[:, index]).mean()),
                                          ci95=np.quantile(d, [.025, .975]).tolist())
        if key in ('full_generated_tokens', 'fresh_latency_component_sum_s', 'input_tokens_submitted', 'inference_calls'):
            if np.any(b[:, index] <= 0):
                raise ValueError('Nonpositive reference cost')
            result[key + '_saving_fraction'] = dict(mean=float(1 - x[:, index].mean() / y[:, index].mean()),
                ci95=np.quantile(1 - a[:, index] / b[:, index], [.025, .975]).tolist())
    return result


def weighted_records(items, rolls, budget):
    by = {(r['state_id'], r['action']): r for r in rolls}
    result = []
    for item in items:
        state = State.from_dict(item['state'])
        for name, c in item['choices'].items():
            values = dict(correct=0., full_generated_tokens=float(len(state.reasoning)),
                          input_tokens_submitted=float(len(state.prompt)), inference_calls=1., tool_calls=0.,
                          fresh_latency_component_sum_s=state.prefix_wall_s + item['eligibility_s'] + c['controller_s'],
                          controller_s=c['controller_s'])
            for action, p in c['probabilities'].items():
                r = by[(state.id, action)]
                values['correct'] += p * r['correct']
                values['full_generated_tokens'] += p * r['cost']['generated_tokens']
                values['input_tokens_submitted'] += p * r['cost']['input_tokens_submitted']
                values['inference_calls'] += p * r['cost']['inference_calls']
                values['tool_calls'] += p * r['cost']['tool_calls']
                values['fresh_latency_component_sum_s'] += p * r['cost']['solver_s']
            result.append(dict(**values, configuration=name, group=c['group'], fit_seed=c['fit_seed'],
                problem_id=state.problem_id, prefix_seed=state.prefix_seed, budget=budget,
                action=None, expected_fork_value=True, not_an_extra_deployment=True))
    return result


def audit_budget(directory, budget, plan, adapters, cost_models, configs):
    config, spec, problems, data = configs[budget]
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['status'] != 'complete' or manifest['errors']:
        raise ValueError('Incomplete or erroneous budget acquisition')
    items, rolls, records = [read_jsonl(directory / n) for n in ('states.jsonl', 'rollouts.jsonl', 'records.jsonl')]
    if read_jsonl(directory / 'errors.jsonl'):
        raise ValueError('Acquisition errors present')
    expected = {(p.id, seed) for p in problems for seed in config.seeds}
    actual = [(r['state']['problem_id'], r['state']['prefix_seed']) for r in items]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError('Duplicate or missing state')
    by_problem = {p.id: p for p in problems}
    by_state = {r['state_id']: r for r in items}
    by_fork = {(r['state_id'], r['action']): r for r in rolls}
    by_record = {(r['state_id'], r['configuration']): r for r in records}
    recipes = {r['id']: r for r in plan['recipes'] if r['budget'] == budget}
    assert len(by_fork) == len(rolls) and len(by_record) == len(records)
    assert len(records) == len(items) * len(recipes)
    assert len(rolls) == sum(len(i['eligible']) for i in items)
    for item in items:
        state = State.from_dict(item['state'])
        assert state.id == item['state_id']
        assert item['eligible'] == eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
        assert set(item['choices']) == set(recipes)
        assert item['online_action_seed'] == derived_seed(state.prefix_seed, state.id, plan['continuation_namespace'])
        selected_adapters = {k: a for k, a in adapters.items() if plan['checkpoints'][k]['budget'] == budget}
        recalculated = causal_diagnostics(state, item['eligible'], selected_adapters, cost_models,
                                         budget, config.answer_budget, spec['step_tokens'])
        for name, diagnostic in recalculated.items():
            assert_numeric_equal(diagnostic['full_token_prediction'], item['diagnostics'][name]['full_token_prediction'])
            assert_numeric_equal(diagnostic['reliability'], item['diagnostics'][name]['reliability'])
        for name, recipe in recipes.items():
            stored = item['choices'][name]
            fresh = choose(recipe, adapters.get(recipe['checkpoint']), state, item['eligible'],
                           state.prefix_seed, plan['action_sampling_namespace'])
            assert fresh['action'] == stored['action']
            assert_numeric_equal(fresh['probabilities'], stored['probabilities'])
            assert_numeric_equal(fresh['q_values'], stored['q_values'])
            record = by_record[(state.id, name)]
            fork = by_fork[(state.id, stored['action'])]
            assert record['action'] == stored['action'] and record['correct'] == fork['correct']
            assert record['full_generated_tokens'] == len(state.reasoning) + fork['cost']['generated_tokens']
            assert record['input_tokens_submitted'] == len(state.prompt) + fork['cost']['input_tokens_submitted']
            assert record['inference_calls'] == 1 + fork['cost']['inference_calls']
            assert record['cost_complete'] and not record['budget_violation']
            expected_time = state.prefix_wall_s + fork['cost']['solver_s'] + item['eligibility_s'] + stored['controller_s']
            assert abs(record['fresh_latency_component_sum_s'] - expected_time) < 1e-9
    for row in rolls:
        assert not row['fixture_only']
        item = by_state[row['state_id']]
        assert row['generated_utc'] >= item['committed_utc'] and row['seed'] == item['online_action_seed']
        assert row['cost']['complete'] and row['cost']['generated_tokens'] <= budget
        count = sum(len(row[k]['token_ids']) for k in ('continuation', 'answer') if row.get(k) is not None)
        assert count == row['cost']['generated_tokens']
        regraded = grade(dict(row), by_problem[row['problem_id']])
        assert regraded['correct'] == row['correct'] and regraded['status'] == row['status']
    return items, rolls, records


def summarize_groups(rows):
    grouped, configurations = defaultdict(list), defaultdict(list)
    for r in rows:
        grouped[r['group']].append(r)
        configurations[r['configuration']].append(r)
    comparisons = [('reference-c2-mode', 'greedy'), ('reference-c2-mode', 'original70_greedy'),
        ('reference-c2-mode', 'B4000_fixed_STOP'), ('reference-c2-mode', 'B4608_fixed_STOP'),
        ('reference-c2', 'reference-c2-mode'), ('reference-c2', 'greedy'),
        ('reference-c2', 'softmax-c2'), ('reference-c2', 'bootstrap_thompson'),
        ('B4000_fixed_STOP', 'original70_greedy'), ('B4608_fixed_STOP', 'original70_greedy')]
    contrasts = {a + ' minus ' + b: contrast(grouped[a], grouped[b]) for a, b in comparisons}
    individual = {}
    for seed in (42, 43, 44):
        prefix = f'B4000-D24-seed{seed}__'
        candidate = configurations[prefix + 'reference-c2-mode']
        individual[str(seed)] = dict(vs_same_fit_greedy=contrast(candidate, configurations[prefix + 'greedy']),
                                    vs_original70=contrast(candidate, grouped['original70_greedy']))
    return dict(by_group={k: point(v) for k, v in grouped.items()},
                by_configuration={k: point(v) for k, v in configurations.items()},
                contrasts=contrasts, individual_fit_primary_contrasts=individual)


def frozen_fixed_mixture(records, controls, expected_questions, expected_seeds):
    """Combine one committed fixed outcome per budget for each question/seed pair."""
    keys = {(q, seed) for q in expected_questions for seed in expected_seeds}
    by_id = {arm['configuration']: {} for arm in controls}
    weights = [c['weight'] for c in controls]
    if len(by_id) != len(controls) or not all(0 < w <= 1 for w in weights) or not np.isclose(sum(weights), 1.):
        raise ValueError('Invalid frozen mixture weights')
    for row in records:
        cells = by_id.get(row['configuration'])
        if cells is None:
            continue
        key = row['problem_id'], row['prefix_seed']
        if key in cells:
            raise ValueError('Duplicate fixed-arm deployment')
        cells[key] = row
    if any(set(cells) != keys for cells in by_id.values()):
        raise ValueError('Fixed-arm deployment panels differ from the protocol')
    combined = []
    for q, seed in sorted(keys):
        key = q, seed
        metrics = {name: sum(c['weight'] * by_id[c['configuration']][key][name] for c in controls)
                   for name in METRICS}
        combined.append(dict(**metrics, problem_id=q, prefix_seed=seed, action=None))
    return combined


def fixed_workload_comparison(records, plan, amendment):
    controls = amendment['controls']
    mixture = frozen_fixed_mixture(records, controls, plan['problem_ids'], plan['prefix_seed_panel'])
    candidates = [r for r in records if r['group'] == 'reference-c2-mode']
    return dict(controls=controls, expected_outcome=point(mixture),
        mean_across_fits_vs_mixture=contrast(candidates, mixture),
        per_fit_vs_mixture={str(seed): contrast([r for r in candidates if r['fit_seed'] == seed], mixture)
                           for seed in (42, 43, 44)},
        scope=amendment['scope'], allocation_overhead_in_component_time=False,
        no_additional_model_calls=True, primary_gate_changed=False)


def reference_analysis(root, plan, online_items, registration, problems):
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['status'] == 'complete' and not manifest['errors']
    items, rolls = read_jsonl(root / 'states.jsonl'), read_jsonl(root / 'rollouts.jsonl')
    assert not read_jsonl(root / 'errors.jsonl')
    assert {r['state']['problem_id'] for r in items} == set(plan['independent_reference']['problem_ids'])
    assert len(items) == len(plan['independent_reference']['problem_ids'])
    source = {r['state_id']: r for r in online_items}
    by_problem = {p.id: p for p in problems}
    by_reference_state = {r['state_id']: r for r in items}
    assert len(rolls) == sum(len(r['eligible']) * 4 for r in items)
    by = defaultdict(list)
    for r in rolls:
        assert r['reference_only'] and not r['fixture_only'] and r['cost']['complete']
        item = by_reference_state[r['state_id']]
        assert r['action'] in item['eligible'] and r['generated_utc'] >= item['committed_utc']
        assert sum(len(r[k]['token_ids']) for k in ('continuation', 'answer') if r.get(k) is not None) == r['cost']['generated_tokens']
        assert r['cost']['generated_tokens'] <= 4000
        regraded = grade(dict(r), by_problem[r['problem_id']])
        assert regraded['correct'] == r['correct'] and regraded['status'] == r['status']
        by[(r['state_id'], r['action'])].append(r)
    identities, expected_cost_rows, selected_cost_rows = [], [], []
    for item in items:
        state = State.from_dict(item['state'])
        assert state.prefix_seed == plan['independent_reference']['prefix_seed'] and state.remaining == 4000
        assert item['independent_reference_seeds'] == [derived_seed(state.prefix_seed, state.id,
            plan['independent_reference']['namespace'] + ':' + str(i)) for i in range(4)]
        assert item['state'] == source[state.id]['state'] and item['choices'] == source[state.id]['choices']
        allowed = item['eligible']
        values = []
        for action in allowed:
            rr = sorted(by[(state.id, action)], key=lambda r: r['repeat'])
            assert [r['repeat'] for r in rr] == list(range(4))
            assert [r['seed'] for r in rr] == item['independent_reference_seeds']
            assert item['online_action_seed'] not in item['independent_reference_seeds']
            values.append([[float(r['correct']), len(state.reasoning) + r['cost']['generated_tokens'],
                            float(r['correct']) - .1 * r['cost']['generated_tokens'] / 1024] for r in rr])
        values = np.asarray(values)
        for name, diagnostic in item['diagnostics'].items():
            rel = diagnostic['reliability']
            q = [rel['predicted_q'][a] for a in allowed]
            g = allowed.index(rel['greedy_action'])
            recipe = item['choices'][name + '__reference-c2']
            p = np.asarray([recipe['probabilities'][a] for a in allowed])
            prior_spec = next(r['spec']['reference'] for r in plan['recipes']
                              if r['id'] == name + '__reference-c2')
            p0 = np.asarray([prior_spec[a] for a in allowed], dtype=float)
            p0 /= p0.sum()
            v = values[:, :, 2].mean(axis=1)
            d = decomposition(q, v, p, g)
            mode = allowed.index(item['choices'][name + '__reference-c2-mode']['action'])
            expected = np.einsum('a,arm->rm', p, values)
            prior_expected = np.einsum('a,arm->rm', p0, values)
            stop = allowed.index('STOP')
            d.update(problem_id=state.problem_id, checkpoint=name, greedy_action=allowed[g],
                selected_q_bias=float(q[g] - v[g]), finite_reference_greedy_wrong=bool(v[g] < v.max() - 1e-12),
                expected_accuracy_gain_vs_greedy=float((expected[:, 0] - values[g, :, 0]).mean()),
                expected_full_token_difference_vs_greedy=float((expected[:, 1] - values[g, :, 1]).mean()),
                expected_utility_gain_vs_mode=float((expected[:, 2] - values[mode, :, 2]).mean()),
                expected_utility_gain_vs_training_prior=float((expected[:, 2] - prior_expected[:, 2]).mean()),
                expected_accuracy_gain_vs_training_prior=float((expected[:, 0] - prior_expected[:, 0]).mean()),
                expected_full_token_difference_vs_training_prior=float((expected[:, 1] - prior_expected[:, 1]).mean()),
                training_prior_utility_gain_vs_greedy=float((prior_expected[:, 2] - values[g, :, 2]).mean()),
                training_prior_accuracy_gain_vs_greedy=float((prior_expected[:, 0] - values[g, :, 0]).mean()),
                training_prior_full_token_difference_vs_greedy=float((prior_expected[:, 1] - values[g, :, 1]).mean()),
                training_prior_utility_gain_vs_stop=float((prior_expected[:, 2] - values[stop, :, 2]).mean()),
                training_prior_accuracy_gain_vs_stop=float((prior_expected[:, 0] - values[stop, :, 0]).mean()),
                training_prior_full_token_difference_vs_stop=float((prior_expected[:, 1] - values[stop, :, 1]).mean()),
                reference_repeat_utility_differences=(expected[:, 2] - values[g, :, 2]).tolist(),
                reliability={k: rel[k] for k in ('q_margin', 'top_two_gap_head_std', 'head_greedy_disagreement')})
            identities.append(d)
            for ai, action in enumerate(allowed):
                expected_cost_rows.append(dict(problem_id=state.problem_id, checkpoint=name, action=action,
                    predicted_full=diagnostic['full_token_prediction'][action], actual_full=float(values[ai, :, 1].mean())))
            for suffix in ('greedy', 'reference-c2-mode', 'reference-c2'):
                ai = allowed.index(item['choices'][name + '__' + suffix]['action'])
                selected_cost_rows.append(dict(problem_id=state.problem_id, checkpoint=name, policy=suffix,
                    predicted_full=diagnostic['full_token_prediction'][allowed[ai]], actual_full=float(values[ai, :, 1].mean())))
    keys = ('estimated_value_sacrifice', 'relative_error_correction', 'independent_utility_gain',
            'selected_q_bias', 'expected_accuracy_gain_vs_greedy', 'expected_full_token_difference_vs_greedy',
            'expected_utility_gain_vs_mode', 'finite_reference_greedy_wrong')
    keys += ('expected_utility_gain_vs_training_prior', 'expected_accuracy_gain_vs_training_prior',
             'expected_full_token_difference_vs_training_prior', 'training_prior_utility_gain_vs_greedy',
             'training_prior_accuracy_gain_vs_greedy', 'training_prior_full_token_difference_vs_greedy',
             'training_prior_utility_gain_vs_stop', 'training_prior_accuracy_gain_vs_stop',
             'training_prior_full_token_difference_vs_stop')

    def group_result(rows):
        if not rows:
            return dict(questions=0)
        by_question = defaultdict(list)
        for row in rows:
            by_question[row['problem_id']].append(row)
        return dict(questions=len(by_question), values={k: (scalar_cluster_ci(
            [np.mean([r[k] for r in rr]) for rr in by_question.values()], seed=87103) if len(by_question) > 1 else
            dict(mean=float(np.mean([r[k] for r in rows])), ci95=None, reason='Only one question; no inferential interval')) for k in keys})

    subgroups = {}
    for name, cuts in registration['subgroup_thresholds'].items():
        rr = [r for r in identities if r['checkpoint'] == name]
        subgroups[name] = {'all': group_result(rr)}
        for key, cut in cuts.items():
            for low in (True, False):
                selected = [r for r in rr if r['reliability'][key] is not None and (r['reliability'][key] <= cut) == low]
                subgroups[name][key + (':low' if low else ':high')] = group_result(selected)
        for action in sorted({r['greedy_action'] for r in rr}):
            subgroups[name]['greedy:' + action] = group_result([r for r in rr if r['greedy_action'] == action])
    def cost_result(rows):
        return dict(records=len(rows), questions=len({r['problem_id'] for r in rows}),
            full_token_wape=float(sum(abs(r['predicted_full'] - r['actual_full']) for r in rows) / sum(r['actual_full'] for r in rows)),
            mean_predicted=float(np.mean([r['predicted_full'] for r in rows])), mean_actual=float(np.mean([r['actual_full'] for r in rows])))
    return dict(status='complete', independent_continuation_draws=4, conditional_prefixes=len(items),
        all_fits_question_clustered=group_result(identities), per_fit_prespecified_subgroups=subgroups,
        expected_cost_prediction=cost_result(expected_cost_rows),
        expected_selected_cost_prediction={k: cost_result([r for r in selected_cost_rows if r['policy'] == k])
            for k in ('greedy', 'reference-c2-mode', 'reference-c2')},
        per_prefix_fit_decomposition=identities,
        limitations=['Shared prefixes condition this reference; four draws do not reveal true action values.',
                     'Finite-reference ranking error is descriptive, not a known ground truth.',
                     'Subgroup intervals are pointwise and exploratory; no parameter selection.',
                     'Three frozen fits share training questions and some head streams; not three base models.'])


def run(raw, output, plan_path):
    raw, output = Path(raw), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Preserve previous analysis')
    plan, adapters, costs, configs = load_plan(plan_path, digest(plan_path))
    registration = json.loads((Path(plan_path).parent / 'ANALYSIS_REGISTRATION.json').read_text())
    top = json.loads((raw / 'manifest.json').read_text())
    amendment_path = Path(plan_path).parent / 'MECHANISM_CONTROL_AMENDMENT.json'
    amendment = json.loads(amendment_path.read_text())
    assert amendment['protocol_sha256'] == digest(plan_path)
    assert amendment['created_utc'] < top['created_utc'] and not amendment['new_outcomes_seen']
    workload_path = Path(plan_path).parent / 'FIXED_WORKLOAD_AMENDMENT.json'
    workload = json.loads(workload_path.read_text())
    assert workload['protocol_sha256'] == digest(plan_path)
    assert workload['created_utc'] < top['created_utc'] and not workload['new_outcomes_seen']
    assert top['protocol_sha256'] == digest(plan_path)
    assert top['status'] == 'complete' and top['independent_reference_complete']
    output.mkdir(parents=True, exist_ok=True)
    all_items, all_rolls, all_records, all_expected = [], [], [], []
    per_budget = {}
    for budget in plan['budget_order']:
        items, rolls, records = audit_budget(raw / f'B{budget}', budget, plan, adapters, costs, configs)
        per_budget[budget] = items
        all_items.extend(items); all_rolls.extend(rolls); all_records.extend(records)
        all_expected.extend(weighted_records(items, rolls, budget))
    reference = reference_analysis(raw / 'reference', plan, per_budget[4000], registration, configs[4000][2])
    ref_rolls = read_jsonl(raw / 'reference' / 'rollouts.jsonl')
    physical = all_rolls + ref_rolls
    sampled, expected = summarize_groups(all_records), summarize_groups(all_expected)
    gates = {}
    for baseline, individual_key in [('greedy', 'vs_same_fit_greedy'), ('original70_greedy', 'vs_original70')]:
        comparison = sampled['contrasts']['reference-c2-mode minus ' + baseline]
        accuracy = comparison['correct_difference']
        tokens = comparison['full_generated_tokens_saving_fraction']
        timing = comparison['fresh_latency_component_sum_s_saving_fraction']
        each_nonnegative = all(r[individual_key]['correct_difference']['mean'] >= -1e-12
                               for r in sampled['individual_fit_primary_contrasts'].values())
        gates[baseline] = dict(all_three_fits_nonnegative_accuracy=each_nonnegative,
            mean_accuracy_gain_at_least_point1pp=accuracy['mean'] >= .001 - 1e-12,
            full_output_saving_at_least_10pct=tokens['mean'] >= .10,
            fresh_component_time_saving_at_least_10pct=timing['mean'] >= .10,
            accuracy_ci_excludes_loss=accuracy['ci95'][0] >= 0.,
            full_output_saving_ci_at_least_10pct=tokens['ci95'][0] >= .10,
            fresh_component_time_saving_ci_at_least_10pct=timing['ci95'][0] >= .10)
        gates[baseline]['development_point_gate_passed'] = all(gates[baseline][k] for k in (
            'all_three_fits_nonnegative_accuracy', 'mean_accuracy_gain_at_least_point1pp',
            'full_output_saving_at_least_10pct', 'fresh_component_time_saving_at_least_10pct'))
    acquisition = dict(prefix_calls=len(all_items), action_forks=len(all_rolls), reference_forks=len(ref_rolls),
        generated_tokens=sum(len(i['state']['reasoning']) for i in all_items) + sum(r['cost']['generated_tokens'] for r in physical),
        input_tokens_submitted=sum(len(i['state']['prompt']) for i in all_items) + sum(r['cost']['input_tokens_submitted'] for r in physical),
        inference_calls=len(all_items) + sum(r['cost']['inference_calls'] for r in physical),
        tool_calls=sum(r['cost']['tool_calls'] for r in physical),
        measured_solver_s=sum(i['state']['prefix_wall_s'] for i in all_items) + sum(r['cost']['solver_s'] for r in physical),
        acquisition_wall_s=top['acquisition_wall_s'], persisted_generation_accounting_complete=True,
        acquisition_wall_excludes_initial_model_loading=True,
        separate_from_policy_deployment_cost=True, invoice_claim=False)
    predicted = [r for r in all_records if 'predicted_selected_full_tokens' in r]
    sampled['single_draw_selected_token_prediction'] = dict(observations=len(predicted),
        full_token_wape=float(sum(abs(r['predicted_selected_full_tokens'] - r['full_generated_tokens']) for r in predicted)
                              / sum(r['full_generated_tokens'] for r in predicted)),
        note='One realized continuation per prefix; shared selected outcomes across policies/fits are correlated. Expected-cost WAPE uses the independent reference.')
    summary = dict(status='complete_audited', created_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=digest(plan_path), analysis_registration_sha256=digest(Path(plan_path).parent / 'ANALYSIS_REGISTRATION.json'),
        prelaunch_mechanism_control_amendment_sha256=digest(amendment_path),
        code_sha256=digest(__file__), pretrained_models=1, independent_questions=48,
        confirmation80_used=False, no_retraining=True, primary_sampled_online=sampled,
        secondary_expected_fresh_forks=expected, independent_reference=reference,
        prelaunch_fixed_workload_amendment_sha256=digest(workload_path),
        secondary_expected_fixed_workload=fixed_workload_comparison(all_records, plan, workload),
        development_point_gates=gates, automatic_confirmation_authorized_by_gates=False,
        acquisition=acquisition, publication_ready=False,
        limitations=plan['limitations'] + [registration['time_limitations'], registration['publication_headline_gate']])
    write_json(output / 'summary.json', summary)
    write_json(output / 'AUDIT.json', dict(status='passed', states=len(all_items), online_forks=len(all_rolls),
        policy_records=len(all_records), independent_reference_forks=len(ref_rolls),
        checks=['Cohort completeness and uniqueness', 'Frozen checkpoint/config hashes', 'All decisions independently recomputed',
                'Durable commit precedes continuation', 'Original grader reapplied', 'Full prefix+action output/input/calls',
                'Fresh execution-component times', 'Four reference draws per feasible action', 'Disjoint online/reference RNG'],
        confirmation_used=False))
    print(json.dumps(dict(output=str(output), status=summary['status'], questions=48, acquisition=acquisition)), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--plan', default='research/stochastic_voc/budget-online-v1/PROTOCOL.json')
    args = parser.parse_args()
    run(args.raw, args.output, args.plan)
