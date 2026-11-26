"""Fresh sequential execution of preregistered frozen budget-study policies.

Only this orchestration layer is new. Original features, Q inference, checkpoint
generation, action execution, finalization and grading remain unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.cost_prediction import predict_cost
from stochastic_voc.data import digest
from stochastic_voc.mechanism import bootstrap_thompson_distribution
from stochastic_voc.online import append, deployment_record
from stochastic_voc.policies import make_policy
from stochastic_voc.reference import reliability
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.evaluate import preflight
from voc_controller.model import dot
from voc_controller.pipeline import grade, initialize, new_output, read_jsonl, settings, write_json
from voc_controller.state import State, checkpoint, eligible, features


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_plan(path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError('Registered protocol hash mismatch')
    plan = json.loads(Path(path).read_text())
    if plan['outcome_access_before_registration'] or not plan['no_retraining'] or plan['confirmation80_generated']:
        raise ValueError('Invalid frozen development protocol')
    if digest(plan['cohort_path']) != plan['cohort_sha256']:
        raise ValueError('Cohort changed')
    for name, sha in plan['config_hashes'].items():
        if digest(name) != sha:
            raise ValueError('Run settings changed: ' + name)
    adapters, cost_models = {}, {}
    for name, info in plan['checkpoints'].items():
        adapters[name] = FrozenQAdapter(info['path'], expected_sha256=info['sha256'])
        if info.get('cost_model_path'):
            if digest(info['cost_model_path']) != info['cost_model_sha256']:
                raise ValueError('Frozen auxiliary cost head changed')
            cost_models[name] = json.loads(Path(info['cost_model_path']).read_text())
    configs = {}
    for budget in plan['budget_order']:
        config, spec = settings(plan['config_paths'][str(budget)])
        problems, data = load_problems(config.data)
        if config.backend != 'vllm' or config.purpose != 'evaluation':
            raise ValueError('Requires real frozen-runtime evaluation')
        if config.seeds != plan['prefix_seed_panel'] or spec['repeats'] != 1:
            raise ValueError('Registered sampling panel changed')
        if spec['remaining_tokens'] != budget or config.answer_budget != budget - 512:
            raise ValueError('Actual remaining/answer budget mismatch')
        if set(data['ids']) != set(plan['problem_ids']) or len(data['ids']) != plan['question_count']:
            raise ValueError('Cohort membership mismatch')
        for name, info in plan['checkpoints'].items():
            if info['budget'] == budget:
                preflight(adapters[name].model, config, spec, problems)
        configs[budget] = (config, spec, problems, data)
    return plan, adapters, cost_models, configs


def draw_action(probabilities, rng):
    support = [a for a, p in probabilities.items() if p > 0]
    if len(support) == 1:
        return support[0]
    u, cumulative = rng.random(), 0.
    for action, p in probabilities.items():
        cumulative += p
        if u < cumulative:
            return action
    return support[-1]


def choose(recipe, adapter, state, allowed, seed, namespace):
    """Selection accepts causal state and frozen parameters, never gold/outcomes."""
    start = time.perf_counter()
    rng = random.Random(derived_seed(seed, state.id, namespace))
    rng_id = hashlib.sha256(repr(rng.getstate()).encode()).hexdigest()[:24]
    spec = recipe['spec']
    kind = spec['kind']
    q, predictions, greedy = {}, {}, None
    if kind == 'fixed_action':
        action = spec['action'] if spec['action'] in allowed else 'STOP'
        p = {a: float(a == action) for a in allowed}
        diagnostics = dict(fallback_to_stop=spec['action'] not in allowed)
    else:
        greedy, q, predictions, _ = adapter.predict(state, allowed)
        if kind == 'bootstrap_thompson':
            x = adapter.model.vector(features(state))
            heads = [{a: dot(h[a], x) for a in allowed} for h in adapter.artifact['members']]
            p = dict(zip(allowed, (float(v) for v in bootstrap_thompson_distribution(heads, allowed))))
            diagnostics = dict(heads=len(heads), calibrated_posterior=False)
        else:
            selected = make_policy(spec['source_spec'] if kind == 'deterministic_mode' else spec).select_action(
                state, q, allowed, random.Random(0))
            p = selected.probabilities
            diagnostics = selected.diagnostics
            if kind == 'deterministic_mode':
                mode = max(p, key=p.get)
                diagnostics = dict(source_probabilities=p, tie_break='first feasible action')
                p = {a: float(a == mode) for a in allowed}
        if set(p) != set(allowed) or not math.isclose(sum(p.values()), 1., abs_tol=1e-12):
            raise ValueError('Malformed frozen policy distribution')
        action = draw_action(p, rng)
        if kind == 'greedy' and action != greedy:
            raise AssertionError('Original greedy parity failed')
    return dict(action=action, probabilities=p, q_values=q, predictions=predictions,
        original_greedy=greedy, entropy=-sum(v * math.log(v) for v in p.values() if v),
        policy=kind, diagnostics=diagnostics, rng_state_id=rng_id,
        controller_s=time.perf_counter() - start, checkpoint=recipe['checkpoint'],
        fit_seed=recipe['fit_seed'], group=recipe['group'])


def causal_diagnostics(state, allowed, adapters, cost_models, budget, answer_cap, step):
    item = dict(state=state.to_dict(), features=features(state), eligible=allowed)
    result = {}
    for name, model in cost_models.items():
        if name not in adapters:
            continue
        before = time.perf_counter()
        predictions = {a: len(state.reasoning) + min(predict_cost(model, item, a),
                       answer_cap + (step if a != 'STOP' else 0)) for a in allowed}
        result[name] = dict(full_token_prediction=predictions,
            cost_prediction_s=time.perf_counter() - before,
            reliability=reliability(adapters[name].model, state, allowed))
    return result


def check_deadline(deadline):
    if deadline is not None and time.time() > deadline - 120:
        raise TimeoutError('Registered acquisition deadline; retain partial evidence')


def collect_budget(backend, config, spec, problems, data, plan, adapters, cost_models, destination, deadline):
    budget = spec['remaining_tokens']
    destination = new_output(destination)
    recipes = [r for r in plan['recipes'] if r['budget'] == budget]
    selected_adapters = {k: a for k, a in adapters.items() if plan['checkpoints'][k]['budget'] == budget}
    manifest = dict(status='running', budget=budget, created_utc=utc(), run_config=config.to_dict(), settings=spec,
        dataset=data, recipes=recipes, completed_states=0, completed_action_forks=0, errors=0,
        checkpoint_hashes={k: a.sha256 for k, a in selected_adapters.items()}, model=backend.metadata,
        protocol='All choices committed before any action outcome; original sequential execute; every feasible fork charged.')
    start = time.perf_counter()
    write_json(destination / 'manifest.json', manifest)
    try:
        with (destination / 'states.jsonl').open('x') as states, (destination / 'rollouts.jsonl').open('x') as rolls, \
             (destination / 'records.jsonl').open('x') as records, (destination / 'errors.jsonl').open('x') as errors:
            for problem in problems:
                for seed in config.seeds:
                    check_deadline(deadline)
                    try:
                        state = checkpoint(backend, problem, spec['checkpoints'][0], budget, seed)
                    except Exception as exc:
                        append(errors, dict(problem_id=problem.id, prefix_seed=seed, stage='checkpoint', error=str(exc)))
                        manifest['errors'] += 1
                        raise
                    before = time.perf_counter()
                    allowed = eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
                    eligibility_s = time.perf_counter() - before
                    choices = {r['id']: choose(r, adapters.get(r['checkpoint']), state, allowed, seed,
                                              plan['action_sampling_namespace']) for r in recipes}
                    diagnostics = causal_diagnostics(state, allowed, selected_adapters, cost_models,
                                                     budget, config.answer_budget, spec['step_tokens'])
                    action_seed = derived_seed(seed, state.id, plan['continuation_namespace'])
                    order = list(allowed)
                    random.Random(derived_seed(seed, state.id, plan['fork_order_namespace'])).shuffle(order)
                    item = dict(state_id=state.id, state=state.to_dict(), eligible=allowed, choices=choices,
                        eligibility_s=eligibility_s, committed_utc=utc(), diagnostics=diagnostics,
                        online_action_seed=action_seed, fork_order=order)
                    append(states, item)
                    outcomes = {}
                    for action in order:
                        check_deadline(deadline)
                        row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                            action_seed, spec['actions']), problem)
                        row.update(prefix_seed=seed, repeat=0, fixture_only=backend.fixture_only, generated_utc=utc())
                        append(rolls, row)
                        outcomes[action] = row
                        manifest['completed_action_forks'] += 1
                        if not row['cost']['complete'] or row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold'):
                            append(errors, dict(state_id=state.id, action=action, status=row['status'], error=row.get('error')))
                            manifest['errors'] += 1
                    for name, choice in choices.items():
                        record = deployment_record(choice, outcomes[choice['action']], state, seed, eligibility_s, 'gsm8k')
                        record.update(configuration=name, budget=budget,
                            evaluation_kind='fresh_budget_development_frozen_single_decision')
                        if choice['checkpoint'] in diagnostics:
                            record['predicted_selected_full_tokens'] = diagnostics[choice['checkpoint']]['full_token_prediction'][choice['action']]
                        append(records, record)
                    manifest['completed_states'] += 1
                    manifest['acquisition_wall_s'] = time.perf_counter() - start
                    write_json(destination / 'manifest.json', manifest)
                    print(json.dumps(dict(event='online_state_complete', budget=budget,
                        states=manifest['completed_states'], forks=manifest['completed_action_forks'],
                        wall_s=manifest['acquisition_wall_s'])), flush=True)
            manifest['status'] = 'complete' if not manifest['errors'] else 'complete_with_errors'
    except BaseException as exc:
        manifest.update(status='interrupted_or_rejected', failure=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        manifest.update(acquisition_wall_s=time.perf_counter() - start, finished_utc=utc())
        write_json(destination / 'manifest.json', manifest)
    return manifest


def collect_reference(backend, root, plan, config, spec, problems, deadline):
    reference = plan['independent_reference']
    online = root / f"B{reference['budget']}"
    manifest = json.loads((online / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Reference requires complete online acquisition')
    items = [r for r in read_jsonl(online / 'states.jsonl') if
             r['state']['problem_id'] in reference['problem_ids'] and r['state']['prefix_seed'] == reference['prefix_seed']]
    if len(items) != len(reference['problem_ids']):
        raise ValueError('Missing preselected reference prefixes')
    by_problem = {p.id: p for p in problems}
    dest = new_output(root / 'reference')
    manifest = dict(status='running', plan=reference, created_utc=utc(), completed_states=0, action_rollouts=0, errors=0,
                    independent_of_online_continuations=True, shares_conditioning_prefix=True)
    start = time.perf_counter()
    try:
        with (dest / 'states.jsonl').open('x') as states, (dest / 'rollouts.jsonl').open('x') as rolls, \
             (dest / 'errors.jsonl').open('x') as errors:
            for item in items:
                state = State.from_dict(item['state'])
                seeds = [derived_seed(state.prefix_seed, state.id, reference['namespace'] + ':' + str(i))
                         for i in range(reference['repeats'])]
                if len(set(seeds)) != len(seeds) or item['online_action_seed'] in seeds:
                    raise ValueError('Reference RNG collision')
                append(states, {**item, 'independent_reference_seeds': seeds})
                for repeat, seed in enumerate(seeds):
                    order = list(item['eligible'])
                    random.Random(derived_seed(seed, state.id, 'reference_order')).shuffle(order)
                    for action in order:
                        check_deadline(deadline)
                        row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                            seed, spec['actions']), by_problem[state.problem_id])
                        row.update(repeat=repeat, fixture_only=backend.fixture_only, reference_only=True, generated_utc=utc())
                        append(rolls, row)
                        manifest['action_rollouts'] += 1
                        if not row['cost']['complete'] or row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold'):
                            manifest['errors'] += 1
                            append(errors, dict(state_id=state.id, repeat=repeat, action=action, status=row['status'], error=row.get('error')))
                manifest['completed_states'] += 1
                manifest['acquisition_wall_s'] = time.perf_counter() - start
                write_json(dest / 'manifest.json', manifest)
                print(json.dumps(dict(event='independent_reference_state_complete', states=manifest['completed_states'],
                    forks=manifest['action_rollouts'], wall_s=manifest['acquisition_wall_s'])), flush=True)
            manifest['status'] = 'complete' if not manifest['errors'] else 'complete_with_errors'
    except BaseException as exc:
        manifest.update(status='interrupted_or_rejected', failure=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        manifest.update(acquisition_wall_s=time.perf_counter() - start, finished_utc=utc())
        write_json(dest / 'manifest.json', manifest)
    return manifest


def run(plan_path, output, protocol_sha256, deadline_epoch):
    plan, adapters, cost_models, configs = load_plan(plan_path, protocol_sha256)
    first = plan['budget_order'][0]
    check_deadline(deadline_epoch)
    config, spec, problems, backend, root, manifest = initialize(
        plan['config_paths'][str(first)], output, 'budget_online_frozen')
    started = time.perf_counter()
    manifest.update(created_utc=utc(), protocol_sha256=protocol_sha256, protocol=plan, completed_budgets=[],
        independent_reference_complete=False, confirmation_generated=False, no_retraining=True,
        source_files_sha256={str(p): digest(p) for package in ('voc_controller', 'voc_baseline', 'stochastic_voc')
                             for p in sorted(Path(package).rglob('*.py'))})
    try:
        for adapter in adapters.values():
            source = adapter.artifact['collection_manifest']['model']
            for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype', 'versions'):
                if backend.metadata.get(key) != source.get(key):
                    raise ValueError('Original reasoner/runtime identity mismatch: ' + key)
        if backend.metadata.get('prefix_caching') is not False:
            raise ValueError('Sequential fork latency requires original disabled prefix caching')
        for budget in plan['budget_order']:
            config, spec, problems, data = configs[budget]
            result = collect_budget(backend, config, spec, problems, data, plan, adapters, cost_models,
                                    root / f'B{budget}', deadline_epoch)
            if result['status'] != 'complete':
                raise ValueError('Online acquisition has errors; retain all evidence')
            manifest['completed_budgets'].append(budget)
            manifest['acquisition_wall_s'] = time.perf_counter() - started
            write_json(root / 'manifest.json', manifest)
        config, spec, problems, _ = configs[plan['independent_reference']['budget']]
        reference = collect_reference(backend, root, plan, config, spec, problems, deadline_epoch)
        manifest.update(independent_reference_complete=reference['status'] == 'complete',
                        status='complete' if reference['status'] == 'complete' else 'complete_with_errors')
    except BaseException as exc:
        manifest.update(status='interrupted_or_rejected', failure=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        manifest.update(acquisition_wall_s=time.perf_counter() - started, finished_utc=utc())
        write_json(root / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    args = parser.parse_args()
    result = run(args.plan, args.output, args.protocol_sha256, args.deadline_epoch)
    print(json.dumps(dict(event='budget_online_complete', status=result['status'])), flush=True)


if __name__ == '__main__':
    main()
