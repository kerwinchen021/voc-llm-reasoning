"""Independent counterfactual reference sampling under unchanged continuation semantics."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from stochastic_voc.data import digest
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.model import dot
from voc_controller.pipeline import grade, new_output, read_jsonl, write_json
from voc_controller.state import State, features


def reliability(model, state, allowed):
    """Bootstrap-head disagreement is a proxy, not calibrated epistemic uncertainty."""
    x = model.vector(features(state))
    heads = [{a: dot(m[a], x) for a in allowed} for m in model.artifact['members']]
    means = {a: float(np.mean([h[a] for h in heads])) for a in allowed}
    ordered = sorted(allowed, key=lambda a: -means[a])
    greedy = ordered[0]
    if len(ordered) > 1:
        gaps = [h[ordered[0]] - h[ordered[1]] for h in heads]
        margin = means[ordered[0]] - means[ordered[1]]
        gap_std = float(np.std(gaps, ddof=0))
    else:
        margin, gap_std = None, 0.
    return dict(q_margin=margin, top_two_gap_head_std=gap_std,
                head_greedy_disagreement=float(np.mean([max(h, key=h.get) != greedy for h in heads])),
                greedy_action=greedy, predicted_q=means, member_predictions=heads,
                singleton=len(allowed) == 1)


def prepare():
    from stochastic_voc.adapter import FrozenQAdapter
    plan = json.loads(Path('research/stochastic_voc/ONLINE_PROTOCOL-v1.json').read_text())
    adapter = FrozenQAdapter(plan['checkpoint_path'], expected_sha256=plan['checkpoint_sha256'])
    source = Path('artifacts/gain-study-20261109/run/collection100-r4')
    valid = [r for r in read_jsonl(source/'states.jsonl') if r['partition'] == 'validation']
    stats = [reliability(adapter.model, State.from_dict(r['state']), r['eligible']) for r in valid]
    thresholds = {k: float(np.median([r[k] for r in stats if r[k] is not None]))
                  for k in ('q_margin', 'top_two_gap_head_std', 'head_greedy_disagreement')}
    cohort = read_jsonl('research/stochastic_voc/data/online-pilot-v1.jsonl')
    key = lambda row: hashlib.sha256(('independent-reference-v1|' + row['id']).encode()).hexdigest()
    selected = []
    for prefix, count in [('gsm8k:', 16), ('math500:', 8)]:
        selected.extend(r['id'] for r in sorted([r for r in cohort if r['id'].startswith(prefix)], key=key)[:count])
    out = dict(created_utc=datetime.now(timezone.utc).isoformat(),
               stage='P2_independent_reference_pilot', selected_problem_ids=selected,
               prefix_seed=plan['fresh_seed_panel'][0], repeats=4,
               seed_namespace='independent_reference_v1',
               selection_rule='Hash-based question subset; no evaluation outcomes read.',
               collection_policy='Enumerate all feasible actions, then original forced finalization.',
               reference_independent_of=['controller training labels', 'validation labels', 'online scoring continuations'],
               prefix_note='Condition on the exact saved online prefix; prefix is shared, new continuation RNG draws are independent.',
               checkpoint_sha256=plan['checkpoint_sha256'], selection_sha256=plan['selection_sha256'],
               online_protocol_sha256=digest('research/stochastic_voc/ONLINE_PROTOCOL-v1.json'),
               subgroup_threshold_source='Original 30 validation states, computed before fresh online outcomes.',
               subgroup_thresholds=thresholds, subgroup_definition='Low <= validation median; high > validation median. Report singleton states separately.',
               prespecified_subgroups=['dataset', 'q_margin', 'top_two_gap_head_std', 'head_greedy_disagreement', 'greedy_action'],
               statistical_plan='Problem-clustered paired intervals; retain paired actions/repeats. Hierarchical paired-repeat bootstrap sensitivity. Pointwise exploratory intervals, no selection adjustment.',
               mechanism_note='Finite four-repeat reference estimates; empirical max regret is upward biased. Report split-reference best-action evaluation and ranking stability.',
               interpretation='Descriptive mechanism pilot; no causal claim that low reliability necessarily favors stochasticity.',
               no_retraining=True, test_labels_for_policy_selection=False)
    write_json(Path('research/stochastic_voc/REFERENCE_PROTOCOL-v1.json'), out)
    print(json.dumps({'reference_questions': len(selected), 'independent_repeats_per_action': 4, 'thresholds': thresholds}))


def collect(backend, online_dir, plan_path, adapter, problems, config, spec, deadline_epoch):
    plan = json.loads(Path(plan_path).read_text())
    if plan['checkpoint_sha256'] != adapter.sha256:
        raise ValueError('Reference checkpoint mismatch')
    online_dir = Path(online_dir)
    online = json.loads((online_dir/'manifest.json').read_text())
    if online['status'] != 'complete':
        raise ValueError('Reference requires complete original online evaluation')
    if plan['selection_sha256'] != online['selection_sha256']:
        raise ValueError('Reference policy-selection mismatch')
    if plan['online_protocol_sha256'] != digest('research/stochastic_voc/ONLINE_PROTOCOL-v1.json'):
        raise ValueError('Reference online protocol changed')
    items = [r for r in read_jsonl(online_dir/'states.jsonl')
             if r['state']['problem_id'] in plan['selected_problem_ids'] and r['state']['prefix_seed'] == plan['prefix_seed']]
    if len(items) != len(plan['selected_problem_ids']):
        raise ValueError('Missing preselected reference states')
    by_problem = {p.id: p for p in problems}
    dest = new_output(online_dir.parent/'stochastic-reference-v1')
    manifest = dict(stage='independent_counterfactual_reference', status='running', plan=plan,
                    plan_sha256=digest(plan_path), checkpoint_sha256=adapter.sha256,
                    online_manifest_sha256=digest(online_dir/'manifest.json'), model=backend.metadata,
                    completed_states=0, action_rollouts=0, errors=0, no_retraining=True,
                    generated_tokens=0, inference_calls=0, inference_s=0., tool_s=0.)
    start = time.perf_counter()
    write_json(dest/'manifest.json', manifest)
    def append(handle, row):
        handle.write(json.dumps(row, allow_nan=False)+'\n'); handle.flush()
    try:
        with (dest/'states.jsonl').open('x') as states, (dest/'rollouts.jsonl').open('x') as rolls, (dest/'errors.jsonl').open('x') as errors:
            for item in items:
                state = State.from_dict(item['state'])
                independent_seeds = [derived_seed(state.prefix_seed, state.id, plan['seed_namespace']+':'+str(r)) for r in range(plan['repeats'])]
                if len(set(independent_seeds)) != plan['repeats'] or derived_seed(state.prefix_seed, state.id, 'online') in independent_seeds:
                    raise ValueError('Reference seed collision')
                append(states, {**item, 'reliability': reliability(adapter.model, state, item['eligible']),
                                'independent_reference_seeds': independent_seeds})
                for repeat, seed in enumerate(independent_seeds):
                    if deadline_epoch and time.time() > deadline_epoch - 120:
                        raise TimeoutError('Reference deadline reached; preserve partial evidence')
                    order = list(item['eligible'])
                    random.Random(derived_seed(seed, state.id, 'reference_order')).shuffle(order)
                    for action in order:
                        row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                            seed, spec['actions']), by_problem[state.problem_id])
                        row.update(repeat=repeat, fixture_only=False, reference_only=True)
                        append(rolls, row)
                        manifest['action_rollouts'] += 1
                        for k in ('generated_tokens', 'inference_calls', 'inference_s', 'tool_s'):
                            manifest[k] += row['cost'][k]
                        if not row['cost']['complete'] or row['status'] in ('runtime_error','grading_error','unresolved_gold'):
                            manifest['errors'] += 1
                            append(errors, dict(state_id=state.id, repeat=repeat, action=action, status=row['status'], error=row.get('error')))
                manifest['completed_states'] += 1
                manifest['acquisition_wall_s'] = time.perf_counter()-start
                write_json(dest/'manifest.json', manifest)
                print(json.dumps(dict(event='independent_reference_state_complete',states=manifest['completed_states'],
                                      action_rollouts=manifest['action_rollouts'],wall_s=manifest['acquisition_wall_s'])), flush=True)
            manifest['status'] = 'complete' if manifest['errors'] == 0 else 'complete_with_errors'
    except BaseException as exc:
        manifest.update(status='interrupted', failure=type(exc).__name__+': '+str(exc))
        raise
    finally:
        manifest.update(acquisition_wall_s=time.perf_counter()-start, finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(dest/'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    prepare()
