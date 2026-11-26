"""Compare a frozen draft gate with original70 on fresh, paired questions."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import time

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append, deployment_record
from stochastic_voc.verify_draft import available, choose, make_request, output as draft_output, scores
from stochastic_voc.verify_draft_bridge import DESIGN, IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from stochastic_voc.verify_draft_fit import OUTPUT, needs_original
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.pipeline import grade, initialize, read_jsonl
from voc_controller.state import ACTIONS, checkpoint, eligible


JOB = 'verify-draft-online-v2'
ROOT = Path('research/stochastic_voc') / JOB
SLATE = ROOT.with_name('verify-gate-online-v1')
FROZEN = OUTPUT / 'FROZEN.json'
SEEDS = (74009, 74017)
ARMS = ('draft_gate', 'original70_greedy', 'fixed_verify', 'fixed_accept')


def register(job=JOB, root=ROOT, frozen_file=FROZEN, extra_sources=(), arms=ARMS,
             primary='Paired draft gate vs original70 greedy. Accuracy gain at least 0.001.'):
    if root.exists():
        raise FileExistsError(root)
    cohort, exposure = SLATE/'cohort48.jsonl', SLATE/'EXPOSURE_AUDIT.json'
    ids = [r['id'] for r in read_jsonl(cohort)]
    assert len(ids) == len(set(ids)) == 48 and ids == json.loads(exposure.read_text())['ids']
    assert not (SLATE/'REGISTRATION.json').exists(), 'The earlier slate must still be unrun'
    model = json.loads(frozen_file.read_text())
    assert model['original_sha256'] == digest(ORIGINAL)
    root.mkdir()
    config, settings = root/'run.json', root/'controller.json'
    run = json.loads(SOURCE_RUN.read_text())
    run.update(name=job, seeds=list(SEEDS))
    run['data'].update(path=f'../{SLATE.name}/{cohort.name}', limit=None)
    write(config, run)
    write(settings, dict(run_config=config.name, checkpoints=[256], remaining_tokens=4608, step_tokens=512,
                          repeats=1, actions=list(ACTIONS)))
    required = [cohort, exposure, config, settings, DESIGN, frozen_file, ORIGINAL, Path('voc_controller/actions.py'),
        *(Path('stochastic_voc')/f'{m}.py' for m in (
            'verify_gate', 'verify_gate_bridge', 'verify_gate_fit', 'verify_draft', 'verify_draft_bridge',
            'verify_draft_fit', 'verify_draft_online')), *extra_sources]
    path = root/'REGISTRATION.json'
    write(path, dict(job=job, created_utc=utc(), question_ids=ids, seeds=list(SEEDS), arms=list(arms),
        primary=primary,
        target_token_saving=.5, no_confirmation_outcomes=True, completion_rule='All paired states retained',
        baseline_cohort='The prepared but unrun verify-gate-online-v1 slate',
        sha256={str(p): digest(p) for p in required}))
    print(digest(path))


def short_call(backend, question, branch, seed, draft=None):
    start = time.perf_counter()
    request = make_request(backend, question, branch, seed, draft)
    ids, cap, model_seed, reasoning = request
    generated = backend.generate(ids, cap, model_seed, reasoning=reasoning)
    return dict(draft_output(request, generated), wall_s=time.perf_counter()-start, seed=model_seed)


def legacy(backend, adapter, problem, seed, job):
    state = checkpoint(backend, problem, 256, 4608, seed)
    start = time.perf_counter()
    allowed = eligible(state, 512, 4096)
    eligibility_s = time.perf_counter()-start
    start = time.perf_counter()
    action, _, _, _ = adapter.predict(state, allowed)
    choice = dict(action=action, controller_s=time.perf_counter()-start)
    row = grade(execute(backend, state, action, 512, 4096, derived_seed(seed, state.id, job+'-original'), ACTIONS),
                problem)
    if not row['cost']['complete'] or row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold'):
        raise RuntimeError('The paired original action did not complete')
    record = deployment_record(choice, row, state, seed, eligibility_s, 'gsm8k')
    return dict(record, arm='original70_greedy', original_action=action), state, row


def deployment(arm, branch, terminal, draft, fork, original, problem, seed, controller_s):
    fallback = branch == 'ORIGINAL' or (fork is not None and needs_original(draft, fork, terminal))
    parts = [draft] if fork is None else [draft, fork]
    complete = original['cost_complete'] if fallback else True
    if fallback:
        correct, status = original['correct'], original['status']
    else:
        final = parts[-1]['text']
        graded = grade(dict(answer=dict(text=final), status='generated'), problem)
        correct, status = graded['correct'], graded['status']
    return dict(
        arm=arm, action=branch, terminal=terminal, fallback=fallback, problem_id=problem.id,
        policy_seed=seed, prefix_seed=seed, correct=correct, status=status, cost_complete=complete,
        full_generated_tokens=sum(len(p['token_ids']) for p in parts) +
            (original['full_generated_tokens'] if fallback else 0),
        input_tokens_submitted=sum(p['input_tokens'] for p in parts) +
            (original['input_tokens_submitted'] if fallback else 0),
        fresh_latency_component_sum_s=sum(p['wall_s'] for p in parts) + controller_s +
            (original['fresh_latency_component_sum_s'] if fallback else 0.),
        inference_calls=len(parts)+(original['inference_calls'] if fallback else 0),
        controller_s=controller_s+(original['controller_s'] if fallback else 0.),
        tool_calls=int(branch == 'VERIFY')+(original['tool_calls'] if fallback else 0),
        original_fallback_action=original['action'] if fallback else None)


def collect(reg, sha, output, deadline, *, frozen_file=FROZEN, estimate=scores,
            invoke=short_call, setup=nullcontext):
    plan = verify_inputs(reg, sha)
    job = plan['job']
    frozen = json.loads(frozen_file.read_text())
    adapter = FrozenQAdapter(ORIGINAL, expected_sha256=frozen['original_sha256'])
    check_deadline(deadline)
    with setup():
        config, _, problems, backend, root, manifest = initialize(reg.with_name('controller.json'), output, job)
    manifest.update(registration_sha256=sha, started_utc=utc(), completed_states=0, completed_forks=0,
                    errors=0, confirmation_generated=False)
    write(root/'manifest.json', manifest)
    try:
        source = adapter.artifact['collection_manifest']['model']
        assert not backend.fixture_only and backend.metadata['prefix_caching'] is False
        assert all(backend.metadata[key] == source[key] for key in IDENTITY)
        assert sorted(p.id for p in problems) == sorted(plan['question_ids']) and list(config.seeds) == plan['seeds']
        with (root/'episodes.jsonl').open('x') as episodes, (root/'records.jsonl').open('x') as records:
            for problem in problems:
                for seed in config.seeds:
                    check_deadline(deadline)
                    branch_seed = derived_seed(seed, problem.id, job)
                    draft = invoke(backend, problem.question, 'DRAFT', branch_seed)
                    start = time.perf_counter()
                    estimates = estimate(frozen['model'], problem.question, draft)
                    branch = choose(estimates, frozen['recipe'])
                    route_s = time.perf_counter()-start
                    available_branches = available(draft)
                    choices = dict(draft_gate=branch,
                        fixed_verify='VERIFY' if 'VERIFY' in available_branches else 'ORIGINAL',
                        fixed_accept='STOP' if 'STOP' in available_branches else 'ORIGINAL')
                    committed_utc = utc()
                    # Commit using the draft before either the original answer or short branches exist.
                    actions = list(dict.fromkeys(v for v in choices.values() if v in ('VERIFY', 'RESTART')))
                    random.Random(derived_seed(seed, problem.id, job+'-order')).shuffle(actions)
                    forks = {name: invoke(backend, problem.question, name, branch_seed, draft) for name in actions}
                    ref, state, raw = legacy(backend, adapter, problem, seed, job)
                    append(episodes, dict(problem_id=problem.id, prefix_seed=seed, draft=draft, choices=choices,
                        gain_prediction=estimates[0], token_prediction=estimates[1], committed_utc=committed_utc,
                        variants=forks, original_state=state.to_dict(), original_outcome=raw))
                    append(records, ref)
                    for arm, action in choices.items():
                        terminal = frozen['recipe']['terminal'] if arm == 'draft_gate' else 'numeric'
                        row = deployment(arm, action, terminal, draft, forks.get(action), ref,
                                         problem, seed, route_s if arm == 'draft_gate' else 0.)
                        if arm == 'draft_gate':
                            row['predicted_selected_full_tokens'] = estimates[1][action]
                        if row['status'] in ('grading_error', 'unresolved_gold', 'runtime_error'):
                            raise RuntimeError('The paired draft action did not complete')
                        append(records, row)
                    manifest['completed_states'] += 1
                    manifest['completed_forks'] += len(forks)+2
                    write(root/'manifest.json', manifest)
                    print(json.dumps(dict(event='draft_online_state_complete', states=manifest['completed_states'],
                                          forks=manifest['completed_forks'])), flush=True)
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest.update(status='interrupted', errors=1, failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc'] = utc()
        write(root/'manifest.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.register:
        register()
    else:
        collect(args.registration, args.sha256, args.output, args.deadline)
