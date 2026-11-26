"""Evaluate compact native thought, independent RESTART, and conflict-gated VERIFY."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
from statistics import mean

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_budgeted import effect
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_arithmetic_repair import repair
from stochastic_voc.verify_budgeted import BATCH, V7_SOURCES
from stochastic_voc.verify_budgeted_online import checkpoint, original_actions, standard_record
from stochastic_voc.verify_distill import standard_prompt, verify_prompt
from stochastic_voc.verify_distill_online import use_adapter, with_lora_support
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer, numeric_value
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade, initialize, read_jsonl, settings
from voc_controller.state import ACTIONS, State, eligible


JOB = 'verify-native-online-v10'
ROOT = Path('research/stochastic_voc') / JOB
SLATE = ROOT.with_name(JOB + '-slate')
TRAIN_JOB = 'verify-native-train-v10'
TRAIN = Path(f'outputs/stochastic-{TRAIN_JOB}-shared-61324302/retrieved/outputs/stochastic-{TRAIN_JOB}')
TRAIN_EXAMPLES = Path('research/stochastic_voc/verify-distill-train-v9/examples.jsonl')
SEEDS = (83087, 83113)
ARMS = ('conditional_verify', 'original70_greedy', 'adapter_stop', 'restart_only', 'always_verify')
REASON_LIMIT = 224
ANSWER_LIMIT = 80


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    cohort, exposure = SLATE / 'cohort64.jsonl', SLATE / 'EXPOSURE_AUDIT.json'
    prior = SLATE / 'COST_PRIOR.json'
    assert json.loads(prior.read_text())['teacher_examples_sha256'] == digest(TRAIN_EXAMPLES)
    ids = [row['id'] for row in read_jsonl(cohort)]
    assert len(ids) == len(set(ids)) == 64
    assert ids == json.loads(exposure.read_text())['ids']
    assert not set(ids) & {row['problem_id'] for row in read_jsonl(TRAIN_EXAMPLES)}
    for earlier in ('verify-early-online-v5', 'verify-shorter-online-v6',
                    'verify-numeric-online-v8', 'verify-distill-online-v9'):
        registration = ROOT.with_name(earlier) / 'REGISTRATION.json'
        assert not set(ids) & set(json.loads(registration.read_text())['question_ids'])
    metrics = json.loads((TRAIN / 'manifest.json').read_text())
    train_reg = ROOT.with_name(TRAIN_JOB) / 'REGISTRATION.json'
    assert metrics['status'] == 'complete' and metrics['training_only']
    assert metrics['registration_sha256'] == digest(train_reg) and not metrics['confirmation_generated']
    weights = {TRAIN / 'adapter' / file: sha for file, sha in metrics['adapter_sha256'].items()}
    assert all(digest(path) == sha for path, sha in weights.items())
    ROOT.mkdir()
    run, spec = ROOT / 'run.json', ROOT / 'controller.json'
    config = json.loads(SOURCE_RUN.read_text())
    config.update(name=JOB, seeds=list(SEEDS))
    config['data'].update(path=f'../{SLATE.name}/{cohort.name}', limit=None)
    write(run, config)
    write(spec, dict(run_config=run.name, checkpoints=[256], remaining_tokens=4608,
                     step_tokens=512, repeats=1, actions=list(ACTIONS)))
    files = [cohort, exposure, prior, run, spec, ORIGINAL, TRAIN / 'manifest.json', *weights,
             Path('voc_controller/actions.py'),
             *(Path('stochastic_voc') / f'{module}.py' for module in
               (*V7_SOURCES, 'verify_budgeted_online', 'verify_budgeted_fit', 'analyze_verify_early',
                'analyze_verify_budgeted', 'verify_distill', 'verify_distill_online', 'verify_native_online'))]
    reg = ROOT / 'REGISTRATION.json'
    write(reg, dict(job=JOB, created_utc=utc(), question_ids=ids, seeds=list(SEEDS), arms=list(ARMS),
          adapter_location=str(TRAIN / 'adapter'), training_manifest_sha256=digest(TRAIN / 'manifest.json'),
          train_registration_sha256=digest(train_reg), cost_prior=json.loads(prior.read_text()),
          confirmation_generated=False, accuracy_target=.001,
          output_saving_target=.50, reason_limit=REASON_LIMIT, answer_limit=ANSWER_LIMIT,
          primary_policy='First solve and independent RESTART. VERIFY on invalid or different answers '
                         'or an arithmetic error matching the final answer. If review is invalid, '
                         'retain the first valid draft or use original70 when neither draft is valid.',
          sha256={str(path): digest(path) for path in files}))
    print(digest(reg))


def value(result):
    parsed = grade_answer(result['text'], '0', 'numeric_v2')
    if parsed.status != 'ok':
        return None
    candidate = re.sub(r'^(?:\\?[$£€])\s*', '', parsed.prediction.strip())
    return numeric_value(candidate.split('=')[-1])


def render(result):
    return result['thought']['text'].split('</think>', 1)[0].strip() + '\n' + result['text'].strip()


def trigger(first, restart):
    a, b = value(first), value(restart)
    if a is None or b is None:
        return 'invalid'
    if a != b:
        return 'disagreement'
    if repair(render(first)) or repair(render(restart)):
        return 'arithmetic'
    return 'agreement'


def solve(backend, batch, stage, first=None, restarted=None):
    prompts = []
    for i, (problem, seed) in enumerate(batch):
        prompt = standard_prompt(problem.question)
        if stage == 'VERIFY':
            comparison = render(first[i]) + '\n\nIndependent solution:\n' + render(restarted[i])
            prompt = verify_prompt(problem.question, comparison)
        ids = backend.prepare(prompt)
        prompts.append((ids, REASON_LIMIT, derived_seed(seed, problem.id, f'{JOB}-{stage}-think'), True))
    thoughts = backend.generate_many(prompts)
    finish = {}
    for i, ((problem, seed), call, thought) in enumerate(zip(batch, prompts, thoughts, strict=True)):
        if thought.finish_reason != 'eos':
            context = list(call[0]) + list(thought.token_ids) + backend.finalization_suffix(thought)
            finish[i] = (context, ANSWER_LIMIT, derived_seed(seed, problem.id, f'{JOB}-{stage}-answer'), False)
    answers = dict(zip(finish, backend.generate_many(list(finish.values())) if finish else [], strict=True))
    return [dict(thought=asdict(thought), answer=asdict(answers[i]) if i in answers else None,
                 text=answers[i].text if i in answers else '',
                 full_generated_tokens=len(thought.token_ids)+(len(answers[i].token_ids) if i in answers else 0),
                 input_tokens_submitted=len(prompts[i][0])+(len(finish[i][0]) if i in finish else 0))
            for i, thought in enumerate(thoughts)]


def policy(problem, drafts, review, ref, use_review):
    paid = list(drafts)
    picked = next((draft for draft in paid if value(draft) is not None), None)
    action = 'RESTART' if len(paid) == 2 else 'STOP'
    if use_review:
        paid.append(review)
        action = 'VERIFY'
        if value(review) is not None:
            picked = review
    fallback = use_review and picked is None
    correct = ref['correct'] if fallback else bool(
        picked and grade_answer(picked['text'], problem.answer, problem.grader).correct)
    return dict(action=action, correct=correct, original_fallback=fallback,
                full_generated_tokens=sum(r['full_generated_tokens'] for r in paid)
                + (ref['full_generated_tokens'] if fallback else 0),
                input_tokens_submitted=sum(r['input_tokens_submitted'] for r in paid)
                + (ref['input_tokens_submitted'] if fallback else 0))


def scored(problem, first, restart, review, reference, reason):
    two = (first, restart)
    return (policy(problem, two, review, reference, reason != 'agreement'), reference,
            policy(problem, (first,), review, reference, False),
            policy(problem, two, review, reference, False),
            policy(problem, two, review, reference, True))


def collect(reg, sha, out, deadline):
    from vllm.lora.request import LoRARequest

    plan = verify_inputs(reg, sha)
    assert (plan['reason_limit'], plan['answer_limit']) == (REASON_LIMIT, ANSWER_LIMIT)
    with with_lora_support():
        cfg, _, problems, backend, root, manifest = initialize(reg.with_name('controller.json'), out, JOB)
    original = FrozenQAdapter(ORIGINAL, expected_sha256=plan['sha256'][str(ORIGINAL)])
    identity = original.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k] == identity[k] for k in IDENTITY)
    assert {p.id for p in problems} == set(plan['question_ids']) and list(cfg.seeds) == plan['seeds']
    lora = LoRARequest('native-reasoning', 1, str(Path(plan['adapter_location']).resolve()))
    tasks = [(p, seed) for p in problems for seed in cfg.seeds]
    manifest.update(status='running', registration_sha256=sha, started_utc=utc(), completed_states=0,
                    completed_forks=0, errors=0, confirmation_generated=False,
                    timing_scope='Batched acquisition. Full per-arm generated tokens and grading.')
    write(root / 'manifest.json', manifest)
    try:
        with (root / 'episodes.jsonl').open('x') as episodes, (root / 'records.jsonl').open('x') as records:
            for offset in range(0, len(tasks), BATCH):
                check_deadline(deadline)
                batch = tasks[offset:offset+BATCH]
                states = checkpoint(backend, batch, 256)
                specs = {}
                for i, ((problem, seed), state) in enumerate(zip(batch, states, strict=True)):
                    if state.finish_reason == 'eos':
                        raise RuntimeError('Unexpected EOS in original 256-token thinking checkpoint')
                    action = original.predict(state, eligible(state, 512, 4096))[0]
                    specs[i] = (state, action, derived_seed(seed, state.id, JOB + '-original'), problem)
                native = original_actions(backend, specs)
                with use_adapter(backend, lora):
                    first = solve(backend, batch, 'DRAFT')
                    restart = solve(backend, batch, 'RESTART')
                    decisions = [trigger(a, b) for a, b in zip(first, restart, strict=True)]
                    committed = utc()
                    review = solve(backend, batch, 'VERIFY', first, restart)
                for i, (problem, seed) in enumerate(batch):
                    state, raw, reason = states[i], native[i], decisions[i]
                    ref = standard_record(raw, state, 'ORIGINAL')
                    treatment = scored(problem, first[i], restart[i], review[i], ref, reason)
                    append(episodes, dict(problem_id=problem.id, seed=seed, original_state=state.to_dict(),
                                         original=raw, first=first[i], restart=restart[i], review=review[i],
                                         reason=reason, decision_utc=committed))
                    for arm, row in zip(ARMS, treatment, strict=True):
                        append(records, dict(row, arm=arm, problem_id=problem.id, seed=seed))
                    manifest['completed_states'] += 1
                    manifest['completed_forks'] += 4
                write(root / 'manifest.json', manifest)
                print(json.dumps(dict(event='native_verification_eval', states=manifest['completed_states'])), flush=True)
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest.update(status='interrupted', errors=1, failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc'] = utc()
        write(root / 'manifest.json', manifest)


def audit(root, destination):
    reg = ROOT / 'REGISTRATION.json'
    plan = verify_inputs(reg, digest(reg))
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['status'] == 'complete' and not manifest['errors'] and not manifest['fixture_only']
    assert manifest['registration_sha256'] == digest(reg) and not manifest['confirmation_generated']
    config, _ = settings(ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(config.data)[0]}
    adapter = FrozenQAdapter(ORIGINAL, expected_sha256=plan['sha256'][str(ORIGINAL)])
    episodes = read_jsonl(root / 'episodes.jsonl')
    rows = read_jsonl(root / 'records.jsonl')
    keyed = {(row['problem_id'], row['seed'], row['arm']): row for row in rows}
    expected = {(q, seed) for q in plan['question_ids'] for seed in plan['seeds']}
    assert len(episodes) == len(expected) == manifest['completed_states']
    assert {(row['problem_id'], row['seed']) for row in episodes} == expected
    assert len(keyed) == len(rows) == len(expected) * len(ARMS)
    arms = {arm: [] for arm in ARMS}
    changes = {}
    stages = {phase: [] for phase in ('first', 'restart', 'review')}
    priced = {phase: [] for phase in stages}
    prior = plan['cost_prior']['mean_target_tokens']
    for item in episodes:
        pid, seed = item['problem_id'], item['seed']
        problem = bank[pid]
        state, raw = State.from_dict(item['original_state']), item['original']
        assert state.problem_id == pid and state.prefix_seed == seed
        assert raw['state_id'] == state.id and adapter.predict(state, eligible(state, 512, 4096))[0] == raw['action']
        assert raw['cost']['complete'] and grade(dict(raw), problem)['correct'] == raw['correct']
        ref = standard_record(raw, state, 'ORIGINAL')
        first, restart, review = (item[k] for k in stages)
        reason = trigger(first, restart)
        assert reason == item['reason']
        for phase in stages:
            branch = item[phase]
            thought, answer = branch['thought'], branch['answer']
            assert len(thought['token_ids']) <= REASON_LIMIT
            assert (thought['finish_reason'] == 'eos') == (answer is None)
            assert answer is None or len(answer['token_ids']) <= ANSWER_LIMIT
            assert branch['full_generated_tokens'] == len(thought['token_ids']) + (len(answer['token_ids']) if answer else 0)
            assert branch['text'] == (answer['text'] if answer else '')
            stages[phase].append(branch['full_generated_tokens'])
            if phase != 'review' or reason != 'agreement':
                priced[phase].append(branch['full_generated_tokens'])
        treatments = scored(problem, first, restart, review, ref, reason)
        without, with_review = treatments[-2:]
        changes.setdefault(reason, Counter()).update(states=1,
            counterfactual_rescue=int(with_review['correct'] and not without['correct']),
            counterfactual_harm=int(without['correct'] and not with_review['correct']),
            incremental_generated_tokens=with_review['full_generated_tokens']-without['full_generated_tokens'])
        for name, result in zip(ARMS, treatments, strict=True):
            saved = keyed[pid, seed, name]
            assert all(saved[key] == val for key, val in result.items())
            arms[name].append(saved)
    candidate, reference = arms['conditional_verify'], arms['original70_greedy']
    write(destination, dict(status='audited', model=manifest['model']['model_id'], questions=len(bank),
          paired_states=len(expected), primary=effect(candidate, reference), verify_effect_by_signal=changes,
          verification_increment=effect(candidate, arms['restart_only']),
          restart_increment=effect(arms['restart_only'], arms['adapter_stop']),
          per_seed={str(seed): effect([r for r in candidate if r['seed'] == seed],
                                     [r for r in reference if r['seed'] == seed]) for seed in plan['seeds']},
          stage_output_means={name: mean(tokens) for name, tokens in stages.items()}, reserved_used=False,
          teacher_cost_forecast={name: dict(predicted=prior['review' if name=='review' else 'solve'],
              observed=mean(tokens), calls=len(tokens), wape=
              sum(abs(n-prior['review' if name=='review' else 'solve']) for n in tokens) / sum(tokens))
              for name, tokens in priced.items() if tokens and sum(tokens)},
          arms={name: dict(correct=sum(r['correct'] for r in entries),
                           accuracy=mean(r['correct'] for r in entries),
                           output=mean(r['full_generated_tokens'] for r in entries),
                           original_fallbacks=sum(r.get('original_fallback', False) for r in entries),
                           actions=dict(Counter(r['action'] for r in entries)))
                for name, entries in arms.items()},
          hashes={key: digest(root / key) for key in ('manifest.json', 'episodes.jsonl', 'records.jsonl')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.register:
        register()
    elif args.audit:
        audit(args.audit, args.output)
    else:
        collect(args.registration, args.sha256, args.output, args.deadline)
