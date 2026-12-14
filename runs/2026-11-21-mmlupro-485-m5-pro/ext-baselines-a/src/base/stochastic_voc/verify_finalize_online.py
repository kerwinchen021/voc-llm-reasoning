"""Audit compact finalization after authentic frozen thinking, VERIFY, and RESTART."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_budgeted import effect
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_arithmetic_repair import repair
from stochastic_voc.verify_budgeted import BATCH, V7_SOURCES
from stochastic_voc.verify_budgeted_online import checkpoint, original_actions, standard_record
from stochastic_voc.verify_distill_online import use_adapter, valid, with_lora_support
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from stochastic_voc.verify_early import state_at
from stochastic_voc.verify_finalize_distill import JOB as TRAIN_JOB
from stochastic_voc.verify_native_online import value
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation, derived_seed
from voc_controller.pipeline import grade, initialize, read_jsonl, settings
from voc_controller.state import ACTIONS, State, eligible, verification


JOB = 'verify-finalize-online-v12'
ROOT = Path('research/stochastic_voc') / JOB
SLATE = ROOT.with_name(JOB + '-slate')
TRAIN = Path(f'outputs/stochastic-{TRAIN_JOB}-shared-61324302/retrieved/outputs/stochastic-{TRAIN_JOB}')
SEEDS = (85303, 85313)
ARMS = ('focus_verify', 'original70_greedy', 'compact128', 'compact64', 'plain128',
        'always_verify', 'independent_restart')
COMPACT_CAP = 192
FULL_CAP = 4096
REVIEW_CAP = 1024


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    data, exposure = SLATE / 'cohort48.jsonl', SLATE / 'EXPOSURE_AUDIT.json'
    prior_file = SLATE / 'COST_PRIOR.json'
    cost_prior = json.loads(prior_file.read_text())
    ids = [row['id'] for row in read_jsonl(data)]
    assert len(ids) == len(set(ids)) == 48 and ids == json.loads(exposure.read_text())['ids']
    train_reg = ROOT.with_name(TRAIN_JOB) / 'REGISTRATION.json'
    training = verify_inputs(train_reg, digest(train_reg))
    assert cost_prior['training_examples_sha256'] == digest(Path(training['source_rows']))
    assert not set(ids) & {row['problem_id'] for row in read_jsonl(training['source_rows'])}
    manifest = TRAIN / 'manifest.json'
    weights = json.loads(manifest.read_text())
    assert weights['status'] == 'complete' and weights['training_only']
    assert weights['registration_sha256'] == digest(train_reg)
    files = {TRAIN / 'adapter' / filename: sha for filename, sha in weights['adapter_sha256'].items()}
    assert all(digest(p) == sha for p, sha in files.items())
    ROOT.mkdir()
    run, controller = ROOT / 'run.json', ROOT / 'controller.json'
    config = json.loads(SOURCE_RUN.read_text())
    config.update(name=JOB, seeds=list(SEEDS))
    config['data'].update(path=f'../{SLATE.name}/{data.name}', limit=None)
    write(run, config)
    write(controller, dict(run_config=run.name, checkpoints=[256], remaining_tokens=4608,
                           step_tokens=512, repeats=1, actions=list(ACTIONS)))
    modules = (*V7_SOURCES, 'verify_budgeted_online', 'verify_budgeted_fit', 'analyze_verify_early',
               'analyze_verify_budgeted', 'verify_distill', 'verify_distill_online', 'verify_native_online',
               'verify_finalize_distill', 'verify_finalize_online')
    inputs = [data, exposure, prior_file, run, controller, manifest, *files, ORIGINAL, Path('voc_controller/actions.py'),
              *(Path('stochastic_voc') / f'{name}.py' for name in modules)]
    reg = ROOT / 'REGISTRATION.json'
    write(reg, dict(job=JOB, created_utc=utc(), question_ids=ids, seeds=list(SEEDS), arms=list(ARMS),
                    adapter_location=str(TRAIN / 'adapter'), train_registration=digest(train_reg),
                    confirmation_generated=False, accuracy_target=.001, output_saving_target=.50,
                    cost_prior=cost_prior,
                    caps=dict(compact=COMPACT_CAP, normal=FULL_CAP, verify=REVIEW_CAP, restart_thought=64),
                    primary_rule='Frozen native thinking to 128 and compact finalization. VERIFY on invalid, '
                                 'arithmetic inconsistency, explicit uncertainty, or disagreement with an explicit '
                                 'native answer. If the review is invalid, restart independently and charge '
                                 'original greedy if the restart is invalid as well.',
                    sha256={str(p): digest(p) for p in inputs}))
    print(digest(reg))


def signal(state, draft):
    parsed = value(draft)
    if parsed is None:
        return 'malformed'
    if repair(draft['text']) is not None:
        return 'arithmetic'
    known = value(dict(text=state.text))
    if known is not None and known != parsed:
        return 'conflict'
    tokens = draft['text'].lower()
    if any(word in tokens for word in ('depending on', 'another interpretation', 'if instead', 'not sure')):
        return 'uncertainty'
    return 'accept'


def restart_checkpoints(backend, batch):
    prompts = [backend.prepare(p.question + '\nUse a fresh calculation and an independent solution strategy.')
               for p, _ in batch]
    requests = [(ids, 64, derived_seed(seed, p.id, JOB+'-restart-thought'), True)
                for ids, (p, seed) in zip(prompts, batch, strict=True)]
    sampled = backend.generate_many(requests)
    return [State(p.id, p.question, tuple(ids), tuple(g.token_ids), g.text, g.finish_reason, 4608, seed, g.elapsed_s)
            for g, ids, (p, seed) in zip(sampled, prompts, batch, strict=True)]


def finalizations(backend, batch, states, stage, limit, drafted=None):
    requests = {}
    for i, ((problem, seed), state) in enumerate(zip(batch, states, strict=True)):
        if state.finish_reason == 'eos':
            continue
        thought = list(state.reasoning)
        marker = Generation(thought, state.text, state.finish_reason, 0.)
        suffix = backend.finalization_suffix(marker)
        if drafted is not None:
            previously = drafted[i]['text']
            claim = verification(previously)
            check = (f" Checked equation {claim['claim']}, computed left side {claim['computed_left']}."
                     if claim else '')
            feedback = '\nDouble-check the quantities and requested result. Consider this proposed solution:\n'
            note = backend.encode(feedback + previously + '\n' + check + '\nRecompute independently.\n')
            if state.finish_reason == 'think_end':
                thought = thought[:-1]
                suffix = backend.encode('\n</think>\n\n')
            thought += note
        prefix = list(state.prompt) + thought + suffix
        requests[i] = (prefix, limit, derived_seed(seed, problem.id, JOB+'-'+stage), False)
    answers = dict(zip(requests, backend.generate_many(list(requests.values())) if requests else [], strict=True))
    return [dict(generation=asdict(answers[i]) if i in answers else None,
                 text=answers[i].text if i in answers else '',
                 generated_tokens=len(answers[i].token_ids) if i in answers else 0,
                 input_tokens_submitted=len(requests[i][0]) if i in requests else 0)
            for i in range(len(batch))]


def score_episode(problem, reference, early, short, restart_state, main, cheap,
                  normal, review, restarted, decision):
    def score(action, states, outputs, text, fallback=False):
        return dict(action=action, original_fallback=fallback,
                    correct=reference['correct'] if fallback else grade_answer(text, problem.answer, problem.grader).correct,
                    full_generated_tokens=sum(len(s.reasoning) for s in states)
                    + sum(out['generated_tokens'] for out in outputs)
                    + (reference['full_generated_tokens'] if fallback else 0),
                    input_tokens_submitted=sum(len(s.prompt) for s in states)
                    + sum(out['input_tokens_submitted'] for out in outputs)
                    + (reference['input_tokens_submitted'] if fallback else 0))

    direct = score('STOP', (early,), (main,), main['text'])
    if valid(review['text']):
        paid = score('VERIFY', (early,), (main, review), review['text'])
    else:
        paid = score('RESTART', (early, restart_state), (main, review, restarted), restarted['text'],
                     not valid(restarted['text']))
    return (direct if decision == 'accept' else paid, reference, direct,
            score('STOP', (short,), (cheap,), cheap['text']),
            score('STOP', (early,), (normal,), normal['text']), paid,
            score('RESTART', (restart_state,), (restarted,), restarted['text']))


def collect(reg, sha, out, deadline):
    from vllm.lora.request import LoRARequest

    plan = verify_inputs(reg, sha)
    with with_lora_support():
        config, _, bank, backend, root, manifest = initialize(reg.with_name('controller.json'), out, JOB)
    prior = FrozenQAdapter(ORIGINAL, expected_sha256=plan['sha256'][str(ORIGINAL)])
    identity = prior.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k] == identity[k] for k in IDENTITY)
    assert {p.id for p in bank} == set(plan['question_ids']) and list(config.seeds) == plan['seeds']
    assert list(ARMS) == plan['arms']
    adapter = LoRARequest('compact-finalization', 1, str(Path(plan['adapter_location']).resolve()))
    tasks = [(p, seed) for p in bank for seed in config.seeds]
    manifest.update(status='running', registration_sha256=sha, started_utc=utc(), completed_states=0,
                    completed_forks=0, errors=0, confirmation_generated=False,
                    timing_scope='Paired batched acquisition. No serving latency comparison.')
    write(root / 'manifest.json', manifest)
    try:
        with (root / 'episodes.jsonl').open('x') as episodes, (root / 'records.jsonl').open('x') as records:
            for offset in range(0, len(tasks), BATCH):
                check_deadline(deadline)
                batch = tasks[offset:offset+BATCH]
                originals = checkpoint(backend, batch, 256)
                specs = {}
                for i, ((p, seed), state) in enumerate(zip(batch, originals, strict=True)):
                    if state.finish_reason == 'eos':
                        raise RuntimeError('Unexpected EOS in the original checkpoint')
                    action = prior.predict(state, eligible(state, 512, 4096))[0]
                    specs[i] = (state, action, derived_seed(seed, state.id, JOB+'-base'), p)
                references = original_actions(backend, specs)
                early = checkpoint(backend, batch, 128)
                short = [s if len(s.reasoning) <= 64 else state_at(backend, s, 64) for s in early]
                independent = restart_checkpoints(backend, batch)
                with use_adapter(backend, adapter):
                    main = finalizations(backend, batch, early, 'final128', COMPACT_CAP)
                    cheap = finalizations(backend, batch, short, 'final64', COMPACT_CAP)
                    restarted = finalizations(backend, batch, independent, 'restart-final', COMPACT_CAP)
                decisions = [signal(s, d) for s,d in zip(early, main, strict=True)]
                chosen = utc()
                normal = finalizations(backend, batch, early, 'final128', FULL_CAP)
                review = finalizations(backend, batch, early, 'review', REVIEW_CAP, main)
                for i, (problem, seed) in enumerate(batch):
                    ref = standard_record(references[i], originals[i], 'ORIGINAL')
                    branches = (early[i], short[i], independent[i], main[i], cheap[i], normal[i], review[i], restarted[i])
                    options = score_episode(problem, ref, *branches, decisions[i])
                    append(episodes, dict(problem_id=problem.id, seed=seed, original_state=originals[i].to_dict(),
                        original=references[i], early=early[i].to_dict(), short=short[i].to_dict(),
                        independent=independent[i].to_dict(), main=main[i], cheap=cheap[i], normal=normal[i],
                        review=review[i], restart=restarted[i], decision=decisions[i], decision_utc=chosen))
                    for arm, result in zip(ARMS, options, strict=True):
                        append(records, dict(result, arm=arm, problem_id=problem.id, seed=seed))
                    manifest['completed_states'] += 1
                    manifest['completed_forks'] += 6
                write(root / 'manifest.json', manifest)
                print(json.dumps(dict(event='anchored_finalization_eval', states=manifest['completed_states'])), flush=True)
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest.update(status='interrupted', errors=1, failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc'] = utc()
        write(root / 'manifest.json', manifest)


def audit(source, destination):
    reg = ROOT / 'REGISTRATION.json'
    plan = verify_inputs(reg, digest(reg))
    manifest = json.loads((source / 'manifest.json').read_text())
    assert manifest['status']=='complete' and not manifest['errors'] and not manifest['fixture_only']
    assert manifest['registration_sha256']==digest(reg) and not manifest['confirmation_generated']
    config, _ = settings(ROOT/'controller.json')
    bank = {p.id:p for p in load_problems(config.data)[0]}
    prior = FrozenQAdapter(ORIGINAL, expected_sha256=plan['sha256'][str(ORIGINAL)])
    episodes, rows = (read_jsonl(source/f'{name}.jsonl') for name in ('episodes','records'))
    expected = {(q,s) for q in plan['question_ids'] for s in plan['seeds']}
    observed = {(r['problem_id'],r['seed'],r['arm']):r for r in rows}
    assert expected == {(r['problem_id'],r['seed']) for r in episodes}
    assert len(episodes)==len(expected)==manifest['completed_states']
    assert len(rows)==len(observed)==len(expected)*len(ARMS)
    arms, signals = {name:[] for name in ARMS}, {}
    prior_cost = plan['cost_prior']
    estimates = {'compact_final': [], 'triggered_verify': [], 'chosen_complete': []}
    for r in episodes:
        pid, seed = r['problem_id'], r['seed']
        p = bank[pid]
        orig, raw = State.from_dict(r['original_state']), r['original']
        assert orig.problem_id==pid and orig.prefix_seed==seed and raw['state_id']==orig.id
        assert prior.predict(orig,eligible(orig,512,4096))[0]==raw['action']
        assert raw['cost']['complete'] and grade(dict(raw),p)['correct']==raw['correct']
        early, short, independent = (State.from_dict(r[key]) for key in ('early','short','independent'))
        assert len(early.reasoning)<=128 and len(short.reasoning)<=64 and len(independent.reasoning)<=64
        assert short.reasoning==early.reasoning[:64]
        for key, cap in zip(('main','cheap','normal','review','restart'),
                            (COMPACT_CAP,COMPACT_CAP,FULL_CAP,REVIEW_CAP,COMPACT_CAP), strict=True):
            out = r[key]
            g = out['generation']
            assert out['generated_tokens']==(len(g['token_ids']) if g else 0)<=cap
            assert out['text']==(g['text'] if g else '')
        decision = signal(early,r['main'])
        assert decision==r['decision']
        reference=standard_record(raw,orig,'ORIGINAL')
        res=score_episode(p,reference,early,short,independent,
                          *(r[k] for k in ('main','cheap','normal','review','restart')),decision)
        estimates['compact_final'].append((prior_cost['compact_tokens'], r['main']['generated_tokens']))
        planned = len(early.reasoning) + prior_cost['compact_tokens']
        if decision!='accept':
            planned += prior_cost['review_tokens']
            estimates['triggered_verify'].append((prior_cost['review_tokens'], r['review']['generated_tokens']))
        estimates['chosen_complete'].append((planned, res[0]['full_generated_tokens']))
        direct, verified=res[2],res[5]
        signals.setdefault(decision,Counter()).update(states=1,
            rescued=int(not direct['correct'] and verified['correct']),
            harmed=int(direct['correct'] and not verified['correct']),
            extra_tokens=verified['full_generated_tokens']-direct['full_generated_tokens'])
        for name,result in zip(ARMS,res,strict=True):
            saved=observed[pid,seed,name]
            assert all(saved[k]==v for k,v in result.items())
            arms[name].append(saved)
    left,right=arms['focus_verify'],arms['original70_greedy']
    cost_forecast = {}
    for name, scores in estimates.items():
        if scores and (total := sum(v for _,v in scores)):
            cost_forecast[name] = dict(predicted=mean(p for p,_ in scores), observed=total/len(scores),
                                       calls=len(scores), wape=sum(abs(p-v) for p,v in scores)/total)
    write(destination,dict(status='audited',questions=len(bank),paired_states=len(expected),reserved_used=False,
        model=manifest['model']['model_id'],primary=effect(left,right),verification_by_signal=signals,
        cost_forecast=cost_forecast,
        per_seed={str(s):effect([r for r in left if r['seed']==s],[r for r in right if r['seed']==s])
                  for s in plan['seeds']},
        arms={name:dict(correct=sum(r['correct'] for r in arr),accuracy=mean(r['correct'] for r in arr),
                        output=mean(r['full_generated_tokens'] for r in arr),
                        actions=dict(Counter(r['action'] for r in arr))) for name,arr in arms.items()},
        hashes={key:digest(source/key) for key in ('manifest.json','episodes.jsonl','records.jsonl')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    if args.register:
        register()
    elif args.audit:
        audit(args.audit,args.output)
    else:
        collect(args.registration,args.sha256,args.output,args.deadline)
