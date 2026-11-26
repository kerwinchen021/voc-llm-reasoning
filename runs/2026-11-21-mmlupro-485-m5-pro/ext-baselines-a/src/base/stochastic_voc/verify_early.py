"""Earlier native checkpoints with normal, uncompressed numeric finalization."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_draft_bridge import ROOT as PREVIOUS, verify_inputs
from stochastic_voc.verify_gate_bridge import ORIGINAL
from voc_baseline.config import load_config
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation, derived_seed
from voc_controller.pipeline import new_output, read_jsonl
from voc_controller.state import State, verification


JOB = 'verify-early-bridge-v5'
ROOT = Path('research/stochastic_voc')/JOB
PHASES = {'STOP':32,'CONTINUE':128,'VERIFY':128}
SEED = 76367
BATCH = 12


def state_at(backend, state, size):
    ids = state.reasoning[:size]
    text = backend.tokenizer.decode(ids, skip_special_tokens=True)
    return replace(state, reasoning=ids, text=text, finish_reason='length', prefix_s=0., prefix_wall_s=0.)


def final_request(backend, state, seed, claim=None):
    g = Generation(list(state.reasoning),state.text,state.finish_reason,0.)
    prefix = list(state.prompt+state.reasoning)
    if claim is not None:
        feedback = (f"\nArithmetic check: {claim['claim']}; valid={claim['valid']}; "
                    f"left side={claim['computed_left']}. Reconsider this step if needed.\n")
        prefix += backend.encode(feedback)
    return prefix+backend.finalization_suffix(g),4096,seed,False


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    old_path = PREVIOUS/'REGISTRATION.json'
    old = verify_inputs(old_path,digest(old_path))
    ROOT.mkdir()
    runtime = ROOT/'run.json'
    write(runtime,json.loads(old_path.with_name('run.json').read_text()))
    source = Path(old['source'])
    files = [runtime,source,ORIGINAL,*(Path('stochastic_voc')/f'{name}.py' for name in
        ('verify_gate','verify_gate_bridge','verify_draft','verify_draft_bridge','verify_early'))]
    reg = ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),seed=SEED,phases=PHASES,source=str(source),
        questions=old['questions'],model=old['model'],training_only=True,confirmation_generated=False,
        objective='Preserve natural finalization at exact archived 32 and 128 token prefixes. VERIFY adds bounded arithmetic feedback at 128.',
        original_restart='The original independent restart completions supply training targets. Full restart remains feasible.',
        sha256={str(f):digest(f) for f in files}))
    print(digest(reg))


def collect(reg, sha, output, deadline):
    from voc_baseline.vllm_backend import VLLMBackend

    plan = verify_inputs(reg,sha)
    data = read_jsonl(plan['source'])
    assert len(data) == plan['questions'] and plan['phases'] == PHASES
    assert all(len(r['state']['reasoning']) == 256 for r in data)
    config = load_config(reg.with_name('run.json'))
    backend = VLLMBackend(config.model,config.sampling)
    assert not backend.fixture_only and all(backend.metadata[k] == val for k,val in plan['model'].items())
    root = new_output(output)
    info = dict(status='running',started_utc=utc(),registration_sha256=sha,model=backend.metadata,
                completed_states=0,completed_forks=0,errors=0,training_only=True,confirmation_generated=False)
    try:
        with (root/'rollouts.jsonl').open('x') as handle:
            for i in range(0,len(data),BATCH):
                batch = data[i:i+BATCH]
                full = [State.from_dict(r['state']) for r in batch]
                early = [state_at(backend,s,32) for s in full]
                next_states = [state_at(backend,s,128) for s in full]
                outcomes = [{} for _ in batch]
                for action, states in zip(PHASES,(early,next_states,next_states),strict=True):
                    check_deadline(deadline)
                    claim = [verification(s.text) if action=='VERIFY' else None for s in states]
                    active = [j for j in range(len(states)) if action!='VERIFY' or claim[j] is not None]
                    requests = [final_request(backend,states[j],derived_seed(plan['seed'],full[j].id,JOB+'-'+action),
                                              claim[j]) for j in active]
                    predictions = backend.generate_many(requests) if requests else []
                    for j, generation in zip(active,predictions,strict=True):
                        label = grade_answer(generation.text,batch[j]['gold'],batch[j]['grader'])
                        outcomes[j][action] = dict(continuation=asdict(generation),correct=label.correct,
                            prefix_tokens=len(states[j].reasoning),
                            full_tokens=len(states[j].reasoning)+len(generation.token_ids), claim=claim[j])
                    info['completed_forks'] += len(active)
                for state, first, next_state, observed in zip(full,early,next_states,outcomes,strict=True):
                    append(handle,dict(state_id=state.id,early=first.to_dict(),advanced=next_state.to_dict(),
                                       actions=observed))
                info['completed_states'] += len(batch)
                write(root/'manifest.json',info)
                print(json.dumps(dict(event='early_native_batch',states=info['completed_states'])),flush=True)
        info['status'] = 'complete'
    except BaseException as exc:
        info.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        info['finished_utc'] = utc()
        write(root/'manifest.json',info)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    if args.register:
        register()
    else:
        collect(args.registration,args.sha256,args.output,args.deadline)
