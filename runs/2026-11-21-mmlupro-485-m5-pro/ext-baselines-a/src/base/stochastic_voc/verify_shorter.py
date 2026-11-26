"""Registered natural-finalization comparisons at shorter native prefixes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_early import ROOT as PREVIOUS, final_request, state_at, verify_inputs
from voc_baseline.config import load_config
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import new_output, read_jsonl
from voc_controller.state import State


JOB = 'verify-shorter-bridge-v6'
ROOT = Path('research/stochastic_voc') / JOB
CAPS = (0,8,16)
BATCH = 12
SEED = 76819


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    previous = PREVIOUS/'REGISTRATION.json'
    p = verify_inputs(previous,digest(previous))
    ROOT.mkdir()
    run = ROOT/'run.json'
    write(run,json.loads(previous.with_name('run.json').read_text()))
    paths = [run,Path(p['source']),*(Path('stochastic_voc')/f'{m}.py' for m in (
          'verify_gate','verify_gate_bridge','verify_draft','verify_draft_bridge','verify_early','verify_shorter'))]
    reg = ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),caps=list(CAPS),seed=SEED,questions=p['questions'],
        source=p['source'],model=p['model'],training_only=True,confirmation_generated=False,
        objective='Compare 0, 8 and 16 native thinking tokens with normal complete finalization.',
        sha256={str(x):digest(x) for x in paths}))
    print(digest(reg))


def collect(reg,sha,out,deadline):
    from voc_baseline.vllm_backend import VLLMBackend

    p = verify_inputs(reg,sha)
    bank = read_jsonl(p['source'])
    assert len(bank)==p['questions'] and p['caps']==list(CAPS)
    cfg = load_config(reg.with_name('run.json'))
    backend = VLLMBackend(cfg.model,cfg.sampling)
    assert not backend.fixture_only and all(backend.metadata[k]==v for k,v in p['model'].items())
    root = new_output(out)
    manifest = dict(status='running',started_utc=utc(),training_only=True,confirmation_generated=False,
        model=backend.metadata,registration_sha256=sha,completed_states=0,completed_forks=0,errors=0)
    try:
        with (root/'rollouts.jsonl').open('x') as handle:
            for offset in range(0,len(bank),BATCH):
                batch = bank[offset:offset+BATCH]
                full = [State.from_dict(x['state']) for x in batch]
                saved = [{} for _ in batch]
                for cap in CAPS:
                    check_deadline(deadline)
                    states = [state_at(backend,x,cap) for x in full]
                    requests = [final_request(backend,x,derived_seed(p['seed'],old.id,f'{JOB}-{cap}'))
                                for x,old in zip(states,full,strict=True)]
                    finals = backend.generate_many(requests)
                    for state,row,final,result in zip(states,batch,finals,saved,strict=True):
                        grade = grade_answer(final.text,row['gold'],row['grader'])
                        result[str(cap)] = dict(state=state.to_dict(),final=asdict(final),
                            full_tokens=len(state.reasoning)+len(final.token_ids),correct=grade.correct)
                    manifest['completed_forks'] += len(states)
                for state,data in zip(full,saved,strict=True):
                    append(handle,dict(state_id=state.id,scenarios=data))
                manifest['completed_states'] += len(batch)
                write(root/'manifest.json',manifest)
                print(json.dumps(dict(event='shorter_checkpoint_batch',states=manifest['completed_states'])),flush=True)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='interrupted',errors=1,failure=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['finished_utc']=utc()
        write(root/'manifest.json',manifest)


if __name__=='__main__':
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
