"""Execute checkpoint, continuation and finalization in stable subject order."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from scripts.audit_compare_study import digest,require
from scripts.measure_quality_speed import make_backend,OUTPUT,WARMUP,subjects
from scripts.quality_speed_design import BANK,MODEL,choose
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade,write_json
from voc_controller.state import State


def waves(backend,problems,policy,head):
    start=time.perf_counter()
    prompts=[backend.prepare(p.question) for p in problems]
    checkpoints=backend.generate_many([(t,256,derived_seed(42,p.id,'checkpoint'),True) for t,p in zip(prompts,problems)])
    prefix_s=time.perf_counter()-start
    states=[]
    for p,t,g in zip(problems,prompts,checkpoints):
        require(g.finish_reason in ('length','think_end') and 0<len(g.token_ids)<=256,'Invalid checkpoint')
        states.append(State(p.id,p.question,tuple(t),tuple(g.token_ids),g.text,g.finish_reason,5632,42,g.elapsed_s,prefix_s))
    decision_start=time.perf_counter()
    decisions=[choose(s,policy,head) for s in states]
    decisions_s=time.perf_counter()-decision_start
    seeds=[derived_seed(42,s.id,'rollout:0') for s in states]
    active=[i for i,(budget,_) in enumerate(decisions) if budget]
    prefixes=[list(s.prompt+s.reasoning) for s in states]
    req=[(prefixes[i],decisions[i][0],derived_seed(seeds[i],states[i].id,'continuation'),True) for i in active]
    continuations=dict(zip(active,backend.generate_many(req))) if req else {}
    action_done=time.perf_counter()-start
    final_ids=[i for i in range(len(states)) if i not in continuations or continuations[i].finish_reason!='eos']
    suffix={i:backend.finalization_suffix(continuations.get(i,checkpoints[i])) for i in final_ids}
    final_req=[(prefixes[i]+(continuations[i].token_ids if i in continuations else [])+suffix[i],4096,
                derived_seed(seeds[i],states[i].id,'answer'),False) for i in final_ids]
    finals=dict(zip(final_ids,backend.generate_many(final_req))) if final_req else {}
    wall=time.perf_counter()-start
    output=[]
    for i,(p,s) in enumerate(zip(problems,states)):
        cont,answer=continuations.get(i),finals.get(i)
        length=len(s.reasoning)+(len(cont.token_ids) if cont else 0)+(len(answer.token_ids) if answer else 0)
        row=dict(problem_id=p.id,state=s.to_dict(),state_id=s.id,seed=seeds[i],budget=decisions[i][0],risk=decisions[i][1],
                 continuation=asdict(cont) if cont else None,answer=asdict(answer) if answer else None,
                 suffix=suffix.get(i,[]),status='generated' if answer else 'premature_eos',error=None,
                 full_generated_tokens=length,response_s=wall if answer else action_done)
        output.append(grade(row,p))
    return dict(policy=policy,queries=output,wall_seconds=wall,prefix_s=prefix_s,controller_s=decisions_s,
                continuation_end_s=action_done,grading_excluded=True,order=[p.id for p in problems])


def run(segment):
    mode,indices={'eager-first':('eager',range(4)),'graph-all':('graph',range(8)),'eager-last':('eager',range(4,8))}[segment]
    t=time.perf_counter()
    backend,settings=make_backend(mode);load_s=time.perf_counter()-t
    bank=BANK/'fresh128.jsonl';head=json.loads(MODEL.read_text());reg=json.loads((BANK/'manifest.json').read_text())
    require(not backend.fixture_only and digest(MODEL)==reg['head_sha256'] and digest(bank)==reg['cohort_sha256'],'Study inputs changed')
    problems=subjects(bank)[:64]
    output=OUTPUT/segment;output.mkdir(parents=True,exist_ok=False)
    w=waves(backend,subjects(WARMUP),'Fixed384',head)
    m=dict(mode=mode,segment=segment,indices=list(indices),warmup_s=w['wall_seconds'],load_s=load_s,actual=settings['actual'],
           source=Path('SOURCE_COMMIT').read_text().strip(),bank_sha256=digest(bank),head_sha256=digest(MODEL),status='running')
    write_json(output/'manifest.json',m)
    with (output/'batches.jsonl').open('x') as file:
        for block in indices:
            pols=['Fixed384','QualityVoC'] if mode=='graph' else ['Fixed384']
            for policy in (pols if block%2==0 else list(reversed(pols))):
                require(time.time()<int(os.environ['VOC_DEADLINE_EPOCH'])-140,'Protected stable inference deadline')
                b=waves(backend,problems[block*8:block*8+8],policy,head);b.update(mode=mode,block=block)
                file.write(json.dumps(b)+'\n');file.flush()
                write_json(OUTPUT/'progress.json',dict(segment=segment,block=block,policy=policy,last_batch_seconds=b['wall_seconds']))
    m.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());write_json(output/'manifest.json',m)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('segment',choices=('eager-first','graph-all','eager-last'));run(p.parse_args().segment)
