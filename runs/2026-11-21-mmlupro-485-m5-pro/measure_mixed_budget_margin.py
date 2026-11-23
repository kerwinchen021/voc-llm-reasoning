"""Measure two nearby native stopping budgets on the same registered mixed cohort."""
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer


def run(root):
    parent=study_dir(root);mixed=parent/'mixed-budget';out=mixed/'margin';out.mkdir(exist_ok=True)
    src=read(mixed/'SOURCE.json');qplan=read(parent/'REGISTRATION.json');ids=qplan['training'];seeds=qplan['seeds']
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),primitive=hash_file(Path(at_cap.__code__.co_filename)),
        source=hash_file(mixed/'SOURCE.json'),seeds=seeds,caps=[416,448],
        scope='351 source-development questions, 95 on the fixed historical trusted branch, 256 unresolved. Relative to 384, measure only 32 and 64 more native tokens at the same initial state. Preserve trusted receipts and previous symbolic query costs. Two fixed caps only, report per-seed totals against Original70. New open reads charged entirely, including input. Archived generation and component timing, no new independent outcomes.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in ids}
    refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        for r in read(f)['arms']['original70']['rows']:
            if r['problem_id'] in bank:refs[r['problem_id'],r['seed']]=r
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);backend=None;receipts={};times={};new={}
    for j,s in enumerate(seeds):
        total={str(cap):np.array(src['trusted'][j]) for cap in (416,448)};time=0
        for i in range(0,len(ids),8):
            keys=ids[i:i+8];f=out/f'{i//8:02d}-{s}.json'
            if not f.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                tick=perf_counter();results={}
                for k in keys:
                    q=bank[k];menu=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                    results[k]={'query':len(backend.encode(q['question'])),'actions':{str(c):at_cap(backend,refs[k,s],c,menu) for c in (416,448)}}
                atomic(f,dict(registration=reg,rows=results,elapsed_seconds=perf_counter()-tick))
            d=read(f);assert d['registration']==reg and set(d['rows'])==set(keys)
            receipts[f.name]=hash_file(f);time+=d['elapsed_seconds']
            for k,v in d['rows'].items():
                q=bank[k]
                for c,arm in v['actions'].items():
                    total[c]+=[int(grade_answer(arm['text'],q['answer'],q['grader']).correct),arm['gen'],arm['total']+v['query']]
        times[str(s)]=time
        for c,totals in total.items():new.setdefault(c,[]).append(totals.tolist())
    baseline=np.array(src['reference'])
    passed={c:bool(np.all(np.array(v)[:,0]>baseline[:,0]) and np.all(2*np.array(v)[:,1]<=baseline[:,1]) and
                   np.all(np.array(v)[:,2]<=baseline[:,2])) for c,v in new.items()}
    atomic(out/'SOURCE.json',dict(registration=reg,n=src['n'],seeds=seeds,reference=src['reference'],by_cap=new,
        source_only=True,passes=passed,component_seconds=times,receipts=receipts))
    print(new,passed)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
