"""Collect marginal 384/448-token returns in previously unused historical development families."""
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_archived_prefix_allocation import groups
import audit_archived_math_concordance as archive
from collect_sciq_word_reviews import bind,register
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    p=study_dir(root);legacy=archive.legacy;out=p/'mixed-budget/extra-source';out.mkdir(exist_ok=True)
    old=read(p/'REGISTRATION.json');seeds=old['seeds'];data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    ids=sorted(data);group,_=groups(ids,data);family=dict(zip(ids,group,strict=True))
    banned=old['transfer']+read(p/'mixed-budget/REGISTRATION.json')['order']+read(p.parent/'draft64/REGISTRATION.json')['ids']
    used={family[k] for k in banned};routes=read(legacy.ROOT/'PROGRAM_DECISIONS.json')['programs']
    hard=[];trusted=[]
    for k in sorted(ids,key=lambda k:sha256(('margin-disjoint/'+k).encode()).digest()):
        if family[k] in used:continue
        (trusted if routes[k][0] in ('existing','expanded') else hard).append(k)
        used.add(family[k])
    ntrust=sum(v[0] in ('existing','expanded') for v in routes.values())
    target=round(len(hard)*ntrust/(len(ids)-ntrust));assert len(trusted)>=target
    trusted=trusted[:target];new=hard+trusted;assert not set(new).intersection(banned)
    pre=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),primitive=hash_file(Path(at_cap.__code__.co_filename)),
        exclusion=hash_file(p/'mixed-budget/REGISTRATION.json'),validation=hash_file(p/'mixed-budget/margin/PAIRED.json'),
        comparison=hash_file(p/'REGISTRATION.json'),seeds=seeds,hard=hard,trusted=trusted,
        scope='Additional historical development, not independent: one per remaining archive family after excluding all 351 development, 128 reserved, prior 64 and their near duplicates. Collect two fixed alternative budgets 384 and 448, and full Original70; preserve authentic purchased symbolic and original raw outcomes on trusted questions. Charge query CPU-token equivalent on all routes; expired/unused reads charged by downstream policy. Learn stopping conditions on these families only, freeze before application to existing 351. Actual forward components only, no new end-to-end wall.'))
    refs={};qset=set(new)
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        d=read(f)
        for k,c,o in zip(d['ids'],d['arms']['candidate']['rows'],d['arms']['original70']['rows'],strict=True):
            if k in qset:refs[k,d['seed']]=[o,c]
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);backend,_,_=v60.gate.backend_for(REG,plan)
    def length(t):return len(backend.encode(t))
    times={};totals={};receipts={}
    for s in seeds:
        times[s]=0.;agg={c:np.zeros(3,int) for c in ('384','448','original','full')}
        for start in range(0,len(new),8):
            keys=new[start:start+8];f=out/f'{start//8:02d}-{s}.json'
            if not f.exists():
                tick=perf_counter();rows={}
                for k in keys:
                    o,c=refs[k,s];q=data[k];question=q['question'];query=length(question)
                    problem=Problem(k,question,q['answer'],q['grader'])
                    hit,g=legacy.regrade(o,problem);old_total=g+archive.submitted.inputs(o,question,backend.tokenizer)[1]
                    original=[hit,g,old_total];actions={};calls={}
                    if k in trusted:
                        hit,g=legacy.regrade(c,problem);emit=length(r'\boxed{'+str(c['prediction'])+'}')
                        val=[hit,g+emit,g+archive.submitted.inputs(c,question,backend.tokenizer)[1]+query+emit]
                        for cap in ('384','448','full'):actions[cap]=val
                    else:
                        menu=question.rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                        for cap in (384,448):
                            v=at_cap(backend,o,cap,menu);calls[str(cap)]=v
                            actions[str(cap)]=[int(grade_answer(v['text'],q['answer'],q['grader']).correct),v['gen'],v['total']+query]
                        actions['full']=[original[0],original[1],original[2]+query]
                    actions['original']=original;rows[k]=dict(actions=actions,calls=calls,query=query)
                atomic(f,dict(registration=pre,rows=rows,component_seconds=perf_counter()-tick))
            batch=read(f);assert batch['registration']==pre and set(batch['rows'])==set(keys);receipts[f.name]=hash_file(f)
            times[s]+=batch['component_seconds']
            for row in batch['rows'].values():
                for cap,val in row['actions'].items():agg[cap]+=val
        totals[s]={a:v.tolist() for a,v in agg.items()}
    atomic(out/'SOURCE.json',dict(registration=pre,source_only=True,seeds=seeds,hard=len(hard),trusted=len(trusted),
        totals=totals,component_seconds=times,receipts=receipts))
    print(len(hard),len(trusted),totals)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
