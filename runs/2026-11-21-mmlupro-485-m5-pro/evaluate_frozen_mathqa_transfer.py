"""Freeze the jointly development-selected rule before obtaining reserved readouts."""
from hashlib import sha256
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import portable_voc
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import bind,register
from freeze_margin_stop import report
from measure_executable_candidates import retrieve
from measure_native_budget_split import CUE
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_expression_policy_pilot import setup
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_extension_submitted_tokens import native_input
from voc_baseline.grading import grade_answer


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';e=extra/'expression-adapter';out=e/'reserved-transfer';out.mkdir(exist_ok=True)
    selection=read(e/'prior/action/AUDIT.json');assert selection['joint_development']==[[512,448]]
    ids0=read(p/'REGISTRATION.json')['transfer'];assert len(ids0)==128
    qlist={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    ids=sorted(qlist);grp,_=groups(ids,qlist);family=dict(zip(ids,grp,strict=True))
    route=read(legacy.ROOT/'PROGRAM_DECISIONS.json')['programs'];trust=lambda k:route[k][0] in ('existing','expanded')
    used=read(extra/'REGISTRATION.json');old=set(used['hard']+used['trusted']+read(mix/'REGISTRATION.json')['order']+read(p.parent/'draft64/REGISTRATION.json')['ids'])
    assert not {family[k] for k in old}.intersection(family[k] for k in ids0)
    blocked={family[k] for k in old.union(ids0)};cheap=[];n=sum(map(trust,ids));need=round(len(ids0)*n/(len(ids)-n))
    for k in sorted(ids,key=lambda k:sha256(('reserved-program-mix-v1/'+k).encode()).digest()):
        if trust(k) and family[k] not in blocked:
            cheap.append(k);blocked.add(family[k])
        if len(cheap)==need:break
    selected=ids0+cheap;assert not any(map(trust,ids0)) and len({family[k] for k in selected})==len(selected)
    lex=read(e/'executable/FROZEN.json')['threshold'];seeds=[101971,101977]
    cfg=dict(caps=dict(STOP=512,other=448),neutral_strength=.5,lexical_threshold=lex)
    pre=register(out/'FROZEN.json',dict(code=hash_file(out/'registered_evaluator.py'),policy=cfg,selection=hash_file(e/'prior/action/AUDIT.json'),
        programs=hash_file(legacy.ROOT/'PROGRAM_DECISIONS.json'),source_roster=hash_file(p/'REGISTRATION.json'),hard=ids0,cheap=cheap,requested_cheap=need,seeds=seeds,
        scope='Only joint dev pass among the 16 action assignments, selected using BOTH exposed panels. Freeze before the first new protected readout. 128 reserved unresolved archived wording families; add up to nearest integer proportional number of unseen-in-these-panels, disjoint existing/expanded program families, by salted hash without reference outcomes. Report hard, supplemental and combined separately. Entire 896 archive was exposed historically: diagnostic transfer only. Underrepresented cheap group if shortage, no replacement or mixing. Existing program predictions or verified lexical exit then calibrated native replay. All lookups, actual neutral shared scoring submissions and selected output charged. No end to end wall or independence claim. No formal 105.'))
    print('FROZEN',pre,len(cheap),'of',need,flush=True)
    if '--freeze' in sys.argv:return
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan);_,_,_,_,bank,index=setup(p,qlist)
    wanted=set(selected);refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h;d=read(f)
        for k,o,c in zip(d['ids'],d['arms']['original70']['rows'],d['arms']['candidate']['rows'],strict=True):
            if k in wanted:refs[k,d['seed']]=(o,c)
    receipts={};seconds={};results={};ctx=b.encode(CUE);scorer=scorer_for(b)
    for j,s in enumerate(seeds):
        seconds[s]=0.;metrics=[]
        for off in range(0,len(selected),8):
            keys=selected[off:off+8];path=out/f'{s}-{off//8:02d}.json'
            if not path.exists():
                tick=perf_counter();rows={}
                for k in keys:
                    q=qlist[k];raw,c=refs[k,s];qtext=q['question'];query=len(b.encode(qtext))
                    orig=(raw['raw'].get('answer') or {}).get('text','');gen=raw['output_tokens'];ref=[int(grade_answer(orig,q['answer'],q['grader']).correct),gen,gen+native_input(raw)]
                    assert ref[0]==raw['correct'] and raw['original_state']['question']==qtext
                    record={}
                    if trust(k):
                        assert c['route']==route[k][0] and c['prediction']==r'\boxed{'+str(route[k][1])+'}'
                        text=c['prediction'];g=len(b.encode(text));total=query+g;arm='trusted'
                        record['historical_duplicate_box_equivalent']=len(b.encode(r'\boxed{'+text+'}'))-g
                    else:
                        pool,opts=retrieve(qtext,bank,index,b.encode);top=max(pool,key=lambda y:y['similarity'],default=None)
                        if top and top['similarity']>=lex:
                            arm='retrieval';text=r'\boxed{'+opts[top['index']]+'}';g=len(b.encode(text))+top['length'];total=g+2*query
                            record.update(trace=top)
                        else:
                            arm='native';action=raw['raw']['action'];cap=cfg['caps']['STOP' if action=='STOP' else 'other'];v=at_cap(b,raw,cap,opts);text=v['text'];g=v['gen'];total=v['total']+2*query
                            record.update(action=action,cap=cap,raw=v)
                            if v['read']:
                                seq=[b.encode(value+'}') for value in opts];prior=np.array(scorer(b,ctx,seq));r=v['read'];choice=int(np.argmax(np.array(r['scores'])-cfg['neutral_strength']*prior));text=r'\boxed{'+opts[choice]+'}'
                                diff=len(seq[choice])-r['generated'];bill=len(ctx)+len(seq)*(max(map(len,seq))-1);g+=diff;total+=diff+bill
                                record.update(prior=prior.tolist(),neutral_submitted=bill,choice=choice)
                    new=[int(grade_answer(text,q['answer'],q['grader']).correct),g,total]
                    rows[k]=dict(route=arm,text=text,candidate=new,original=ref,**record)
                atomic(path,dict(frozen=pre,rows=rows,component_seconds=perf_counter()-tick))
            d=read(path);assert set(keys)==set(d['rows']) and d['frozen']==pre
            receipts[path.name]=hash_file(path);seconds[s]+=d['component_seconds']
            metrics.extend([[d['rows'][k]['candidate'],d['rows'][k]['original']] for k in keys])
        results[s]=metrics
    v=np.array(list(results.values()));sub={}
    for name,ix in [('hard',slice(0,len(ids0))),('trusted',slice(len(ids0),None)),('combined',slice(None))]:
        if v[:,ix].shape[1]:sub[name]=report(v[:,ix,0],v[:,ix,1])
    extra_per_seed={s:sum(v.get('historical_duplicate_box_equivalent',0) for n in receipts if n.startswith(str(s)) for v in read(out/n)['rows'].values()) for s in seeds}
    atomic(out/'AUDIT.json',dict(frozen=pre,evaluator=hash_file(Path(__file__)),legacy_extra_output_equivalent=extra_per_seed,n=len(selected),unresolved=len(ids0),supplemental=len(cheap),requested=need,seeds=seeds,scopes=sub,component_seconds=seconds,receipts=receipts,independent=False))
    print(sub['combined'],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
