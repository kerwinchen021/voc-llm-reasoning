"""Time the frozen lexical/448 policy and Original70 on the same development pilot batches."""
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile
import freeze_abstention_budget as old
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_executable_candidates import retrieve
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_program_expansion_confirm as built
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.verify_budgeted_online import checkpoint,NeedGeneration,ActionReplay
from stochastic_voc.verify_tail_online import JOB
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer,extract_answer
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.state import ACTIONS,eligible


def native(backend,router,pairs):
    states=checkpoint(backend,pairs,256);history={};pending={};records={}
    for (q,seed),state in zip(pairs,states,strict=True):
        assert state.finish_reason!='eos'
        key=q.id;history[key]=[];chosen=router.predict(state,eligible(state,512,4096))[0]
        pending[key]=(state,chosen,derived_seed(seed,state.id,JOB+'-original'))
        records[key]=dict(action=chosen,calls=[[len(state.prompt),len(state.reasoning)]],left=448)
    while pending:
        requests=[]; keys=list(pending)
        for k in keys:
            state,action,seed=pending[k]
            try:execute(ActionReplay(backend,history[k]),state,action,512,4096,seed,ACTIONS)
            except NeedGeneration as ask:requests.append(ask.request)
            else:raise RuntimeError('Unexpected native completion without a pending request')
        bounded=[(p,min(n,records[k]['left']),s,r) for k,(p,n,s,r) in zip(keys,requests,strict=True)]
        draws=backend.generate_many(bounded)
        for k,req,short,draw in zip(keys,requests,bounded,draws,strict=True):
            state=pending[k][0];rec=records[k];prefix,n,_,reasoning=short;ids=draw.token_ids
            rec['calls'].append([len(prefix),len(ids)]);rec['left']-=len(ids);assert rec['left']>=0
            if reasoning and rec['left'] and draw.finish_reason!='eos':
                history[k].append((req,draw));continue
            opts=state.question.rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
            text=draw.text;phase='complete'
            if reasoning and draw.finish_reason=='eos':
                text='';phase='premature_eos'
            elif reasoning or (draw.finish_reason=='length' and n<req[1]):
                boxed=False
                if not reasoning and r'\boxed{' in text and '}' in text.rsplit(r'\boxed{',1)[1]:
                    try:boxed=Fraction(str(extract_answer(text)).replace(',','')) in map(Fraction,opts)
                    except (ValueError,ZeroDivisionError):pass
                if not boxed:
                    ctx=prefix+ids+(backend.finalization_suffix(draw) if reasoning else [])+backend.encode(CUE)
                    z=readout(backend,scorer_for(backend),ctx,[backend.encode(v+'}') for v in opts],opts)
                    text=r'\boxed{'+opts[z['choice']]+'}';rec['calls'].append([z['submitted'],z['generated']])
                    phase='intervention_read' if reasoning else 'answer_read'
                else:phase='boxed'
            rec.update(text=text,phase=phase);del pending[k]
    return records


def setup(p,roster):
    prior=built.program.verified_bank();expanded=built.expanded.bank(True)
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    assert hash_file(old.MATHQA)==old.MATHQA_SHA
    stems=[old.stem(q['question']) for q in roster.values()]
    signature=old.program.source.exposure.signature;gram=old.SOURCE.overlap.trigrams
    blocked=set(map(signature,stems));raw=[i for i in read(p.parent.parent/'FROZEN.json')['program_bank_ids'] if signature(author[i]['Problem']) not in blocked]
    near=old.SOURCE.overlap.nearest({i:gram(s) for i,s in enumerate(stems)},{i:gram(author[i]['Problem']) for i in raw})
    bank,index=old.bank_index(author,[i for i in raw if near[i][1]<.85]);assert len(bank)==3769
    return prior,built.program.retrieval(prior),expanded,built.program.retrieval(expanded),bank,index


def candidate(b,router,pairs,indices,threshold):
    prior,pi,expanded,ei,bank,ix=indices;rows={};later=[]
    for q,s in pairs:
        query=len(b.encode(q.question));v,sim,cons,_=built.program.propose(q.question,prior,pi)
        if not built.reference.accepted(v,sim,cons):
            v,sim,cons,_=built.expanded.ranked_results(q.question,expanded,ei,True)[-1]
            if v is None or sim<built.SIMILARITY or cons<built.CONSENSUS:v=None
        r=dict(calls=[[query,0]],route='trusted');rows[q.id]=r
        if v is not None:
            r['text']=r'\boxed{'+str(v)+'}';r['calls'].append([0,len(b.encode(r['text']))]);continue
        pool,opts=retrieve(q.question,bank,ix,b.encode);r['calls'].append([query,0])
        top=max(pool,key=lambda v:v['similarity'],default=None)
        if top and top['similarity']>=threshold:
            r['text']=r'\boxed{'+opts[top['index']]+'}';r.update(route='retrieval',trace=top['trace'])
            r['calls'].append([0,top['length']+len(b.encode(r['text']))]);continue
        later.append((q,s))
    if later:
        for k,v in native(b,router,later).items():
            charges=rows[k]['calls']+v['calls'];rows[k].update(v,route='native',calls=charges)
    return rows


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';e=mix/'extra-source/expression-adapter';out=e/'live16';out.mkdir(exist_ok=True)
    policy=read(e/'extended/FROZEN.json');assert policy['choice']=='retrieval-448'
    src=read(mix/'REGISTRATION.json');seed_list=[101971,101977]
    order=lambda k:sha256(('expression-live16/'+k).encode()).digest()
    cheap=set(src['cheap']);sample=sorted(sorted(cheap,key=order)[:4]+sorted(set(src['order'])-cheap,key=order)[:12],key=order)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),seeds=seed_list,ids=sample,
        policy=hash_file(e/'extended/FROZEN.json'),gate=hash_file(e/'executable/FROZEN.json'),scope='16 previously exposed development questions selected by hash, four of 95 trusted and 12 of 256 other cases. Two groups of eight. Counterbalance candidate/original at each seed and group. Time from first routing through return; fixed index/model construction separately. Charge frozen CPU token equivalents and model work, including submitted and repeated context. No formal or unexposed items, no pooling pilot with archival replay.'))
    roster={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    tick=perf_counter();_,router,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan)
    indices=setup(p,roster);setup_s=perf_counter()-tick;receipts={};results={}
    for j,s in enumerate(seed_list):
        totals={a:[0,0,0,0.] for a in ('original','candidate')}
        for i in (0,1):
            pairs=[(Problem(k,roster[k]['question'],roster[k]['answer'],roster[k]['grader']),s) for k in sample[8*i:8*i+8]]
            for arm in (('original','candidate') if (i+j)%2 else ('candidate','original')):
                path=out/f'{s}-{i}-{arm}.json'
                if not path.exists():
                    if arm=='original':
                        d=baseline(b,router,v60,pairs);duration=d['seconds'];rows={}
                        for item in d['rows']:
                            raw=item['raw'];text=(raw.get('answer') or {}).get('text','')
                            rows[item['problem_id']]=dict(text=text,calls=[[item['input_tokens_submitted'],item['output_tokens']]],route='original',action=raw['action'],raw=item)
                    else:
                        threshold=read(e/'executable/FROZEN.json')['threshold'];t=perf_counter()
                        rows=candidate(b,router,pairs,indices,threshold);duration=perf_counter()-t
                    for q,_ in pairs:
                        r=rows[q.id];r['correct']=int(grade_answer(r['text'],q.answer,q.grader).correct)
                        if arm=='original':assert r['correct']==int(r['raw']['correct'])
                    atomic(path,dict(registration=reg,rows=rows,seconds=duration,setup_seconds=setup_s))
                d=read(path);assert d['registration']==reg and set(d['rows'])=={q.id for q,_ in pairs}
                receipts[path.name]=hash_file(path);totals[arm][3]+=d['seconds']
                for r in d['rows'].values():
                    totals[arm][0]+=r['correct'];totals[arm][1]+=sum(g for _,g in r['calls']);totals[arm][2]+=sum(g+t for t,g in r['calls'])
                print(path.name,round(d['seconds'],2),flush=True)
        results[str(s)]=totals
    atomic(out/'AUDIT.json',dict(registration=reg,seeds=results,fields=['correct','generated_including_symbolic','total_including_submitted','whole_policy_seconds'],receipts=receipts))
    print(results)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
