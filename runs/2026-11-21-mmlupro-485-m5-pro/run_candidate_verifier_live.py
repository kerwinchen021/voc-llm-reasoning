"""Run the complete frozen verifier policy and Original70 on paired development batches."""
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.generate import BatchGenerator,StopSequences
from mlx_lm.utils import load
import numpy as np
from transformers import AutoTokenizer
import portable_voc
import run_calibrated_transfer_pilot as previous
from audit_mathqa_paid_state_budget import features,state_features
from collect_sciq_word_reviews import bind,register
from evaluate_numeric_candidate_verifier import measure
from fit_stop_tail_value import predict
from freeze_margin_stop import report
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from measure_stop_release import mention
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from run_expression_policy_pilot import setup
from run_resume16_transfer import panels
from stochastic_voc import mathqa_program_expansion_confirm as built
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.verify_budgeted_online import checkpoint,NeedGeneration,ActionReplay
from stochastic_voc.verify_tail_online import JOB
from test_calibrated_science_transfer import actual_menu
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer,extract_answer
from voc_baseline.inference import derived_seed,Generation
from voc_controller.actions import execute
from voc_controller.state import ACTIONS,eligible


def end_at_192(state,tail,opts,gate,cut):
    if r'\boxed{' in tail and '}' in tail.rsplit(r'\boxed{',1)[1]:
        try:
            if Fraction(str(extract_answer(tail)).replace(',','')) in map(Fraction,opts):return True
        except (ValueError,ZeroDivisionError):pass
    witness=mention(tail,opts) or {}
    x=features(state.question,False)+state_features(state.text,'STOP',opts)+state_features(tail,'STOP',opts)
    x += [int(witness.get(k,False)) for k in ('recent','repeated','terminal')]
    y=predict(gate,np.array([x]))[0,0]
    return float(y[0]/max(.03125,y[1]))<=cut


def stop_batches(b,requests,pending,keys,gate,cut):
    monitored=[pending[k][1]=='STOP' and not req[3] and req[1]>192 for k,req in zip(keys,requests,strict=True)]
    if not any(monitored):return b.generate_many(requests),set()
    sampler=b.generate_many.__globals__['sampler'];start=perf_counter()
    gen=BatchGenerator(b.model,completion_batch_size=16,prefill_batch_size=min(8,len(requests)))
    try:
        uids=gen.insert([r[0] for r in requests],max_tokens=[r[1] for r in requests],
            samplers=[sampler(r[2],b.sampling) for r in requests],
            stop_sequences=[StopSequences([[t] for t in list(b.eos_ids)+([b.think_end] if r[3] else [])]) for r in requests])
        index={u:i for i,u in enumerate(uids)};kept={u:[] for u in uids};ends={};removed=set()
        while len(ends)<len(uids):
            responses=gen.next_generated()
            if not responses:raise RuntimeError('Missing sequence from live generation')
            drop=[]
            for r in responses:
                u=r.uid;i=index[u];kept[u].append(r.token)
                if r.finish_reason:
                    why=r.finish_reason
                    if why=='stop':why='think_end' if requests[i][3] and r.token==b.think_end else 'eos'
                    ends[u]=why
                elif monitored[i] and len(kept[u])==192:
                    st=pending[keys[i]][0];tail=b.tokenizer.decode(kept[u],skip_special_tokens=True)
                    if end_at_192(st,tail,options(st.question),gate,cut):
                        drop.append(u);ends[u]='length';removed.add(keys[i])
            if drop:gen.remove(drop)
        mx.synchronize(gen.stream)
    finally:gen.close()
    return [Generation(kept[u],b.tokenizer.decode(kept[u],skip_special_tokens=True),ends[u],perf_counter()-start) for u in uids],removed


def native(backend,router,pairs,gate,cut):
    states=checkpoint(backend,pairs,256);history={};pending={};records={}
    for (q,seed),state in zip(pairs,states,strict=True):
        assert state.finish_reason!='eos'
        key=q.id;history[key]=[];chosen=router.predict(state,eligible(state,512,4096))[0]
        pending[key]=(state,chosen,derived_seed(seed,state.id,JOB+'-original'))
        records[key]=dict(action=chosen,calls=[[len(state.prompt),len(state.reasoning)]],left=(512 if chosen=="STOP" else 448))
    while pending:
        requests=[]; keys=list(pending)
        for k in keys:
            state,action,seed=pending[k]
            try:execute(ActionReplay(backend,history[k]),state,action,512,4096,seed,ACTIONS)
            except NeedGeneration as ask:requests.append(ask.request)
            else:raise RuntimeError('Unexpected native completion without a pending request')
        bounded=[(p,min(n,records[k]['left']),s,r) for k,(p,n,s,r) in zip(keys,requests,strict=True)]
        draws,removed=stop_batches(backend,bounded,pending,keys,gate,cut)
        for k,req,short,draw in zip(keys,requests,bounded,draws,strict=True):
            state=pending[k][0];rec=records[k];prefix,n,_,reasoning=short;ids=draw.token_ids
            if k in removed:
                rec['calls'].append([0,1]);rec['early_stop_lookahead']=1
            rec['calls'].append([len(prefix),len(ids)]);rec['left']-=len(ids);assert rec['left']>=0
            if reasoning and rec['left'] and draw.finish_reason!='eos':
                history[k].append((req,draw));continue
            opts=state.question.rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
            text=draw.text;phase='complete'
            if reasoning and draw.finish_reason=='eos':
                text='';phase='premature_eos'
            elif k in removed or reasoning or (draw.finish_reason=='length' and n<req[1]):
                boxed=False
                if not reasoning and r'\boxed{' in text and '}' in text.rsplit(r'\boxed{',1)[1]:
                    try:boxed=Fraction(str(extract_answer(text)).replace(',','')) in map(Fraction,opts)
                    except (ValueError,ZeroDivisionError):pass
                if not boxed:
                    ctx=prefix+ids+(backend.finalization_suffix(draw) if reasoning else [])+backend.encode(CUE)
                    z=readout(backend,scorer_for(backend),ctx,[backend.encode(v+'}') for v in opts],opts)
                    neutral=backend.encode(CUE)
                    suffixes=[backend.encode(v+'}') for v in opts]
                    bias=np.array(scorer_for(backend)(backend,neutral,suffixes))
                    pick=int(np.argmax(np.array(z['scores'])-.5*bias))
                    text=r'\boxed{'+opts[pick]+'}'
                    rec['calls'].append([z['submitted'],len(suffixes[pick])])
                    rec['calls'].append([len(neutral)+len(opts)*(max(map(len,suffixes))-1),0])
                    rec.update(scores=z['scores'],prior=bias.tolist(),choice=pick)
                    phase='intervention_read' if reasoning else 'answer_read'
                else:phase='boxed'
            rec.update(text=text,phase=phase);del pending[k]
    return records



def run(root,panel_name):
    assert panel_name in ('math16','science')
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter'
    ver=e/'option-adapter/verifier';out=ver/('live-'+panel_name);out.mkdir(exist_ok=True)
    vpath=ver/'evaluation/FROZEN.json';cpath=e/'stop-release/value/conservative/FROZEN.json'
    verify=read(vpath);cfg=read(cpath);gate=read(cpath.parent.parent/'FROZEN.json')['model']
    assert verify['winner']=='adapted' and verify['cut'] is not None and hash_file(cpath.parent.parent/'FROZEN.json')==cfg['model']
    assert read(ver/'evaluation/AUDIT.json')['panels']['transfer175']['result']['meets']
    roster={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    word,router,plan,_=bind(root)
    if panel_name=='math16':
        previous_pilot=e/'reserved-transfer/live16/REGISTRATION.json';rr=read(previous_pilot);sy=rr['seeds']
        groups={f'MathQA-{i:03}-{s}.json':('MathQA',[roster[k] for k in rr['ids'][8*i:8*i+8]]) for i in (0,1) for s in sy}
        source=hash_file(previous_pilot)
    else:
        sy=[103303,103307];old=panels(root,word)
        groups={name:(panel,questions) for name,(panel,questions,*_) in old.items()}
        source={name:data[-1] for name,data in old.items()}
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),verify=hash_file(vpath),stop=hash_file(cpath),adapter=hash_file(ver/'adapter/adapters.safetensors'),
        source=source,seeds=sy,scope='Paired, counterbalanced, gold-masked development only. Physically run entire selected policy including every verifier probe and original in same hardware window. '
        'Native generator physically removes early-stop sequences after the 192nd answer token; count one pipelined lookahead for each manual cancellation. Include all five (or actual number of) BF16 verifier requests even if discarded; original FP16. Warm model and retrieval indices separately.'))
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    tick=perf_counter();b,_,_=v60.gate.backend_for(REG,plan);idx=setup(p,roster)
    model,_=load(str(MODEL.parent),adapter_path=str(ver/'adapter'));model.set_dtype(mx.bfloat16);mx.eval(model.parameters())
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True);yn=mx.array([tok.encode(x,add_special_tokens=False)[0] for x in ('Yes','No')])
    lex=read(e/'executable/FROZEN.json')['threshold'];setup_sec=perf_counter()-tick
    def new_native(b,r,pairs):
        records={};later=[]
        for q,s in pairs:
            stem=q.question.rsplit(' Answer choices are ',1)[0];opts=options(q.question);z=measure(model,tok,yn,stem,opts)
            entry=dict(calls=[[z['submitted'],z['emitted_letters']]],verifier=z);records[q.id]=entry
            if z['margin']>=verify['cut']:
                entry.update(text=r'\boxed{'+opts[z['choice']]+'}',direct=True)
                entry['calls'].append([0,z['emit']])
            else:later.append((q,s))
        if later:
            for k,row in native(b,r,later,gate,cfg['cut']).items():
                records[k].update(row,direct=False,calls=records[k]['calls']+row['calls'])
        return records
    receipts={};ledger={};walls={};counts={}
    for name,(panel,qs) in sorted(groups.items()):
        seed=int(Path(name).stem.split('-')[-1]);i=int(Path(name).stem.split('-')[-2])
        order=('candidate','original') if (i+sy.index(seed))%2==0 else ('original','candidate')
        pairs=[(Problem(q['id'],q['question'],'-987654321',q['grader']),seed) for q in qs];file=out/name
        if not file.exists():
            batch={}
            for arm in order:
                if arm=='original':
                    raw=baseline(b,router,v60,pairs);duration=raw['seconds']
                    rows={v['problem_id']:dict(text=(v['raw'].get('answer') or {}).get('text',''),calls=[[v['input_tokens_submitted'],v['output_tokens']]],original=v) for v in raw['rows']}
                else:
                    tick=perf_counter()
                    with patch.object(previous,'native',new_native),patch.object(built.expanded.measured,'numeric_choices',actual_menu):
                        rows=previous.candidate(b,router,pairs,idx,lex)
                    duration=perf_counter()-tick
                batch[arm]=dict(rows=rows,seconds=duration)
            atomic(file,dict(registration=reg,order=order,arms=batch))
        d=read(file);assert d['registration']==reg and d['order']==list(order)
        receipts[name]=hash_file(file)
        for arm,record in d['arms'].items():
            key=(panel,seed,arm);walls[key]=walls.get(key,0)+record['seconds'];assert set(record['rows'])=={q['id'] for q in qs}
            for q in qs:
                k=q['id'];z=record['rows'][k];g=sum(v for _,v in z['calls']);t=g+sum(v for v,_ in z['calls'])
                if arm=='candidate' and 'verifier' in z:
                    bucket=counts.setdefault((panel,seed),[0,0,0]);bucket[0]+=1;bucket[1]+=int(z['direct']);bucket[2]+=z.get('early_stop_lookahead',0)
                hit=int(grade_answer(z['text'],q['answer'],q['grader']).correct)
                ledger[panel,seed,arm,k]=[hit,g,t]
        print(name,flush=True)
    results={}
    for panel in sorted({v[0] for v in groups.values()}):
        keys=sorted(k for pn,s,arm,k in ledger if pn==panel and s==sy[0] and arm=='original')
        new,orig=[np.array([[ledger[panel,s,arm,k] for k in keys] for s in sy]) for arm in ('candidate','original')]
        results[panel]=dict(n=len(keys),paired=report(new,orig),seconds={arm:[walls[panel,s,arm] for s in sy] for arm in ('original','candidate')},
            probed_adopted_lookahead=[counts.get((panel,s),[0,0,0]) for s in sy])
    atomic(out/'AUDIT.json',dict(registration=reg,seeds=sy,receipts=receipts,setup_seconds=setup_sec,panels=results))
    print({p:v['paired']['totals'] for p,v in results.items()})


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root,sys.argv[2])
