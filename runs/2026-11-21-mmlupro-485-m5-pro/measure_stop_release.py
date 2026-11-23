"""Determine whether a brief native STOP answer supports early numerical finalization."""
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import fcntl
import json
import re
import sys

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from fit_consecutive_numeric_reads import load_panel
from freeze_margin_stop import report
from measure_native_budget_split import CUE
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer


CAPS=(96,192,320)
SEEDS=(101971,101977)
LITERAL=re.compile(r'(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?![\w.])')


def mention(text,options):
    offered=list(map(Fraction,options));evidence=[]
    # Only complete literals. A trailing digit in the observed prefix can still grow.
    for m in LITERAL.finditer(text):
        if m.end()==len(text):continue
        try:value=Fraction(m[0].replace(',',''))
        except (ValueError,ZeroDivisionError):continue
        if value in offered:evidence.append((offered.index(value),m.start()))
    if not evidence:return None
    choice,pos=evidence[-1];recent=[a for a,i in evidence if i>=len(text)-180]
    terminal=bool(re.search(r'(?:therefore|thus|hence|answer|result|equals|=)[^\n]{0,36}$',text[max(0,pos-70):pos],re.I))
    return dict(choice=choice,recent=len(text)-pos<=100,repeated=recent.count(choice)>=2,terminal=terminal)


def raw_rows(ids):
    selected=set(ids);ref={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        for row in read(f)['arms']['original70']['rows']:
            k=row['problem_id']
            if k in selected:ref[k,row['seed']]=row
    return ref


def collect(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'stop-release';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),previous=hash_file(e/'reserved-transfer/FROZEN.json'),
        corrected=hash_file(e/'EMISSION_AUDIT.json'),caps=CAPS,seeds=SEEDS,
        scope='Additional source270 then prior development351 only. Other actions and program exits unchanged. For native STOP consider exact original terminal prefixes of 96/192/320 tokens. At natural end return actual; if early boxed return canonical historical handling, otherwise measure five numerical suffixes and subtract half question-free prior. Trigger policies: unconditional; recent offered literal; repeated recent offer; terminal cue; or an extra calibrated read that must confirm the recent literal. No extra probe for untriggered text, assume streaming token observer; rejected confirmation charged full read, neutral, speculative emission and complete native answer resume context; use contiguous original trajectory only as replay. Also test confidence-only probe (high margin accepted). Freeze best on source with target 45% Original generation and <=100% total, ranked by worst-seed accuracy then total accuracy then generation; transfer only after freeze. Archive no-op, per-item costs, corrected/lost retained cases and component wall, no model or weight changes.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan);results={}
    parent=read(e/'EMISSION_AUDIT.json')['panels']
    grid=[(0,'keep')]+[(c,g) for c in CAPS for g in ('always','recent','repeat','terminal','confirm','margin1','margin2')]
    for panel in ('source','transfer'):
        ids,values,scores,opens,_,lengths,correct,ref=load_panel(root,p,panel,bank)
        raw=raw_rows(ids);ex=e/'executable';trace={};prior={}
        for name,h in read(ex/(panel.upper()+'.json'))['receipts'].items():
            f=ex/name;assert hash_file(f)==h;trace.update(read(f)['rows'])
        for name,h in read(e/'prior/AUDIT.json')['panels'][panel]['receipts'].items():
            f=e/'prior'/name;assert hash_file(f)==h;prior.update(read(f)['rows'])
        thr=read(ex/'FROZEN.json')['threshold'];old=values[1].copy();refs={};rows={};wall=[]
        for j,s in enumerate(SEEDS):
            for i,k in enumerate(ids):
                v=raw[k,s];a=3 if v['raw']['action']=='STOP' else 1;old[j,i]=values[a,j,i]
                if opens[a,j,i]:
                    r=prior[k];pick=np.argmax(scores[a,j,i]-.5*np.array(r['score']));before=scores[a,j,i].argmax();diff=lengths[i,pick]-lengths[i,before]
                    old[j,i]+=[correct[i,pick]-correct[i,before],diff,diff+r['submitted']]
                if k in parent[panel]['rows']:old[j,i,1:]-=parent[panel]['rows'][k][1]
            keys=[k for k in ids if k in trace and raw[k,s]['raw']['action']=='STOP' and not any(v['similarity']>=thr for v in trace[k]['candidates'])]
            for start in range(0,len(keys),8):
                chunk=keys[start:start+8];f=out/f'{panel}-{s}-{start//8:03d}.json'
                if not f.exists():
                    tick=perf_counter();batch={}
                    for k in chunk:
                        q=bank[k];v=raw[k,s];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                        state=v['original_state'];prefix=len(state['prompt'])+len(state['reasoning'])+len(v['raw']['finalization_token_ids'])
                        batch[k]={}
                        for cap in CAPS:
                            z=at_cap(b,v,cap,opts);rr=z['read'];g=z['gen'];total=z['total']+2*trace[k]['query'];features=None;over=[0,0];margin=None;pick=None
                            if rr:
                                # This early exit may open even if all late budgets finished naturally.
                                seq=[b.encode(t+'}') for t in opts]
                                if k in prior:bias=prior[k]
                                else:
                                    from mmlupro_blind_fusion_live import scorer_for
                                    ctx=b.encode(CUE);bias=dict(score=list(map(float,scorer_for(b)(b,ctx,seq))),submitted=len(ctx)+len(opts)*(max(map(len,seq))-1))
                                    prior[k]=bias
                                adjusted=np.array(rr['scores'])-.5*np.array(bias['score']);rank=np.argsort(adjusted);pick=int(rank[-1]);margin=float(adjusted[rank[-1]]-adjusted[rank[-2]])
                                diff=len(seq[pick])-rr['generated'];g+=diff;total+=diff+bias['submitted'];text=r'\boxed{'+opts[pick]+'}'
                                tail=b.tokenizer.decode(v['raw']['answer']['token_ids'][:cap],skip_special_tokens=True)
                                features=mention(tail,opts)
                                over=[len(seq[pick]),rr['submitted']+bias['submitted']+len(seq[pick])+prefix+cap]
                            else:text=z['text']
                            hit=int(grade_answer(text,q['answer'],q['grader']).correct)
                            batch[k][str(cap)]=dict(early=[hit,g,total],phase=z['phase'],evidence=features,choice=pick,margin=margin,discarded=over)
                    atomic(f,dict(registration=reg,rows=batch,component_seconds=perf_counter()-tick))
                d=read(f);assert d['registration']==reg and set(d['rows'])==set(chunk);refs[f.name]=hash_file(f);wall.append(d['component_seconds'])
                for k,v in d['rows'].items():rows[j,ids.index(k)]=v
        assert old.sum(axis=1).tolist()==parent[panel]['corrected']['calibrated_action']
        totals=[];best=None;detail={}
        for idx,(cap,gate) in enumerate(grid):
            actual=old.copy();bought=[0,0];released=[0,0];corrected=[0,0];lost=[0,0]
            if cap:
                for (j,i),variants in rows.items():
                    z=variants[str(cap)];ev=z['evidence'] or {};early=z['early']
                    if z['phase'] in ('complete','boxed'):take=True;probe=False
                    else:
                        probe=gate in ('margin1','margin2') or gate=='confirm' and ev.get('recent',False)
                        take=(gate=='always' or gate=='recent' and ev.get('recent') or gate=='repeat' and ev.get('recent') and ev.get('repeated') or gate=='terminal' and ev.get('recent') and ev.get('terminal') or gate=='confirm' and probe and z['choice']==ev.get('choice') or gate=='margin1' and z['margin']>=1 or gate=='margin2' and z['margin']>=2)
                    if take:
                        actual[j,i]=early;released[j]+=int(early[1]<old[j,i,1]);corrected[j]+=int(early[0]>old[j,i,0]);lost[j]+=int(early[0]<old[j,i,0])
                    elif probe:
                        actual[j,i,1:]+=z['discarded'];bought[j]+=1
            t=actual.sum(axis=1);base=ref.sum(axis=1)
            rank=(max(0,(t[:,1]/(.45*base[:,1])).max()-1,(t[:,2]/base[:,2]).max()-1),-min(t[:,0]-base[:,0]),-sum(t[:,0]),sum(t[:,1]))
            if best is None or rank<best[0]:best=(rank,idx)
            totals.append(dict(totals=t.tolist(),released=released,discarded=bought,corrected=corrected,lost=lost,meets=bool(np.all(t[:,0]>base[:,0]) and np.all(2*t[:,1]<=base[:,1]) and np.all(t[:,2]<=base[:,2]))))
            detail[idx]=actual
        if panel=='source':register(out/'FROZEN.json',dict(registration=reg,index=best[1],config=grid[best[1]],source_receipts=refs))
        idx=read(out/'FROZEN.json')['index']
        results[panel]=dict(n=len(ids),stop_by_seed=[sum(j==z for j,_ in rows) for z in range(2)],component_seconds=sum(wall),receipts=refs,grid=totals,selected=report(detail[idx],ref))
        atomic(out/(panel.upper()+'.json'),results[panel]);print(panel,grid[idx],results[panel]['selected']['totals'],flush=True)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),grid=grid,
        panels={k:hash_file(out/(k.upper()+'.json')) for k in results},joint=[cfg for cfg,x,y in zip(grid,results['source']['grid'],results['transfer']['grid'],strict=True) if x['meets'] and y['meets']]))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);collect(root)
