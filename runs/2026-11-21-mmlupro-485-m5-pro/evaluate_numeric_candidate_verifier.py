"""Audit order-invariant candidate scores, then price their use before native inference."""
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import mlx.core as mx
from mlx_lm.utils import load
import numpy as np
from transformers import AutoTokenizer
from collect_sciq_word_reviews import register
from evaluate_rotated_option_adapter import incumbent, policy
import freeze_abstention_budget as old
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from train_numeric_candidate_verifier import batch_input, contexts, score


def resolved_choice(prob,menu):
    top=max(prob)
    return min((i for i,p in enumerate(prob) if top-p<=1e-6),key=lambda i:(Fraction(menu[i]),menu[i]))


def measure(model,tok,yn,stem,menu):
    prompts=contexts(tok,stem,menu);tokens,last=batch_input([prompts],tok.pad_token_id)
    z=np.array(score(model,tokens,last,yn))
    prob=np.exp(z-z.max());prob/=prob.sum();best=resolved_choice(prob,menu)
    return dict(choice=best,agree=True,margin=float(np.sort(z)[-1]-np.sort(z)[-2]),prob=prob.tolist(),
                submitted=int(tokens.size),emitted_letters=len(menu),emit=len(tok.encode(r'\boxed{'+menu[best]+'}',add_special_tokens=False)))


def collect(out,reg,name,queries,model,tok,yn,receipts):
    previous=out.parent/'evaluation-attempt1-order-ties'
    earlier=read(previous/'AUDIT.json')
    reuse=name.startswith('pilot-') or (out/'AUTHOR_SELECTION.json').is_file() and read(out/'AUTHOR_SELECTION.json')['winner']==earlier['winner']
    all_rows={}
    for start in range(0,len(queries),16):
        group=queries[start:start+16];path=out/f'{name}-{start//16:03}.json'
        if not path.exists():
            old=previous/path.name
            if reuse and path.name in earlier['receipts']:
                digest=earlier['receipts'][path.name];assert hash_file(old)==digest
                saved=read(old);rows=saved['rows'];seconds=saved['seconds']
                for k,_,menu in group:
                    row=rows[k];row['choice']=resolved_choice(row['prob'],menu)
                    row['emit']=len(tok.encode(r'\boxed{'+menu[row['choice']]+'}',add_special_tokens=False))
            else:
                tick=perf_counter();rows={k:measure(model,tok,yn,text,opts) for k,text,opts in group}
                seconds=perf_counter()-tick;digest=None
            atomic(path,dict(registration=reg,rows=rows,seconds=seconds,reused_measurement_sha256=digest))
        b=read(path);assert b['registration']==reg and list(b['rows'])==[k for k,_,_ in group]
        receipts[path.name]=hash_file(path);all_rows.update(b['rows'])
    return all_rows


def summary(rows,gold):
    return dict(n=len(rows),correct=sum(r['choice']==gold[k] for k,r in rows.items()),
                nll=float(np.mean([-np.log(max(r['prob'][gold[k]],1e-30)) for k,r in rows.items()])))


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';a=e/'option-adapter'
    ver=a/'verifier';out=ver/'evaluation';out.mkdir(exist_ok=True)
    train=read(ver/'TRAINED.json');assert hash_file(ver/'adapter/adapters.safetensors')==train['adapter']
    data=read(a/'DATA.json');pilot=read(a/'evaluation/REGISTRATION.json')['author_validation']
    remaining=sorted(set(data['validation'])-set(pilot),key=int)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),trained=hash_file(ver/'TRAINED.json'),
        archived_scores=hash_file(ver/'evaluation-attempt1-order-ties/AUDIT.json'),ties='Among probabilities within 1e-6 of the largest choose the smallest numerical value, then its literal spelling.',panel=hash_file(a/'evaluation/REGISTRATION.json'),incumbent=hash_file(e/'stop-release/value/conservative/FROZEN.json'),
        scope='Compare new untrained/trained verifier on the same pilot160, choose winner by higher correct then lower NLL. Score winner on all remaining held author questions. Verify reversing options on first 16 held questions. '
        'Source270 chooses among no probe and 21 empirical margin quantiles, aim <=45% generation, submitted+generated <=Original70, then greatest worst-seed gain and sum correct. '
        'All five repeated padded candidate contexts and five emitted verification labels billed even for a rejected probe, plus boxed numeric answer on exit. Source tuning, old351 and gated exposed175; no formal data.'))
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    lookup={};gold={}
    for k in pilot+remaining:
        row=author[int(k)];menu=old.numeric_options(row['options'])
        lookup[k]=(k,row['Problem'],[v[0] for v in menu.values()]);gold[k]=list(menu).index(row['correct'].strip().lower())
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    yn=mx.array([tok.encode(c,add_special_tokens=False)[0] for c in ('Yes','No')])
    def activate(which):
        model,_=load(str(MODEL.parent),adapter_path=str(ver/'adapter') if which=='adapted' else None)
        model.set_dtype(mx.bfloat16);mx.eval(model.parameters());return model
    receipts={};holds={};flip={}
    for which in ('base','adapted'):
        model=activate(which)
        rows=collect(out,reg,'pilot-'+which,[lookup[k] for k in pilot],model,tok,yn,receipts)
        holds[which]=summary(rows,gold);delta=[];flips=0
        for k in pilot[:16]:
            _,stem,menu=lookup[k];v=measure(model,tok,yn,stem,menu[::-1])
            diff=np.max(np.abs(np.array(rows[k]['prob'])-np.array(v['prob'])[::-1]));delta.append(diff)
            flips+=rows[k]['choice']!=len(menu)-1-v['choice']
        assert flips==0 and max(delta)<1e-5
        flip[which]=dict(reversed=16,changed_choice=flips,max_probability_error=float(max(delta)))
        del model;mx.clear_cache()
    winner=max(holds,key=lambda w:(holds[w]['correct'],-holds[w]['nll']))
    register(out/'AUTHOR_SELECTION.json',dict(registration=reg,winner=winner,metrics=holds,order_check=flip))
    model=activate(winner)
    reserve=summary(collect(out,reg,'held-rest',[lookup[k] for k in remaining],model,tok,yn,receipts),gold)
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    result={};passes=True
    for panel in ('source','transfer','transfer175'):
        if panel=='transfer175' and not passes:break
        ids,base,ref,eligible=incumbent(root,p,e,bank,panel)
        queries=[(k,bank[k]['question'].rsplit(' Answer choices are ',1)[0],options(bank[k]['question'])) for k in ids if k in eligible]
        vals=collect(out,reg,panel,queries,model,tok,yn,receipts)
        if panel=='source':
            candidates=[None,*sorted(set(np.quantile([v['margin'] for v in vals.values()],np.linspace(0,1,21)).tolist()))]
            best=None;grid=[];baseline=ref.sum(axis=1)
            for c in candidates:
                actual,info=policy(ids,base,ref,vals,bank,tok,c);z=actual.sum(axis=1);g=z[:,0]-baseline[:,0]
                criterion=(max(0,(z[:,1]/(.45*baseline[:,1])-1).max(),(z[:,2]/baseline[:,2]-1).max()),-g.min(),-g.sum(),z[:,1].sum())
                grid.append(dict(cut=c,accepted=info['accepted'],totals=z.tolist()))
                if best is None or criterion<best[0]:best=(criterion,c)
            register(out/'FROZEN.json',dict(registration=reg,winner=winner,cut=best[1],grid=grid))
        c=read(out/'FROZEN.json')['cut']
        actual,info=policy(ids,base,ref,vals,bank,tok,c);res=report(actual,ref);passes=passes and res['meets']
        result[panel]=dict(n=len(ids),queried=len(vals) if c is not None else 0,changes=info,previous=base.sum(axis=1).tolist(),result=res)
        print(panel,c,res['totals'],flush=True)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),seeds=[101971,101977],winner=winner,
        pilot=holds,order_check=flip,remaining_author=reserve,panels=result,receipts=receipts))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
