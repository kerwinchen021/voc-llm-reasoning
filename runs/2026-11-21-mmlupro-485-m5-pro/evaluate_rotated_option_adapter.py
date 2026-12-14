"""Select and bill a rotated direct exit before native reasoning on exposed MathQA."""
from fractions import Fraction
from hashlib import sha256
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
from fit_conservative_stop_budget import apply
from fit_stop_tail_value import dataset, predict
import freeze_abstention_budget as old
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, MODEL_SHA, hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from train_rotated_option_adapter import LETTERS, permutation, prompt


def score_pair(model,tok,key,stem,values,labels):
    orders=[permutation(key,r) for r in (0,2)]
    prompts=[prompt(tok,stem,values,order) for order in orders]
    width=max(map(len,prompts))
    ids=mx.array([p+[tok.pad_token_id]*(width-len(p)) for p in prompts])
    logits=model(ids)[mx.arange(2),mx.array([len(p)-1 for p in prompts])]
    scores=np.array(logits[:,labels].astype(mx.float32))
    aligned=np.zeros((2,5))
    for i,order in enumerate(orders):aligned[i,order]=scores[i]
    best=aligned.argmax(axis=1);consistent=bool(best[0]==best[1])
    mean=aligned.mean(axis=0);value=int(mean.argmax())
    margin=np.min(np.sort(aligned,axis=1)[:,-1]-np.sort(aligned,axis=1)[:,-2])
    prob=np.exp(mean-mean.max());prob/=prob.sum()
    return dict(choice=value,views=best.tolist(),agree=consistent,margin=float(margin),prob=prob.tolist(),
                submitted=2*width,emitted_letters=2,emit=len(tok.encode(r'\boxed{'+values[value]+'}',add_special_tokens=False)))


def collect(out,tag,reg,model,tok,queries,labels):
    all_rows={};files={}
    for i in range(0,len(queries),16):
        batch=queries[i:i+16];path=out/f'{tag}-{i//16:03}.json'
        if not path.exists():
            tick=perf_counter()
            rows={k:score_pair(model,tok,k,stem,opts,labels) for k,stem,opts in batch}
            atomic(path,dict(registration=reg,rows=rows,seconds=perf_counter()-tick))
        data=read(path)
        assert data['registration']==reg and list(data['rows'])==[q[0] for q in batch]
        all_rows.update(data['rows']);files[path.name]=hash_file(path)
    return all_rows,files


def incumbent(root,p,e,bank,panel):
    folder=e/'stop-release/value/conservative';cut=read(folder/'FROZEN.json')
    assert hash_file(folder.parent/'FROZEN.json')==cut['model']
    gate=read(folder.parent/'FROZEN.json')['model']
    boundary=read(e/'executable/FROZEN.json')['threshold']
    if panel=='transfer175':
        rr=read(e/'reserved-transfer/FROZEN.json');ids=rr['hard']+rr['cheap'];states={}
        for name,h in read(folder/'transfer175/AUDIT.json')['receipts'].items():
            f=folder/'transfer175'/name;assert hash_file(f)==h
            s=int(f.stem.split('-')[0])
            for k,row in read(f)['rows'].items():states[k,s]=row
        orig,base=[np.array([[states[k,s][a] for k in ids] for s in rr['seeds']]) for a in ('original','metrics')]
        eligible=[]
        # Native membership comes from the parent's realized route before STOP-tail shortening.
        for name,h in read(e/'reserved-transfer/AUDIT.json')['receipts'].items():
            f=e/'reserved-transfer'/name;assert hash_file(f)==h
            for k,row in read(f)['rows'].items():
                if row['route']=='native':eligible.append(k)
        return ids,base,orig,set(eligible)
    d=dataset(root,p,panel,e,bank);base,_=apply(d,predict(gate,d['x']),cut['cut'])
    eligible=set()
    for name,h in read(e/'executable'/(panel.upper()+'.json'))['receipts'].items():
        f=e/'executable'/name;assert hash_file(f)==h
        for k,row in read(f)['rows'].items():
            if max((v['similarity'] for v in row['candidates']),default=-1)<boundary:eligible.add(k)
    return d['ids'],base,d['ref'],eligible


def policy(ids,base,ref,rows,bank,tok,cut):
    actual=base.copy();changes=[];adopted=[]
    for i,k in enumerate(ids):
        if cut is None or k not in rows:continue
        r=rows[k];question=bank[k]['question']
        overhead=r['submitted']+r['emitted_letters']
        actual[:,i,1]+=r['emitted_letters'];actual[:,i,2]+=overhead
        if r['agree'] and r['margin']>=cut:
            choice=options(question)[r['choice']]
            hit=int(Fraction(choice)==Fraction(bank[k]['answer']))
            gen=r['emitted_letters']+r['emit'];query=len(tok.encode(question,add_special_tokens=False))
            actual[:,i]=[hit,gen,overhead+r['emit']+2*query]
            changes.append((hit-base[:,i,0]).tolist());adopted.append(k)
    return actual,dict(accepted=len(adopted),ids=adopted,wins=np.sum(np.array(changes).reshape(-1,2)>0,axis=0).tolist(),
            losses=np.sum(np.array(changes).reshape(-1,2)<0,axis=0).tolist())


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';a=e/'option-adapter';out=a/'evaluation';out.mkdir(exist_ok=True)
    trained=read(a/'TRAINED.json');assert trained['base']==MODEL_SHA and hash_file(a/'adapter/adapters.safetensors')==trained['adapter']
    data=read(a/'DATA.json');assert hash_file(a/'DATA.json')==trained['data']
    validation=sorted(data['validation'],key=lambda k:sha256(('rotated-pilot/'+k).encode()).digest())[:160]
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),train=hash_file(a/'TRAINED.json'),
        control=hash_file(e/'stop-release/value/conservative/FROZEN.json'),author_validation=validation,seeds=[101971,101977],
        scope='Run identical pairs of different option orders for base and trained decoder on a fixed 160 held author questions. Select greater pooled accuracy then smaller log loss. '
        'On source270 alone pick an agreement + minimum margin cutoff, among no-probe and all 0..100 percentiles in 5-point increments, by 45% original generation and total at most original, worst accuracy gain, total hits, then generated. '
        'Only call after both incumbent program exits fail. Charge every padded submitted token and two selected letters on every attempted exit, even on discarded probes, and canonical boxed emission plus two preceding symbolic queries for accepted exits. '
        'Recompute incumbent per-question metrics and compare original, incumbent, new policy. Evaluate the already exposed 175 only if both source270 and older351 pass both seeds. Pure replay, measured probe time only; no independent data or model-two access.'))
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    labels=[tok.encode(c,add_special_tokens=False)[0] for c in LETTERS]
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    queries=[];gold={}
    for k in validation:
        row=author[int(k)];menu=old.numeric_options(row['options']);gold[k]=list(menu).index(row['correct'].strip().lower())
        queries.append((k,row['Problem'],[v[0] for v in menu.values()]))
    receipts={};holds={}
    def load_weights(which):
        model,_=load(str(MODEL.parent),adapter_path=str(a/'adapter') if which=='adapted' else None)
        model.set_dtype(mx.float16);mx.eval(model.parameters());return model
    for which in ('base','adapted'):
        model=load_weights(which);vals,files=collect(out,'author-'+which,reg,model,tok,queries,labels);receipts.update(files)
        hits=sum(r['choice']==gold[k] for k,r in vals.items())
        agree=[k for k,r in vals.items() if r['agree']]
        holds[which]=dict(n=len(vals),correct=hits,agreement=len(agree),agreement_correct=sum(vals[k]['choice']==gold[k] for k in agree),
            nll=float(np.mean([-np.log(max(1e-30,r['prob'][gold[k]])) for k,r in vals.items()])))
        del model;mx.clear_cache()
    winner=max(holds,key=lambda w:(holds[w]['correct'],-holds[w]['nll']))
    register(out/'AUTHOR_SELECTION.json',dict(registration=reg,winner=winner,author=holds))
    model=load_weights(winner)
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    results={};passes=True
    for panel in ('source','transfer','transfer175'):
        if panel=='transfer175' and not passes:break
        ids,base,ref,eligible=incumbent(root,p,e,bank,panel)
        queries=[(k,bank[k]['question'].rsplit(' Answer choices are ',1)[0],options(bank[k]['question'])) for k in ids if k in eligible]
        vals,files=collect(out,panel,reg,model,tok,queries,labels);receipts.update(files)
        if panel=='source':
            margins=[r['margin'] for r in vals.values() if r['agree']]
            cuts=[None,*sorted(set(np.quantile(margins,np.linspace(0,1,21)).tolist()))] if margins else [None]
            best=None;grid=[];cost=ref.sum(axis=1)
            for cut in cuts:
                v,change=policy(ids,base,ref,vals,bank,tok,cut);total=v.sum(axis=1)
                gain=total[:,0]-cost[:,0]
                key=(max(0,(total[:,1]/(.45*cost[:,1])-1).max(),(total[:,2]/cost[:,2]-1).max()),-gain.min(),-gain.sum(),total[:,1].sum())
                grid.append(dict(cut=cut,totals=total.tolist(),accepted=change['accepted']))
                if best is None or key<best[0]:best=(key,cut)
            register(out/'FROZEN.json',dict(registration=reg,adapter=trained['adapter'],winner=winner,cut=best[1],grid=grid))
        cut=read(out/'FROZEN.json')['cut']
        actual,change=policy(ids,base,ref,vals,bank,tok,cut);res=report(actual,ref);passes=passes and res['meets']
        results[panel]=dict(questions=len(ids),eligible=len(queries),changes=change,prior=base.sum(axis=1).tolist(),result=res)
        print(panel,cut,res['totals'],flush=True)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),seeds=[101971,101977],
        held=holds,winner=winner,panels=results,receipts=receipts,evaluated175='transfer175' in results))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
