"""Measure alternate independent samples of the frozen short-expression decoder."""
from fractions import Fraction
import fcntl
from pathlib import Path
import sys
from time import perf_counter
import json
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_prefix_calculation import study_dir
from measure_verified_expression_adapter import score
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file,MODEL
from train_verified_expression_adapter import prompt,MAX_OUTPUT
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.inference import derived_seed


def assess(attempts,native,reference,ids,seeds,rule):
    arr=np.asarray([[native[k,s] for k in ids] for s in seeds]);counts=[];draws=[]
    for j,s in enumerate(seeds):
        kept=good=wins=losses=total_draws=0
        for i,k in enumerate(ids):
            if (k,s) not in attempts:continue
            spent=input_bill=0;votes={};decision=None
            for row in attempts[k,s]:
                total_draws+=1;spent+=len(row['tokens']);input_bill+=row['submitted']
                if row['choice'] is not None:
                    c=row['choice'];votes[c]=votes.get(c,0)+1
                    if votes[c]>=(2 if rule=='agreement' else 1):
                        decision=row;break
                if rule=='once':break
            if decision is None:arr[j,i,1:]+=[spent,spent+input_bill];continue
            kept+=1;right=decision['correct'];good+=right;wins+=int(right>arr[j,i,0]);losses+=int(right<arr[j,i,0])
            g=spent+decision['emit'];arr[j,i]=[right,g,g+input_bill+decision['query']]
        counts.append([kept,good,wins,losses]);draws.append(total_draws)
    b=np.asarray(reference);a=arr.sum(axis=1)
    return dict(totals=a.tolist(),adopted_correct_wins_losses=counts,query_counts=draws,
                meets=bool(np.all(a[:,0]>b[:,0]) and np.all(2*a[:,1]<=b[:,1]) and np.all(a[:,2]<=b[:,2])))


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';base=extra/'expression-adapter';out=base/'replicates';out.mkdir(exist_ok=True)
    ref=read(base/'AUDIT.json');ep=read(extra/'REGISTRATION.json');vp=read(mix/'REGISTRATION.json');seeds=ep['seeds']
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),single=hash_file(base/'AUDIT.json'),seeds=seeds,
        scope='Two extra independent derived seeds of the same trained adapter for each outer seed and unresolved question. Compare one attempt, until first exact accepted (limit three), or until two of three give the same offered value. In simulated deployment pay only queries actually needed, all failed generations and submitted inputs included, and emit a single canonical selected value. Access extra development group first and select rule (worst seed gain among <=50% generation, total <=Original70), then apply to the previously exposed 351 group. Fully collect components even when a policy would terminate earlier. Match pilot base/adapted generation on identical ordering and batches. No reserved data.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in set(ep['hard']+vp['order'])}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from mlx_lm.utils import load
    import mlx.core as mx
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan)
    assert hash_file(base/'adapter/adapters.safetensors')==read(base/'TRAINED.json')['adapter']
    b.model,_=load(str(MODEL.parent),adapter_path=str(base/'adapter'));b.model.set_dtype(mx.float16);mx.eval(b.model.parameters())
    def measure(group,keys,seed,draw,i):
        f=out/f'{group}-{draw}-{i//8:02d}-{seed}.json'
        if not f.exists():
            tag='verified-expression' if draw==0 else f'verified-expression-replicate-{draw}'
            tick=perf_counter();req=[]
            for k in keys:
                stem=bank[k]['question'].rsplit(' Answer choices are ',1)[0]
                req.append((prompt(b.tokenizer,stem),MAX_OUTPUT,derived_seed(seed,k,tag),False))
            rows={}
            for k,a,query in zip(keys,b.generate_many(req),req,strict=True):
                q=bank[k];stem,menu=q['question'].rsplit(' Answer choices are ',1);opts=menu.removesuffix('. Give the numerical value.').split(', ')
                c,ground,val=score(a.text,a.finish_reason,stem,opts)
                emit=len(b.encode(r'\boxed{'+opts[c]+'}')) if c is not None else 0
                rows[k]=dict(tokens=a.token_ids,text=a.text,choice=c,value=val,ground=ground,finish=a.finish_reason,emit=emit,submitted=len(query[0]),
                    query=len(b.encode(q['question'])),correct=int(c is not None and Fraction(opts[c])==Fraction(q['answer'])))
            atomic(f,dict(registration=reg,rows=rows,seconds=perf_counter()-tick))
        d=read(f);assert d['registration']==reg and set(d['rows'])==set(keys)
        return f,d
    pilot=read(base/'EVAL_REGISTRATION.json')['pilot'];paired={};receipts={}
    for s in seeds:
        accepted=correct=0
        for off in range(0,len(pilot),8):
            f,d=measure('matched',pilot[off:off+8],s,0,off);receipts[f.name]=hash_file(f)
            accepted+=sum(v['choice'] is not None for v in d['rows'].values());correct+=sum(v['correct'] for v in d['rows'].values())
        paired[s]=[accepted,correct]
    report={}
    for panel,allids,hard in [('source',ep['hard']+ep['trusted'],ep['hard']),('transfer',vp['order'],[k for k in vp['order'] if k not in vp['cheap']])]:
        attempts={};native={}
        if panel=='source':
            for name,h in read(extra/'SOURCE.json')['receipts'].items():
                f=extra/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1]);native.update({(k,s):v['actions']['448'] for k,v in read(f)['rows'].items()})
        else:
            site=root.parents[1]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
            payload=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
            assert payload['receipt']==hash_file(mix/'margin/SOURCE.json')
            for r in payload['items']:
                for s in seeds:native[r['id'],s]=r['seeds'][str(s)]['caps']['448']['value']
        for s in seeds:
            for off in range(0,len(hard),8):
                keys=hard[off:off+8];first=base/panel/'adapted'/f'{off//8:02d}-{s}.json'
                assert hash_file(first)==ref['panels'][panel]['receipts'][first.name]
                for k,v in read(first)['rows'].items():attempts[k,s]=[v]
                for draw in (1,2):
                    f,d=measure(panel,keys,s,draw,off);receipts[f.name]=hash_file(f)
                    for k,v in d['rows'].items():attempts[k,s].append(v)
        baseline=ref['panels'][panel]['original']
        results={rule:assess(attempts,native,baseline,allids,seeds,rule) for rule in ('once','first','agreement')}
        assert results['once']['totals']==ref['panels'][panel]['results']['exact']['totals']
        if panel=='source':
            def rank(v):
                a=np.array(results[v]['totals']);b=np.array(baseline)
                return (max(0,(2*a[:,1]/b[:,1]).max()-1,(a[:,2]/b[:,2]).max()-1),-min(a[:,0]-b[:,0]),-sum(a[:,0]),sum(a[:,1]))
            chosen=min(results,key=rank);frozen=register(out/'POLICY.json',dict(registration=reg,choice=chosen,source=results))
        report[panel]=dict(rules=results,baseline=baseline)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=frozen,choice=chosen,matched_adapted=paired,matched_base=ref['panels']['pilot']['base'],
        source_only=True,receipts=receipts,panels=report))
    print(chosen,paired,{k:v['rules'][chosen]['totals'] for k,v in report.items()})


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
