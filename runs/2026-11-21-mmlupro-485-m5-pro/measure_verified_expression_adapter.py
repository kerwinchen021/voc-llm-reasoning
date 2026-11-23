"""Measure the frozen expression action, including rejected attempts, before the native fallback."""
import ast
from fractions import Fraction
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

import portable_voc
import freeze_abstention_budget as prior
from collect_sciq_word_reviews import bind,register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from train_verified_expression_adapter import MAX_OUTPUT,prompt
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.arithmetic_program import evaluate_program
from voc_baseline.inference import derived_seed


def score(text,finish,stem,opts):
    lines=text.strip().splitlines()
    if len(lines)!=1 or finish!='eos':return None,False,None
    line=lines[0].strip()
    result=evaluate_program('answer = '+line)
    if not result['valid']:return None,False,None
    tree=ast.parse(line,mode='eval')
    if not any(isinstance(n,ast.BinOp) for n in ast.walk(tree)):return None,False,None
    val=Fraction(result['answer']);options=list(map(Fraction,opts))
    if val not in options:return None,False,str(val)
    # Signs are represented by unary nodes in the expression tree.
    known={abs(x) for x in prior.program.quantities(stem)}|set(map(Fraction,(0,1,2,3,4,7,10,12,24,60,100,360,1000)))
    actual={abs(Fraction(ast.get_source_segment(line,n))) for n in ast.walk(tree) if isinstance(n,ast.Constant)}
    return options.index(val),actual<=known,str(val)


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';out=extra/'expression-adapter'
    plan=read(extra/'REGISTRATION.json');previous=read(mix/'REGISTRATION.json');seeds=plan['seeds']
    hard=plan['hard'];ids2=previous['order'];trusted2=set(previous['cheap']);hard2=[k for k in ids2 if k not in trusted2]
    pilot=sorted(hard,key=lambda k:sha256(('expression-base/'+k).encode()).digest())[:64]
    pre=register(out/'EVAL_REGISTRATION.json',dict(code=hash_file(Path(__file__)),train=hash_file(out/'REGISTRATION.json'),
        pilot=pilot,seeds=seeds,cap=MAX_OUTPUT,
        scope='Before examining new sampled outputs, fix 270 source and previously exposed 351 transfer, no 128 or formal readouts. Trusted old programs return as before. For remaining states use question-only (no menu) matched nonthinking numerical expression. All adapted outputs, base control on the same 64 source questions and both seeds. Require single complete line at EOS, binary operation, bounded exact execution with unique offered value. Also test a grounded-operand gate. Charge model input and all sampled tokens even if rejected, old symbolic query on every question, canonical selected output if accepted, otherwise full earlier cap448 bill. Pick exact vs grounded on source using per-seed half-generation/total constraint then worst hit gain. Freeze rule before collecting transfer. Report always-native448 and bare Original70, actual component wall separately from replay.'))
    if sys.argv[-1]=='--register':return
    trained=read(out/'TRAINED.json')
    assert hash_file(out/'adapter/adapters.safetensors')==trained['adapter']
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in set(hard+hard2)}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    import mlx.core as mx
    from mlx_lm.utils import load
    _,_,runtime,_=bind(root);b,_,_=v60.gate.backend_for(REG,runtime);base=b.model
    adapted,_=load(str(MODEL.parent),adapter_path=str(out/'adapter'));adapted.set_dtype(mx.float16);mx.eval(adapted.parameters())
    weights={'base':portable_voc.MODEL_SHA,'adapted':trained['adapter']}
    def collect(panel,group,arm):
        output={};times={};receipts={};folder=out/panel/arm;folder.mkdir(parents=True,exist_ok=True)
        b.model=base if arm=='base' else adapted
        for s in seeds:
            duration=0.
            for i in range(0,len(group),8):
                keys=group[i:i+8];f=folder/f'{i//8:02d}-{s}.json'
                if not f.exists():
                    tick=perf_counter();requests=[]
                    for k in keys:
                        stem=bank[k]['question'].rsplit(' Answer choices are ',1)[0]
                        requests.append((prompt(b.tokenizer,stem),MAX_OUTPUT,derived_seed(s,k,'verified-expression'),False))
                    answers=b.generate_many(requests);rows={}
                    for k,a,req in zip(keys,answers,requests,strict=True):
                        q=bank[k];stem,menu=q['question'].rsplit(' Answer choices are ',1);opts=menu.removesuffix('. Give the numerical value.').split(', ')
                        choice,ground,val=score(a.text,a.finish_reason,stem,opts)
                        emit=len(b.encode(r'\boxed{'+opts[choice]+'}')) if choice is not None else 0
                        rows[k]=dict(text=a.text,tokens=a.token_ids,finish=a.finish_reason,choice=choice,ground=ground,
                            value=val,submitted=len(req[0]),emit=emit,query=len(b.encode(q['question'])),
                            correct=int(choice is not None and Fraction(opts[choice])==Fraction(q['answer'])))
                    atomic(f,dict(registration=pre,weight=weights[arm],rows=rows,seconds=perf_counter()-tick))
                d=read(f);assert d['registration']==pre and d['weight']==weights[arm] and set(d['rows'])==set(keys)
                output.update({(k,s):r for k,r in d['rows'].items()});duration+=d['seconds'];receipts[f.name]=hash_file(f)
            times[str(s)]=duration
        return output,times,receipts
    def compare(rows,ids):
        summary={}
        for s in seeds:
            selected=[rows[k,s] for k in ids if rows[k,s]['choice'] is not None]
            summary[str(s)]=[len(selected),sum(r['correct'] for r in selected)]
        return summary
    pilot_base,bt,bh=collect('pilot',pilot,'base')
    source=read(extra/'SOURCE.json');native={};control={}
    for name,h in source['receipts'].items():
        f=extra/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
        for k,row in read(f)['rows'].items():
            native[k,s]=row['actions']['448'];control[k,s]=row['actions']['original']
    report={};freeze=None
    for name,unresolved,allids in [('source',hard,hard+plan['trusted']),('transfer',hard2,ids2)]:
        if name=='transfer':
            site=root.parents[1]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
            d=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
            assert d['receipt']==hash_file(mix/'margin/SOURCE.json')
            for q in d['items']:
                for s in seeds:
                    r=q['seeds'][str(s)];native[q['id'],s]=r['caps']['448']['value'];control[q['id'],s]=r['original']
        rows,times,receipts=collect(name,unresolved,'adapted')
        target=np.array([[control[k,s] for k in allids] for s in seeds])
        native_arm=np.array([[native[k,s] for k in allids] for s in seeds]);baseline=target.sum(axis=1)
        results={}
        for rule in ('exact','grounded'):
            actual=native_arm.copy();byseed=[]
            for j,s in enumerate(seeds):
                wins=losses=adopted=positive=0
                for i,k in enumerate(allids):
                    if (k,s) not in rows:continue
                    r=rows[k,s];g=len(r['tokens']);t=g+r['submitted']
                    if r['choice'] is not None and (rule=='exact' or r['ground']):
                        actual[j,i]=[r['correct'],g+r['emit'],t+r['emit']+r['query']]
                        delta=r['correct']-native_arm[j,i,0];wins+=int(delta>0);losses+=int(delta<0)
                        adopted+=1;positive+=r['correct']
                    else:actual[j,i,1:]+=[g,t]
                byseed.append(dict(adopted=adopted,correct_adopted=positive,wins=wins,losses=losses))
            totals=actual.sum(axis=1);results[rule]=dict(totals=totals.tolist(),by_seed=byseed,
                meets=bool(np.all(totals[:,0]>baseline[:,0]) and np.all(2*totals[:,1]<=baseline[:,1]) and np.all(totals[:,2]<=baseline[:,2])))
        if name=='source':
            def rank(rule):
                a=np.array(results[rule]['totals'])
                return (max(0,(2*a[:,1]/baseline[:,1]).max()-1,(a[:,2]/baseline[:,2]).max()-1),
                        -min(a[:,0]-baseline[:,0]),-sum(a[:,0]),sum(a[:,1]))
            chosen=min(results,key=rank)
            freeze=register(out/'FROZEN.json',dict(registration=pre,weight=trained['adapter'],rule=chosen,source=receipts))
            report['pilot']=dict(n=len(pilot),base=compare(pilot_base,pilot),adapted=compare(rows,pilot),base_seconds=bt,base_receipts=bh)
        report[name]=dict(n=len(allids),unresolved=len(unresolved),original=baseline.tolist(),fixed448=native_arm.sum(axis=1).tolist(),
            component_seconds=times,receipts=receipts,results=results)
    atomic(out/'AUDIT.json',dict(frozen=freeze,seeds=seeds,source_only=True,panels=report))
    print('frozen',freeze,chosen,[(k,report[k]['results'][chosen]['totals']) for k in ('source','transfer')],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    if sys.argv[-1]=='--register':run(root)
    else:
        with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);run(root)
