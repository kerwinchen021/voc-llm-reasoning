"""Retrieve verified formulas, instantiate them on a new question, and score exact arithmetic traces."""
from collections import defaultdict
from fractions import Fraction
import fcntl
import json
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import portable_voc
import freeze_abstention_budget as old
from collect_sciq_word_reviews import bind,register
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from train_verified_expression_adapter import MAX_OUTPUT,expression,prompt
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.arithmetic_program import evaluate_program


def retrieve(question,bank,index,encode):
    stem,menu=question.rsplit(' Answer choices are ',1)
    opts=menu.removesuffix('. Give the numerical value.').split(', ');values=list(map(Fraction,opts))
    ns=old.program.quantities(stem);terms=old.program.terms(stem);weights,postings,norm=index
    den=sqrt(sum(weights.get(t,0.) for t in terms));dot=defaultdict(float)
    for t in sorted(terms):
        for i in postings.get((len(ns),t),[]):dot[i]+=weights[t]
    ranked=sorted(((v/(den*norm[i]),i) for i,v in dot.items()),reverse=True)[:64]
    seen=set();votes=[set() for _ in opts];pool=defaultdict(list)
    for sim,i in ranked:
        source,_,sig,code,_=bank[i]
        if sig in seen:continue
        seen.add(sig)
        try:value=old.program.execute(code,ns)
        except (ValueError,IndexError,ZeroDivisionError,OverflowError):continue
        if value not in values:continue
        a=values.index(value);trace=expression({'Problem':stem,'linear_formula':code})
        if not trace:continue
        checked=evaluate_program('answer = '+trace)
        if not checked['valid'] or not checked['operations'] or Fraction(checked['answer'])!=value:continue
        length=len(encode(trace))+1
        if length>MAX_OUTPUT:continue
        votes[a].add(trace)
        if len(pool[a])>=2 or any(v['trace']==trace for v in pool[a]):continue
        pool[a].append(dict(index=a,trace=trace,length=length,similarity=sim,source_index=source))
    return [dict(row,support=len(votes[a])) for a in sorted(pool) for row in pool[a]],opts


def run(root):
    p=study_dir(root);extra=p/'mixed-budget/extra-source';exp=extra/'expression-adapter';out=exp/'executable';out.mkdir(exist_ok=True)
    pre=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),weight=read(exp/'TRAINED.json')['adapter'],
        previous=hash_file(exp/'AUDIT.json'),train=hash_file(exp/'DATA.json'),pool=64,per_option=2,
        scope='Use only the protected 3769 author-train formula bank, remove all 896 archived prompts and near-duplicates as in the generator training. Retrieve up to 64 stem-similar templates of matching quantity count. Execute on the target numbers, keep exact offered values, retain two distinct checked expressions per option. Sources/selection use no target labels. Shared KV teacher-force complete candidate expression plus EOS under the frozen adapted model; charge the actual padded token submissions, retrieval input equivalent, and eventual emitted trace. Deterministic score shared between outer seeds, downstream generation charged by seed. Only known additional197 and prior256 unresolved groups, no reserved panels.'))
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    assert hash_file(old.MATHQA)==old.MATHQA_SHA
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    stems=[old.stem(q['question']) for q in data.values()];sig=old.program.source.exposure.signature
    gram=old.SOURCE.overlap.trigrams;blocked=set(map(sig,stems))
    raw=[i for i in read(p.parent.parent/'FROZEN.json')['program_bank_ids'] if sig(author[i]['Problem']) not in blocked]
    near=old.SOURCE.overlap.nearest({i:gram(v) for i,v in enumerate(stems)},{i:gram(author[i]['Problem']) for i in raw})
    bank,index=old.bank_index(author,[i for i in raw if near[i][1]<.85]);assert len(bank)==read(p.parent/'AUDIT.json')['bank_size']
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from mlx_lm.utils import load
    import mlx.core as mx
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan)
    assert hash_file(exp/'adapter/adapters.safetensors')==read(exp/'TRAINED.json')['adapter']
    b.model,_=load(str(MODEL.parent),adapter_path=str(exp/'adapter'));b.model.set_dtype(mx.float16);mx.eval(b.model.parameters())
    scorer=scorer_for(b);end=b.tokenizer.convert_tokens_to_ids('<|im_end|>')
    vp=read(p/'mixed-budget/REGISTRATION.json');panels={'source':read(extra/'REGISTRATION.json')['hard'],
            'transfer':[k for k in vp['order'] if k not in set(vp['cheap'])]}
    for panel,ids in panels.items():
        files={};cover=reachable=0
        for off in range(0,len(ids),8):
            keys=ids[off:off+8];f=out/f'{panel}-{off//8:02d}.json'
            if not f.exists():
                tick=perf_counter();rows={}
                for k in keys:
                    q=data[k];candidates,opts=retrieve(q['question'],bank,index,b.encode);submitted=0
                    if candidates:
                        ctx=prompt(b.tokenizer,old.stem(q['question']))
                        seq=[b.encode(v['trace'])+[end] for v in candidates]
                        scores=scorer(b,ctx,seq)
                        submitted=len(ctx)+len(seq)*(max(map(len,seq))-1)
                        for row,sc,seq_i in zip(candidates,scores,seq,strict=True):
                            assert row['length']==len(seq_i)
                            row['score']=float(sc)
                    rows[k]=dict(candidates=candidates,submitted=submitted,query=len(b.encode(q['question'])),
                        emit=[len(b.encode(r'\boxed{'+v+'}')) for v in opts])
                atomic(f,dict(registration=pre,rows=rows,wall_seconds=perf_counter()-tick))
            d=read(f);assert d['registration']==pre and set(d['rows'])==set(keys);files[f.name]=hash_file(f)
            for k,r in d['rows'].items():
                c=r['candidates'];cover+=bool(c)
                opts=data[k]['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                reachable+=any(Fraction(opts[v['index']])==Fraction(data[k]['answer']) for v in c)
        atomic(out/(panel.upper()+'.json'),dict(registration=pre,ids=ids,covered=cover,correct_present=reachable,receipts=files))
        print(panel,len(ids),cover,reachable,flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
