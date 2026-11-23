"""Compare matched 128-token native and concise finalizations on known STOP checkpoints."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from measure_stop_release import raw_rows,SEEDS
from mmlupro_blind_fusion_live import scorer_for,readout
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import extract_answer,grade_answer
from voc_baseline.inference import derived_seed

ARMS={'plain':'','concise':'The shortest calculation using the work above is:\n'}
CAP=128


def complete(text,offered):
    if r'\boxed{' not in text or '}' not in text.rsplit(r'\boxed{',1)[1]:return False
    try:return Fraction(str(extract_answer(text)).replace(',','')) in set(map(Fraction,offered))
    except (ValueError,ZeroDivisionError):return False


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'concise-stop';out.mkdir(exist_ok=True)
    src=read(e.parent/'REGISTRATION.json');other=read(e.parent.parent/'REGISTRATION.json');threshold=read(e/'executable/FROZEN.json')['threshold']
    panels={'source':[k for k in src['hard']],'transfer':[k for k in other['order'] if k not in set(other['cheap'])]}
    refs=raw_rows(panels['source']+panels['transfer']);selected={}
    for panel,ids in panels.items():
        eligible=set()
        for name,h in read(e/'executable'/(panel.upper()+'.json'))['receipts'].items():
            f=e/'executable'/name;assert hash_file(f)==h
            for k,row in read(f)['rows'].items():
                if all(v['similarity']<threshold for v in row['candidates']):eligible.add(k)
        keys=[k for k in ids if k in eligible and all(refs[k,s]['raw']['action']=='STOP' for s in SEEDS)]
        selected[panel]=sorted(keys,key=lambda k:sha256(('concise-stop-128/'+k).encode()).digest())[:24]
        assert len(selected[panel])==24
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),ids=selected,seeds=SEEDS,cap=CAP,arms=ARMS,
        frozen=hash_file(e/'reserved-transfer/FROZEN.json'),scope='Paired terminal component A/B, 24 hashed native cases per previously exposed panel where original chose STOP on both seeds, independent of correctness and costs. Resume exact archived initial checkpoint/finalization tokens, same derived original answer seed, batch of eight, swap arm order by seed and batch. Add only the registered assistant prefill for concise. If EOS or length reached without valid offered box, score literal options after new text and neutral cue; include readout, prior, all attempts, actual submissions and CPU equivalents. Plain arm goes through exactly same numeric fallback. Reuse initial original checkpoint for component cost and report separate terminal wall. No formal or reserved175 outcomes. Compare against Original70 on same selected stratum.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan);score=scorer_for(b);receipts={};panels_out={}
    for panel,ids in selected.items():
        by={}
        for j,s in enumerate(SEEDS):
            stats={a:np.zeros(4,float) for a in ARMS};paired=[0,0];base=np.zeros(3,int)
            for start in range(0,len(ids),8):
                keys=ids[start:start+8];drawn={};order=list(ARMS)
                if (start//8+j)%2:order.reverse()
                for arm in order:
                    f=out/f'{panel}-{s}-{start//8}-{arm}.json'
                    if not f.exists():
                        tick=perf_counter();req=[];rows={}
                        for k in keys:
                            v=refs[k,s];st=v['original_state'];raw=v['raw'];prefix=st['prompt']+st['reasoning']+raw['finalization_token_ids']+b.encode(ARMS[arm])
                            req.append((prefix,CAP,derived_seed(raw['seed'],raw['state_id'],'answer'),False))
                        draws=b.generate_many(req)
                        for k,(prefix,*_),draw in zip(keys,req,draws,strict=True):
                            q=bank[k];st=refs[k,s]['original_state'];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                            text=ARMS[arm]+draw.text;closed=complete(text,opts)
                            sub=len(prefix)+len(st['prompt'])+2*len(b.encode(q['question']));g=len(st['reasoning'])+len(draw.token_ids);z=None;bias=None
                            if not closed:
                                seq=[b.encode(v+'}') for v in opts];neutral=b.encode(CUE);bias=list(map(float,score(b,neutral,seq)))
                                tail=draw.token_ids
                                if tail and tail[-1] in b.eos_ids:tail=tail[:-1]
                                z=readout(b,score,prefix+tail+neutral,seq,opts);pick=int(np.argmax(np.array(z['scores'])-.5*np.array(bias)))
                                sub+=z['submitted']+len(neutral)+len(seq)*(max(map(len,seq))-1);g+=len(seq[pick]);text=r'\boxed{'+opts[pick]+'}'
                            rows[k]=dict(sample=draw.text,ids=draw.token_ids,finish=draw.finish_reason,closed=closed,prediction=text,read=z,prior=bias,
                                metrics=[int(grade_answer(text,q['answer'],q['grader']).correct),g,sub+g])
                        atomic(f,dict(registration=reg,rows=rows,terminal_seconds=perf_counter()-tick))
                    data=read(f);assert data['registration']==reg and list(data['rows'])==keys
                    drawn[arm]=data['rows'];receipts[f.name]=hash_file(f)
                    stats[arm]+=np.array([*np.array([v['metrics'] for v in data['rows'].values()]).sum(axis=0),data['terminal_seconds']])
                for k in keys:
                    delta=drawn['concise'][k]['metrics'][0]-drawn['plain'][k]['metrics'][0];paired[0]+=int(delta>0);paired[1]+=int(delta<0)
                    v=refs[k,s];base+=[v['correct'],v['output_tokens'],v['output_tokens']+v['input_tokens_submitted']]
            by[s]=dict(original=base.tolist(),arms={a:v.tolist() for a,v in stats.items()},concise_win_loss=paired)
        panels_out[panel]=by;print(panel,by,flush=True)
    atomic(out/'AUDIT.json',dict(registration=reg,fields=['correct','generated','total','terminal_component_seconds'],receipts=receipts,panels=panels_out))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
