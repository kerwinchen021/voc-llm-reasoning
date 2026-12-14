"""Measure a longer concise answer once, reading registered earlier positions on its true tokens."""
from pathlib import Path
import fcntl
import json
import sys
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import register,bind
from measure_native_budget_split import CUE
from measure_stop_release import raw_rows,SEEDS
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import scorer_for,readout
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_concise_stop_answer import complete,ARMS
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed

CAPS=(128,256,384)


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';brief=e/'concise-stop';out=brief/'frontier';out.mkdir(exist_ok=True)
    plan0=read(brief/'REGISTRATION.json');groups=plan0['ids'];refs=raw_rows(groups['source']+groups['transfer'])
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),prior=hash_file(brief/'AUDIT.json'),caps=CAPS,scope='Retain same 48 STOP questions, two seeds, same answer-start prompt and seeds/order as the matched concise128. Actually generate up to 384, then read numeric candidates on each real prefix of 128/256/384; as in the pilot use complete offered box if present, else charge calibrated literal and neutral readout. Keep natural EOS before cap. Record actual finalizer component wall, plus reading all diagnostic caps, not projected full-policy latency. Compare 128 prefix against previous cap-limited actual batch token-for-token. Choose cap on source24 by fewest missing correct vs original, then worst excess over half generation; transfer24 is exposed development. No training or formal.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan);score=scorer_for(b);by={};receipts={}
    for panel,ids in groups.items():
        totals={str(cap):np.zeros((2,3),int) for cap in CAPS};original=np.zeros((2,3),int);match=[0,0];times=[0.,0.]
        for j,s in enumerate(SEEDS):
            for off in range(0,len(ids),8):
                keys=ids[off:off+8];name=f'{panel}-{s}-{off//8}-concise.json';f=out/name;old=brief/name
                assert hash_file(old)==read(brief/'AUDIT.json')['receipts'][name];old_rows=read(old)['rows']
                if not f.exists():
                    start=perf_counter();req=[]
                    for k in keys:
                        v=refs[k,s];st=v['original_state'];raw=v['raw'];prefix=st['prompt']+st['reasoning']+raw['finalization_token_ids']+b.encode(ARMS['concise'])
                        req.append((prefix,max(CAPS),derived_seed(raw['seed'],raw['state_id'],'answer'),False))
                    draws=b.generate_many(req);seconds=perf_counter()-start;rows={}
                    for k,(prefix,*_),draw in zip(keys,req,draws,strict=True):
                        q=bank[k];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                        seq=[b.encode(v+'}') for v in opts];ctx=b.encode(CUE);bias=None;record={};st=refs[k,s]['original_state']
                        for cap in CAPS:
                            ids1=draw.token_ids[:cap];tail=b.tokenizer.decode(ids1,skip_special_tokens=True);text=ARMS['concise']+tail
                            g=len(st['reasoning'])+len(ids1);sub=len(prefix)+len(st['prompt'])+2*len(b.encode(q['question']));pick=None
                            if not complete(text,opts):
                                if bias is None:bias=np.array(score(b,ctx,seq))
                                partial=ids1[:-1] if ids1 and ids1[-1] in b.eos_ids else ids1
                                z=readout(b,score,prefix+partial+ctx,seq,opts);pick=int(np.argmax(np.array(z['scores'])-.5*bias))
                                g+=len(seq[pick]);sub+=z['submitted']+len(ctx)+len(seq)*(max(map(len,seq))-1);text=r'\boxed{'+opts[pick]+'}'
                            record[str(cap)]=dict(metrics=[int(grade_answer(text,q['answer'],q['grader']).correct),g,g+sub],answer=text,read_pick=pick)
                        rows[k]=dict(tokens=draw.token_ids,finish=draw.finish_reason,arms=record,match128=draw.token_ids[:128]==old_rows[k]['ids'])
                    atomic(f,dict(registration=reg,rows=rows,sampling_seconds=seconds,all_components_seconds=perf_counter()-start))
                d=read(f);assert d['registration']==reg and set(d['rows'])==set(keys);receipts[name]=hash_file(f);times[j]+=d['sampling_seconds']
                for k,r in d['rows'].items():
                    match[j]+=r['match128'];v=refs[k,s];original[j]+=[v['correct'],v['output_tokens'],v['output_tokens']+v['input_tokens_submitted']]
                    for cap,z in r['arms'].items():totals[cap][j]+=z['metrics']
        if panel=='source':
            def rank(c):
                z=totals[str(c)];return (max(0,max(original[:,0]-z[:,0])),max(0,max(2*z[:,1]/original[:,1]-1)),-sum(z[:,0]),sum(z[:,1]))
            best=min(CAPS,key=rank);register(out/'FROZEN.json',dict(registration=reg,cap=best))
        by[panel]=dict(reference=original.tolist(),grid={k:v.tolist() for k,v in totals.items()},prefix_identical=match,sampling_seconds=times)
        print(panel,by[panel],flush=True)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),cap=read(out/'FROZEN.json')['cap'],panels=by,receipts=receipts))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
