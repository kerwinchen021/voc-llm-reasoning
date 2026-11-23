"""Measure real prompt-cache branching for the verifier on four matched fixtures."""
import fcntl
import os
from pathlib import Path
import sys
from time import perf_counter
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache,trim_prompt_cache
from mlx_lm.utils import load
import numpy as np
from collect_sciq_word_reviews import register
from evaluate_numeric_candidate_verifier import resolved_choice
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from train_numeric_candidate_verifier import batch_input,score


def shared(model,seq,yn):
    prefix=os.path.commonprefix(seq)
    # Keep at least one terminal input for every option-specific readout.
    n=min(len(prefix),min(map(len,seq))-1);cache=make_prompt_cache(model)
    assert n>0
    common=model.model(mx.array([prefix[:n]]),cache=cache);mx.eval(common)
    out=[]
    for prompt in seq:
        suffix=prompt[n:]
        hidden=model.model(mx.array([suffix]),cache=cache)[:,-1]
        logits=(hidden@model.model.embed_tokens.weight[yn].T).astype(mx.float32)
        z=logits[0,0]-logits[0,1];mx.eval(z);out.append(float(z))
        assert trim_prompt_cache(cache,len(suffix))==len(suffix)
    return np.array(out),n+sum(len(p)-n for p in seq),n


def run(root):
    ver=study_dir(root)/'mixed-budget/extra-source/expression-adapter/option-adapter/verifier';out=ver/'transport';plan=read(out/'FIXTURES.json')
    reg=register(out/'PREFILL_REGISTRATION.json',dict(code=hash_file(Path(__file__)),fixtures=hash_file(out/'FIXTURES.json'),reps=2,
        scope='Compare padded five-prompt physical reference with one actually submitted common prefix, then each exact suffix using a trimmed, retained MLX KV cache. No cache sharing across unrelated problems. '
        'Perform two alternating paired runs per question after separate warmup. Report actual submitted tokens, conventional five-full-prompt total, per-case timing, stable ties, maximum score drift and same accept/reject. No formal questions.'))
    model,_=load(str(MODEL.parent),adapter_path=str(ver/'adapter'));model.set_dtype(mx.bfloat16);mx.eval(model.parameters());yn=mx.array(plan['yes_no'])
    def evaluate(q,mode):
        t=perf_counter();seq=q['inputs']
        if mode=='shared':
            z,submitted,n=shared(model,seq,yn)
        else:
            tokens,last=batch_input([seq],plan['pad']);z=np.array(score(model,tokens,last,yn));submitted=int(tokens.size);n=None
        sec=perf_counter()-t;prob=np.exp(z-z.max());prob/=prob.sum();best=resolved_choice(prob,q['menu'])
        value=np.sort(z);margin=float(value[-1]-value[-2])
        return dict(seconds=sec,submitted=submitted,prefix=n,prob=prob.tolist(),choice=best,margin=margin,accepted=margin>=plan['cut'])
    pilot=next(iter(plan['rows'].values()))
    for mode in ('padded','shared'):evaluate(pilot,mode)
    result={}
    for i,(k,q) in enumerate(plan['rows'].items()):
        rows=[]
        for j in range(2):
            order=['shared','padded'] if (i+j)%2 else ['padded','shared']
            rows.append({s:evaluate(q,s) for s in order})
        base,alt=rows[0]['padded'],rows[0]['shared']
        assert base['choice']==q['mlx']['choice'] and base['submitted']==q['mlx']['submitted']
        for arm in ('padded','shared'):
            assert all(z[arm]['choice']==rows[0][arm]['choice'] and z[arm]['accepted']==rows[0][arm]['accepted'] for z in rows)
        result[k]=dict(runs=rows,generated_equivalents=len(q['menu']),same_choice=base['choice']==alt['choice'],same_purchase=base['accepted']==alt['accepted'],
            max_probability_error=max(abs(x-y) for x,y in zip(base['prob'],alt['prob'],strict=True)))
    atomic(out/'SHARED_PREFILL.json',dict(registration=reg,rows=result,
        input_totals={a:sum(q['runs'][0][a]['submitted'] for q in result.values()) for a in ('padded','shared')},
        seconds_two_repeats={a:sum(batch[a]['seconds'] for q in result.values() for batch in q['runs']) for a in ('padded','shared')}))
    print({k:(r['same_choice'],r['same_purchase']) for k,r in result.items()})


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
