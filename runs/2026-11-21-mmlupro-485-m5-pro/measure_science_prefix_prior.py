"""Measure literal exit before the expensive Original70 checkpoint on the same science batches."""
from pathlib import Path
import fcntl
import sys
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from freeze_margin_stop import report
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import scorer_for,readout
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation

CAPS=(0,64,128,192,256)


def run(root):
    folder,_,plan,_=bind(root);groups=panels(root,folder);e=study_dir(root)/'mixed-budget/extra-source/expression-adapter'
    out=e/'science-prefix';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),caps=CAPS,baseline={n:r[-1] for n,r in groups.items()},weight=.5,
        scope='Development only. Discard neither subject nor examples. Use same real initial checkpoint tokens of Original70, with numerical exit from prompt at 0, or 64/128/192/256 tokens of unaltered native reasoning. Use forced finalization matching actual/native truncation. Pay initial request only if nonzero cap, plus complete conditional score and exact selected suffix. Compare best normalized conditional likelihood and same fixed half-neutral correction used on MathQA; charge independent neutral read only for corrected arm. No symbolic lookup or Q as this branch is chosen before both. No threshold fitted on science. Full Original70 comparison paired on historical raw batches; component replay, not whole wall.'))
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    b,_,_=v60.gate.backend_for(REG,plan);scorer=scorer_for(b);neutral=b.encode(CUE)
    store={};receipts={}
    for name,(panel,qs,controls,_,_) in sorted(groups.items()):
        f=out/name;s=int(Path(name).stem.split('-')[-1])
        if not f.exists():
            tick=perf_counter();rows={}
            for q,v in zip(qs,controls,strict=True):
                st=v['original_state'];assert v['problem_id']==q['id'] and st['question']==q['question']
                opts=options(q['question']);seq=[b.encode(o+'}') for o in opts];pad=len(opts)*(max(map(len,seq))-1)
                bias=np.array(scorer(b,neutral,seq));trace={};records={}
                for cap in CAPS:
                    tokens=st['reasoning'][:cap];why=st['finish_reason'] if len(tokens)==len(st['reasoning']) else 'length'
                    key=(len(tokens),why)
                    if key not in records:
                        suffix=b.finalization_suffix(Generation([],'',why,0));ctx=st['prompt']+tokens+suffix+neutral
                        records[key]=readout(b,scorer,ctx,seq,opts)
                    rr=records[key];metrics={}
                    for weight in (0,.5):
                        vscore=np.array(rr['scores'])-weight*bias;idx=int(vscore.argmax());g=len(tokens)+len(seq[idx]);sub=(len(st['prompt']) if cap else 0)+rr['submitted']+(len(neutral)+pad if weight else 0)
                        metrics[str(weight)]=dict(choice=idx,vector=[int(grade_answer(r'\boxed{'+opts[idx]+'}',q['answer'],q['grader']).correct),g,g+sub])
                    trace[str(cap)]=dict(actual=len(tokens),scores=rr['scores'],metrics=metrics)
                raw=v['raw'];g=v['output_tokens'];ref=[int(grade_answer((raw.get('answer') or {}).get('text',''),q['answer'],q['grader']).correct),g,g+v['input_tokens_submitted']]
                rows[q['id']]=dict(options=opts,prior=bias.tolist(),caps=trace,original=ref)
            atomic(f,dict(registration=reg,rows=rows,component_seconds=perf_counter()-tick))
        d=read(f);assert d['registration']==reg and set(d['rows'])=={q['id'] for q in qs}
        receipts[name]=hash_file(f);store.setdefault(panel,{}).setdefault(s,{}).update(d['rows'])
    results={};seeds=(103303,103307)
    for panel,sy in store.items():
        keys=sorted(sy[seeds[0]]);assert keys==sorted(sy[seeds[1]])
        co=np.array([[sy[s][k]['original'] for k in keys] for s in seeds]);metrics={}
        for cap in CAPS:
            opts={}
            for weight in (0,.5):
                v=np.array([[sy[s][k]['caps'][str(cap)]['metrics'][str(weight)]['vector'] for k in keys] for s in seeds])
                opts[str(weight)]=report(v,co)
            metrics[str(cap)]=opts
        results[panel]=dict(n=len(keys),caps=metrics)
    atomic(out/'AUDIT.json',dict(registration=reg,seeds=seeds,panels=results,receipts=receipts))
    print({p:{cap:[v[0] for v in x['0.5']['totals']] for cap,x in r['caps'].items()} for p,r in results.items()})


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
