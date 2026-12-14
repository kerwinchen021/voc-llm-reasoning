"""Correct literal-answer preferences using a question-free numerical suffix score."""
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from fit_consecutive_numeric_reads import load_panel
from freeze_margin_stop import report
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'prior';out.mkdir(exist_ok=True)
    strengths=[-.5,0,.125,.25,.5,.75,1.];caps=[384,448,480,512];grid=[(c,strength) for c in caps for strength in strengths]
    pre=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),sequential=hash_file(e/'extended/sequential/AUDIT.json'),
        grid=grid,scope='Question-free prior on same five literal numerical suffixes. Fixed raw final-answer cue, no stem, training labels, or prompts from protected sets. At open numeric exits subtract a fraction of neutral normalized log-likelihood from actual conditional score. Charge a fresh neutral shared-context padded score request only at each open exit, and new selected emission at its exact length. Select cap and strength solely on 270 historical source under .47 generation/1.0 total guard, then apply on previous 351. No whole-policy timing.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan);scorer=scorer_for(b)
    ctx=b.encode(CUE);audit={}
    for panel in ('source','transfer'):
        ids,values,scores,opens,spent,lengths,correct,ref=load_panel(root,p,panel,bank)
        priors=np.zeros((len(ids),5));charge=np.zeros(len(ids),int);receipts={}
        for i in range(0,len(ids),16):
            f=out/f'{panel}-{i//16:02d}.json';keys=ids[i:i+16]
            if not f.exists():
                tick=perf_counter();rows={}
                for j,k in enumerate(keys,i):
                    if not np.any(opens[:,:,j]):continue
                    opts=bank[k]['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                    seq=[b.encode(t+'}') for t in opts]
                    sc=list(map(float,scorer(b,ctx,seq)));assert np.all(np.isfinite(sc))
                    rows[k]=dict(score=sc,submitted=len(ctx)+len(seq)*(max(map(len,seq))-1))
                atomic(f,dict(registration=pre,rows=rows,seconds=perf_counter()-tick))
            d=read(f);assert d['registration']==pre and set(d['rows'])=={k for j,k in enumerate(keys,i) if np.any(opens[:,:,j])};receipts[f.name]=hash_file(f)
            for j,k in enumerate(keys,i):
                if k in d['rows']:priors[j]=d['rows'][k]['score'];charge[j]=d['rows'][k]['submitted']
        metrics=[];bills=[];best=None;original=ref.sum(axis=1)
        for h,(c,weight) in enumerate(grid):
            ix=caps.index(c);v=values[ix].copy();j,i=np.where(opens[ix])
            pick=np.argmax(scores[ix,j,i]-weight*priors[i],axis=1);before=scores[ix,j,i].argmax(axis=1)
            assert np.array_equal(v[j,i,0],correct[i,before])
            v[j,i,0]=correct[i,pick];diff=lengths[i,pick]-lengths[i,before]
            v[j,i,1]+=diff;v[j,i,2]+=diff+(charge[i] if weight else 0)
            t=v.sum(axis=1);rank=(max(0,float((t[:,1]/(.47*original[:,1])).max())-1,float((t[:,2]/original[:,2]).max())-1),-min(t[:,0]-original[:,0]),-sum(t[:,0]),sum(t[:,1]),sum(t[:,2]))
            if best is None or rank<best[0]:best=rank,h
            bills.append(v);metrics.append(dict(totals=t.tolist(),changes=[int(((pick!=before)&(j==n)).sum()) for n in (0,1)],
                meets=bool(np.all(t[:,0]>original[:,0]) and np.all(2*t[:,1]<=original[:,1]) and np.all(t[:,2]<=original[:,2]))))
        if panel=='source':
            h=best[1];register(out/'FROZEN.json',dict(registration=pre,grid_index=h,choice=grid[h],receipts=receipts))
        h=read(out/'FROZEN.json')['grid_index']
        audit[panel]=dict(selected=report(bills[h],ref),grid=metrics,receipts=receipts)
    atomic(out/'AUDIT.json',dict(registration=pre,frozen=hash_file(out/'FROZEN.json'),grid=grid,seeds=[101971,101977],panels=audit))
    print(read(out/'FROZEN.json')['choice'],[v['selected']['totals'] for v in audit.values()],sum(a['meets'] and b['meets'] for a,b in zip(audit['source']['grid'],audit['transfer']['grid'])))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
