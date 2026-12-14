"""Check whether buying a different subset of the actually measured science answers can meet budget."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from collect_sciq_word_reviews import bind,register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from voc_baseline.grading import grade_answer


def feasible(fallback,early,reference,improve):
    base=fallback.sum(axis=1);ref=reference.sum(axis=1)
    delta=early-fallback
    mx=np.vstack([delta[:,:,i] for i in range(3)])
    lo=np.r_[ref[:,0]+int(improve)-base[:,0],np.full(4,-np.inf)]
    hi=np.r_[np.full(2,np.inf),ref[:,1]//2-base[:,1],ref[:,2]-base[:,2]]
    result=milp(np.ones(mx.shape[1]),integrality=np.ones(mx.shape[1]),bounds=Bounds(0,1),constraints=LinearConstraint(mx,lo,hi))
    if result.status==2:return None
    assert result.success;chosen=np.rint(result.x).astype(bool)
    actual=base+delta[:,chosen].sum(axis=1)
    assert np.all(actual[:,0]>=ref[:,0]+int(improve)) and np.all(2*actual[:,1]<=ref[:,1]) and np.all(actual[:,2]<=ref[:,2])
    return dict(adopted=int(chosen.sum()),totals=actual.tolist())


def run(root):
    v=study_dir(root)/'mixed-budget/extra-source/expression-adapter/option-adapter/verifier';out=v/'live-science'
    audit=read(out/'AUDIT.json');recon=read(out/'RECONCILED.json')
    reg=register(out/'CEILING_REGISTRATION.json',dict(code=hash_file(Path(__file__)),source=hash_file(out/'RECONCILED.json'),
        scope='Exposed science only. For each paired question use either its realized native fallback or its actual verifier answer, after paying both CPU queries and all verifier prompts/labels. '
        'This decomposition requires all measured rows on the native route and all actual probes declined in both seeds; assert this. Check feasibility with one subset shared across seeds, half generation and total <=original with +1 correct per seed; report relaxed matching accuracy separately. '
        'Also enumerate scalar margin cutoffs after observing labels as a diagnostic, never export oracle choices or a new deployed rule.'))
    rosters=panels(root,bind(root)[0]);seeds=audit['seeds'];states={}
    for name,h in audit['receipts'].items():
        f=out/name;assert hash_file(f)==h;batch=read(f);panel,qs,*_=rosters[name];s=int(f.stem.split('-')[-1]);ss=states.setdefault(panel,{})
        for q in qs:
            k=q['id'];c=batch['arms']['candidate']['rows'][k];probe=c['verifier'];assert c['route']=='native' and not c['direct']
            counts=recon['paired'][panel][str(s)][k];val=options(q['question'])[probe['choice']];hit=int(grade_answer(r'\boxed{'+val+'}',q['answer'],q['grader']).correct)
            g=probe['emitted_letters']+probe['emit'];total=c['calls'][0][0]+c['calls'][1][0]+probe['submitted']+g
            ss[k,s]=(counts['candidate'],[hit,g,total],counts['original'],probe['margin'])
    panels_out={}
    for panel,rows in states.items():
        ids=sorted({k for k,s in rows});fallback,early,control,margin=[np.array([[rows[k,s][i] for k in ids] for s in seeds]) for i in range(4)]
        assert np.allclose(margin[0],margin[1])
        cuts=[float(max(margin[0])+1),*sorted(set(margin[0]))]
        grid=[]
        for c in cuts:
            use=margin[0]>=c;t=np.where(use[None,:,None],early,fallback).sum(axis=1);ref=control.sum(axis=1)
            grid.append(dict(n=int(use.sum()),totals=t.tolist(),strict=bool(np.all(t[:,0]>ref[:,0]) and np.all(2*t[:,1]<=ref[:,1]) and np.all(t[:,2]<=ref[:,2]))))
        panels_out[panel]=dict(n=len(ids),direct=early.sum(axis=1).tolist(),reference=control.sum(axis=1).tolist(),
            strict=feasible(fallback,early,control,True),match_accuracy=feasible(fallback,early,control,False),
            thresholds=len(grid),thresholds_passing=sum(z['strict'] for z in grid))
    atomic(out/'CEILING.json',dict(registration=reg,seeds=seeds,panels=panels_out));print(panels_out)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
