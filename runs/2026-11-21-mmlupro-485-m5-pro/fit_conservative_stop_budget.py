"""Only shorten confident low-loss answers; preserve the frozen 512-token default elsewhere."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from collect_sciq_word_reviews import register
from fit_stop_tail_value import dataset,fit,predict
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def apply(d,pred,threshold):
    retained=d['fixed'].copy();j,i=d['slots'].T
    score=pred[:,0,0]/np.maximum(.03125,pred[:,0,1])
    switch=score<=threshold
    retained[j[switch],i[switch]]=d['arms'][switch,0]
    return retained,switch


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';prev=e/'stop-release/value';out=prev/'conservative';out.mkdir(exist_ok=True)
    registered=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),model=hash_file(prev/'FROZEN.json'),
        scope='Previously fitted five heads. Compare expected additional correctness per extra 1024 tokens for native cap512 vs cap192. Only shorten on lowest predicted density. Compare retain-all and source OOF quantiles 2/5/10/15/20/25/35 percent. Same folds, all seed replicas grouped by question. Choose threshold maximizing worst-seed generation savings subject to both source seeds reaching original+1, half generation, total <=original, and accuracy within one correct answer of frozen 512 per seed. If none choose smallest normalized violation. Tightening cost by reversing these priorities is deliberately avoided. Source threshold frozen before applying on previous351. No 175 or new subjects.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())};d=dataset(root,p,'source',e,bank);x=d['x']
    fold=np.array([int.from_bytes(sha256(('tail-value/'+k).encode()).digest()[:4],'big')%5 for k in d['groups']]);oof=np.zeros((len(x),2,3))
    for k in range(5):
        ix=fold==k;m=fit(x,d['arms'],~ix);oof[ix]=predict(m,x[ix])
    score=oof[:,0,0]/np.maximum(.03125,oof[:,0,1]);cuts=np.r_[score.min()-1,np.quantile(score,[.02,.05,.1,.15,.2,.25,.35])]
    incumbent,_=apply(d,oof,cuts[0]);previous=incumbent.sum(axis=1);base=d['ref'].sum(axis=1);reports=[];best=None
    for i,c in enumerate(cuts):
        v,sw=apply(d,oof,c);t=v.sum(axis=1);loss=max(0,(np.maximum(base[:,0]+1,previous[:,0]-1)-t[:,0]).max())
        rank=(loss,max(0,(2*t[:,1]/base[:,1]).max()-1,(t[:,2]/base[:,2]).max()-1),(t[:,1]/base[:,1]).max(),-t[:,0].sum())
        reports.append(dict(cut=c,totals=t.tolist(),switched=int(sw.sum())))
        if best is None or rank<best[0]:best=(rank,i)
    c=cuts[best[1]];frozen=register(out/'FROZEN.json',dict(registration=registered,cut=c,quantile_index=best[1],model=hash_file(prev/'FROZEN.json')))
    ds=dataset(root,p,'transfer',e,bank);pred=predict(read(prev/'FROZEN.json')['model'],ds['x']);v,sw=apply(ds,pred,c)
    src=report(apply(d,oof,c)[0],d['ref']);transfer=report(v,ds['ref'])
    atomic(out/'AUDIT.json',dict(registration=registered,frozen=frozen,grid=reports,source_oof=src,transfer=transfer,transfer_switched=int(sw.sum())))
    print(best[1],src['totals'],transfer['totals'],int(sw.sum()))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
