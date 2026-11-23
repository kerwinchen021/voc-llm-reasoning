"""Freeze a native continuation budget using paired sampled-cohort cost uncertainty."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from audit_archived_prefix_allocation import groups
from audit_mathqa_paid_state_budget import features,state_features
from collect_sciq_word_reviews import register
from fit_conservative_stop_budget import apply as old_apply
from fit_stop_tail_value import dataset,fit as old_fit,predict as old_predict
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from measure_stop_release import raw_rows,SEEDS
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def inputs(a,bank):
    ix=[a['ids'].index(k) for k in a['native']];raw=raw_rows(a['native'])
    x=[]
    for s in SEEDS:
        values=[]
        for k in a['native']:
            q=bank[k]['question'];c=raw[k,s]
            values.append(features(q,False)+state_features(c['original_state']['text'],c['raw']['action'],options(q)))
        x.append(values)
    return np.array(ix),np.array(x,float)


def train(x,y,families):
    xx=x.reshape(-1,x.shape[2]);mu=xx.mean(axis=0);sd=xx.std(axis=0);sd[sd<1e-8]=1
    z=np.clip((x-mu)/sd,-5,5);heads=[];unique=np.unique(families)
    for h in range(5):
        selected=np.random.default_rng(103687+h).choice(unique,len(unique))
        weight=np.sum(families[:,None]==selected,axis=1)
        m=Ridge(alpha=64.).fit(z.reshape(-1,x.shape[2]),y.reshape(-1,2),sample_weight=np.tile(weight,2))
        heads.append(dict(coef=m.coef_.tolist(),bias=m.intercept_.tolist()))
    return dict(mean=mu.tolist(),sd=sd.tolist(),heads=heads)


def value(model,x):
    z=np.clip((x-np.array(model['mean']))/model['sd'],-5,5)
    v=np.mean([z@np.array(h['coef']).T+h['bias'] for h in model['heads']],axis=0)
    return v[:,:,0]/np.maximum(0.03125,v[:,:,1])


def choose(a,base,ix,pred,cut):
    buy=(pred<=cut) if cut is not None else np.zeros(pred.shape,bool)
    v=base.copy();short=np.array(a['short'])
    j,i=np.where(buy);k=ix[i];v[j,k]=short[j,k]
    return v,buy


def uncertainty(v,ref,sample):
    # sample is a matrix of paired question multiplicities; both seeds share each draw.
    sums=np.einsum('bn,snk->sbk',sample,v);base=np.einsum('bn,snk->sbk',sample,ref)
    ratio=np.max(sums[:,:,1]/base[:,:,1],axis=0)
    joint=np.all((sums[:,:,0]>base[:,:,0])&(2*sums[:,:,1]<=base[:,:,1])&(sums[:,:,2]<=base[:,:,2]),axis=0)
    return dict(p90_worst_generated_ratio=float(np.quantile(ratio,.9)),pass_fraction=float(joint.mean()))


def run(root,panel):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'native-reserve'
    a=read(out/panel/'AUDIT.json');bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    base,ref=np.array(a['base']),np.array(a['reference']);ix,x=inputs(a,bank)
    if panel=='source':
        reg=register(out/'FIT_REGISTRATION.json',dict(code=hash_file(Path(__file__)),measure=hash_file(out/'source/AUDIT.json'),
            cohort_size=175,replicates=4000,seeds=SEEDS,
            scope='After program and lexical exits, use only paid native initial state and Q action. Compare current policy with a 224-token continuation and calibrated real read. Train paired five-head ridge on saved correctness and generation per 1024. '
            'Rebuild the old source fallback using original by-question OOF predictions. New five folds group masked-signature/0.85 trigram components. Choose threshold on new OOF predictions, shorten 0..100 percent by 5. '
            'First minimize worst violation of source point improvement, complete total <= original and upper 90th percentile (four thousand 175-question draws, same question indices both seeds) of worst generation ratio <= .50. '
            'Break ties by greatest worst and summed correct gain, then fewest generated. Validate on previous development only; new readouts on 175 conditional on both prior groups passing.'))
        # The previously reported source totals of the old policy include its by-question validation path.
        d=dataset(root,p,'source',e,bank);assert d['ids']==a['ids']
        fold=np.array([int.from_bytes(sha256(('tail-value/'+k).encode()).digest()[:4],'big')%5 for k in d['groups']])
        oof=np.empty((len(fold),2,3))
        for i in range(5):
            mask=fold==i
            oof[mask]=old_predict(old_fit(d['x'],d['arms'],~mask),d['x'][mask])
        previous=e/'stop-release/value/conservative';base,_=old_apply(d,oof,read(previous/'FROZEN.json')['cut'])
        assert base.sum(axis=1).tolist()==read(previous/'AUDIT.json')['source_oof']['totals']
        members,fold=groups(a['native'],bank)
        y=(base[:,ix][:,:,[0,1]]-np.array(a['short'])[:,ix][:,:,[0,1]]).astype(float);y[:,:,1]/=1024
        pred=np.empty((2,len(fold)),float)
        for i in range(5):
            test=fold==i
            pred[:,test]=value(train(x[:,~test],y[:,~test],members[~test]),x[:,test])
        cuts=[None,*np.quantile(pred,np.linspace(.05,1,20)).tolist()]
        n=len(a['ids']);sample=np.random.default_rng(103691).multinomial(175,np.full(n,1/n),4000)
        baseline=ref.sum(axis=1);best=None;grid=[]
        for c in cuts:
            v,b=choose(a,base,ix,pred,c);t=v.sum(axis=1);risk=uncertainty(v,ref,sample);g=t[:,0]-baseline[:,0]
            key=(max(0,(1-g.min())/n,(t[:,2]/baseline[:,2]-1).max(),risk['p90_worst_generated_ratio']-.5),
                 -g.min(),-g.sum(),t[:,1].sum())
            grid.append(dict(cut=c,totals=t.tolist(),shortened=b.sum(axis=1).tolist(),risk=risk))
            if best is None or key<best[0]:best=(key,c)
        register(out/'FROZEN.json',dict(registration=reg,price=best[1],model=train(x,y,members),grid=grid))
    else:pred=value(read(out/'FROZEN.json')['model'],x)
    fixed=read(out/'FROZEN.json')
    v,b=choose(a,base,ix,pred,fixed['price']);result=report(v,ref)
    atomic(out/(panel.upper()+'.json'),dict(frozen=hash_file(out/'FROZEN.json'),matrix=hash_file(out/panel/'AUDIT.json'),
        result=result,before=base.sum(axis=1).tolist(),shortened=b.sum(axis=1).tolist(),fixed224=np.array(a['short']).sum(axis=1).tolist()))
    print(panel,result['totals'],result['meets'],flush=True)


if __name__=='__main__':run(Path(sys.argv[1]).resolve(),sys.argv[2])
