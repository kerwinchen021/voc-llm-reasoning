"""Estimate the value of ending at token 192, allowing 512, or paying for a full STOP answer."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.linear_model import Ridge
from tokenizers import Tokenizer
from audit_mathqa_paid_state_budget import features,state_features
from collect_sciq_word_reviews import register
from fit_consecutive_numeric_reads import load_panel
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from measure_stop_release import raw_rows,SEEDS
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def dataset(root,p,panel,e,bank):
    ids,values,scores,opens,_,lengths,correct,ref=load_panel(root,p,panel,bank);rr=raw_rows(ids);prior={};probes={}
    out=e/'stop-release'
    for name,h in read(e/'prior/AUDIT.json')['panels'][panel]['receipts'].items():
        f=e/'prior'/name;assert hash_file(f)==h;prior.update(read(f)['rows'])
    for name,h in read(out/(panel.upper()+'.json'))['receipts'].items():
        f=out/name;assert hash_file(f)==h;s=int(f.stem.split('-')[1])
        for k,v in read(f)['rows'].items():probes[k,s]=v['192']
    corrected=read(e/'EMISSION_AUDIT.json')['panels'][panel];tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    fixed=values[1].copy();x=[];arms=[];slots=[];groups=[]
    for j,s in enumerate(SEEDS):
        for i,k in enumerate(ids):
            ctrl=rr[k,s];a=3 if ctrl['raw']['action']=='STOP' else 1;v=fixed[j,i];v[:]=values[a,j,i]
            if opens[a,j,i]:
                r=prior[k];c=(scores[a,j,i]-.5*np.array(r['score'])).argmax();old=scores[a,j,i].argmax();d=lengths[i,c]-lengths[i,old]
                v+=[correct[i,c]-correct[i,old],d,d+r['submitted']]
            if k in corrected['rows']:v[1:]-=corrected['rows'][k][1]
            probe=probes.get((k,s))
            if not probe:continue
            if probe['phase'] in ('complete','boxed'):
                fixed[j,i]=probe['early'];continue
            q=bank[k]['question'];st=ctrl['original_state'];tail=tok.decode(ctrl['raw']['answer']['token_ids'][:192],skip_special_tokens=True)
            opts=q.rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
            ev=probe['evidence'] or {};witness=[int(ev.get(label,False)) for label in ('recent','repeated','terminal')]
            x.append(features(q,False)+state_features(st['text'],'STOP',opts)+state_features(tail,'STOP',opts)+witness)
            full=ref[j,i].copy();full[2]+=2*len(tok.encode(q,add_special_tokens=False).ids)
            arms.append([probe['early'],v.copy(),full]);slots.append((j,i));groups.append(k)
    return dict(x=np.array(x,float),arms=np.array(arms),slots=np.array(slots),groups=groups,fixed=fixed,ref=ref,ids=ids)


def fit(x,arms,indices):
    xx=x[indices];ave=xx.mean(0);sd=xx.std(0);sd[sd<1e-8]=1.
    diff=(arms[indices,1:]-arms[indices,:1]).astype(float);diff[:,:,1:]/=1024
    heads=[]
    for seed in range(5):
        rng=np.random.default_rng(104011+seed);bootstrap=rng.choice(len(xx),len(xx))
        m=Ridge(alpha=96).fit(((xx-ave)/sd)[bootstrap],diff[bootstrap].reshape(len(xx),6))
        heads.append(dict(coef=m.coef_.tolist(),bias=m.intercept_.tolist()))
    return dict(ave=ave.tolist(),sd=sd.tolist(),heads=heads)


def predict(m,x):
    z=np.clip((x-np.array(m['ave']))/m['sd'],-4,4)
    est=np.mean([z@np.array(h['coef']).T+h['bias'] for h in m['heads']],axis=0)
    return est.reshape(-1,2,3)


def choose(d,pred,price):
    util=pred[:,:,0]-price*pred[:,:,1];action=np.column_stack((np.zeros(len(pred)),util)).argmax(axis=1)
    arr=d['fixed'].copy();j,i=d['slots'].T;arr[j,i]=d['arms'][np.arange(len(pred)),action]
    return arr,action


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'stop-release/value';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),source=hash_file(e/'stop-release/SOURCE.json'),checkpoint=192,
        scope='Use only naturally emitted prefix text and question at token 192 of original STOP answers. Choose calibrated exit immediately, calibrated cap 512, or native complete answer. Never compute numerical suffix scores unless exiting. Charge both CPU prompt queries, all original requests and actual selected numeric readout. Five ridge heads fit paired utility/cost difference vs quick exit, using only additional270. Group seed replicas by question in five out-of-fold calibrations for generation price, target <=45% gen and <=100% total on BOTH seeds, highest worst accuracy gain then overall. Refit for original351. No transfer175/formal. Streaming resume assumed for replay, costs before made decision included.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    d=dataset(root,p,'source',e,bank);x=d['x'];cuts=np.array([int.from_bytes(sha256(('tail-value/'+k).encode()).digest()[:4],'big')%5 for k in d['groups']]);pred=np.zeros((len(x),2,3))
    for fold in range(5):
        test=cuts==fold;m=fit(x,d['arms'],~test);pred[test]=predict(m,x[test])
    grid=[];best=None
    for price in (0,.01,.025,.05,.1,.15,.2,.3,.4,.6,1,2,4):
        arr,a=choose(d,pred,price);t=arr.sum(axis=1);ref=d['ref'].sum(axis=1)
        rank=(max(0,(t[:,1]/(.45*ref[:,1])).max()-1,(t[:,2]/ref[:,2]).max()-1),-min(t[:,0]-ref[:,0]),-t[:,0].sum(),t[:,1].sum())
        grid.append(dict(price=price,totals=t.tolist()))
        if best is None or rank<best[0]:best=(rank,price)
    price=best[1];m=fit(x,d['arms'],np.ones(len(x),bool));frozen=register(out/'FROZEN.json',dict(registration=reg,price=price,model=m))
    source,ac=choose(d,pred,price);src=report(source,d['ref'])
    d2=dataset(root,p,'transfer',e,bank);v,ac2=choose(d2,predict(m,d2['x']),price);target=report(v,d2['ref'])
    counts=lambda ds,acts:[np.bincount(acts[ds['slots'][:,0]==j],minlength=3).tolist() for j in range(2)]
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=frozen,grid=grid,source_oof=src,transfer=target,
        action_order=['192','512','full'],source_actions=counts(d,ac),transfer_actions=counts(d2,ac2)))
    print(price,src['totals'],target['totals'])


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
