"""Train an early-exit rule on the disjoint source and apply its frozen weights on the prior panel."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from audit_archived_prefix_allocation import groups
from audit_checkpoint_numeric_evidence import evidence as integer_ratio_evidence
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer


ACTIONS=('384','448','full')
PRICES=(0,.025,.05,.1,.2,.4,.8,1.5,3.,6.,12.,24.,100.)


def evidence(text,stem,options):
    # Fraction accepts integer ratios directly. Reduce decimal numerators exactly first.
    def reduced(match):
        numerator, denominator = match.group().replace(",", "").split("/")
        return str(Fraction(numerator) / int(denominator)) if int(denominator) else " invalid "
    text = re.sub(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+/\d+(?![\w.]|,\d)", reduced, text)
    return integer_ratio_evidence(text,stem,options)


def native_features(raw,tokenizer,question,measured):
    stem,menu=question.rsplit(' Answer choices are ',1)
    options=list(map(Fraction,menu.removesuffix('. Give the numerical value.').split(', ')))
    r=raw['raw'];cont=(r.get('continuation') or {}).get('token_ids',[])
    def decode(x):return tokenizer.decode(x,skip_special_tokens=True)
    tail=decode(cont[:384])+'\n'+decode(r['answer']['token_ids'][:max(0,384-len(cont))])
    initial=decode(raw['original_state']['reasoning']);ev=evidence(tail,stem,options);start=evidence(initial,stem,options)
    score=np.array(measured['read']['scores']);a=int(score.argmax());sort=np.sort(score)
    text=tail.lower();last=text[-192:]
    cheap=[*(r['action']==k for k in ('STOP','CONTINUE','VERIFY','RESTART')),
        measured['phase']=='answer',min(len(cont),384)/384 if r['action']!='STOP' else 0.,
        len(stem)/1024,len(raw['original_state']['reasoning'])/256,len(tail)/2048,
        np.log1p(text.count('=')),np.log1p(text.count('?')),np.log1p(text.count('\n')),np.log1p(len(set(text.split()))),
        *[int(k in last) for k in ('answer','therefore','so ','wait','however','check','option',r'\boxed')],
        *ev[:,:6].max(axis=0),*ev[:,:6].mean(axis=0),*start[:,:6].max(axis=0)]
    rich=[sort[-1],sort[-1]-sort[-2],sort[-1]-sort[0],*ev[a,:7],*start[a,:7],
          (ev.argmax(axis=0)[:6]==a).sum()]
    return cheap,rich


def dataset(ids,owners,fetch,refs,bank,tok,seeds):
    n=len(ids);rewards=np.zeros((3,2,n,3),int);ref=np.zeros((2,n,3),int);bills=np.zeros((2,n,2),int)
    cheap=[];extra=[];jj=[];ii=[]
    for j,s in enumerate(seeds):
        for i,k in enumerate(ids):
            actions,v=fetch(k,s)
            for a,c in enumerate(ACTIONS):rewards[a,j,i]=actions[c]
            ref[j,i]=actions['original']
            if k in owners or v['read'] is None:continue
            x,y=native_features(refs[k,s],tok,bank[k]['question'],v)
            cheap.append(x);extra.append(y);jj.append(j);ii.append(i)
            r=v['read'];bills[j,i]=[r['generated'],r['submitted']+r['generated']]
    return dict(ids=ids,mask=np.array([k in owners for k in ids]),ref=ref,rewards=rewards,bills=bills,
                x=np.asarray(cheap),extra=np.asarray(extra),j=np.array(jj),i=np.array(ii))


def fit(x,y,group):
    scale=StandardScaler().fit(x);z=np.clip(scale.transform(x),-4,4)
    unique=np.unique(group);coef=[];bias=[]
    for k in range(5):
        counts=Counter(np.random.default_rng(2297+k).choice(unique,len(unique)))
        estimator=Ridge(alpha=32).fit(z,y,sample_weight=[counts[g] for g in group])
        coef.append(estimator.coef_.tolist());bias.append(estimator.intercept_.tolist())
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=coef,bias=bias)


def predict(model,x):
    z=np.clip((x-model['mean'])/model['scale'],-4,4)
    return np.mean([z@np.array(w).T+b for w,b in zip(model['coef'],model['bias'],strict=True)],axis=0)


def design(data,paid):
    j,i=data['j'],data['i']
    metrics=data['rewards'].copy()
    if paid:metrics[1:,:,:,1:]+=data['bills'][None]
    delta=(metrics[1:,j,i]-metrics[0,j,i]).transpose(1,0,2).astype(float)
    delta[:,:,1:]/=1024
    x=np.c_[data['x'],data['extra']] if paid else data['x']
    return x,delta.reshape(len(i),6),metrics


def allocate(data,metrics,pred,price):
    r=pred.reshape(len(pred),2,3)
    util=np.c_[np.zeros(len(pred)),r[:,:,0]-price*r[:,:,1]]
    a=util.argmax(axis=1);j,i=data['j'],data['i']
    actual=metrics[0].copy();actual[j,i]=metrics[a,j,i]
    return actual,a


def report(actual,ref):
    sums=actual.sum(axis=1);b=ref.sum(axis=1);n=ref.shape[1]
    ix=np.random.default_rng(103313).integers(n,size=(10000,n));ci=[]
    for a,r in zip(actual,ref,strict=True):
        ca=a[ix].sum(axis=1);cr=r[ix].sum(axis=1)
        ci.append(np.quantile(np.c_[100*(ca[:,0]-cr[:,0])/n,100*(1-ca[:,1:]/cr[:,1:])],[.025,.975],axis=0).T.tolist())
    return dict(totals=sums.tolist(),reference=b.tolist(),paired95=ci,
        meets=bool(np.all(sums[:,0]>b[:,0]) and np.all(2*sums[:,1]<=b[:,1]) and np.all(sums[:,2]<=b[:,2])))


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';out=mix/'extra-source'
    pre=register(out/'FIT_REGISTRATION.json',dict(code=hash_file(Path(__file__)),source=hash_file(out/'REGISTRATION.json'),
        prior=hash_file(mix/'margin/PAIRED.json'),actions=list(ACTIONS),prices=list(PRICES),
        scope='Train only on the separate extra-source families. At 384, always keep closed answers and trusted program results. Else choose 384,448,or full Original70. Compare no likelihood read vs paid actual read on each open state. Five grouped folds on additional source produce validation predictions for the calibration of paid mode and generation price; choose least budget excess (49% generation, 100% total), worst seed gain, total correct then gen. Five group-bootstrap ridge heads, alpha32. Freeze weights and price before applying to the previous 351 development questions. Source tuning estimate is not independent; neither old 351 nor additional historical archive is formal. Reserved transfer and formal prompts excluded.'))
    if sys.argv[-1]=='--register':return
    src=read(out/'SOURCE.json');plan=read(out/'REGISTRATION.json');seeds=src['seeds']
    keys=plan['hard']+plan['trusted'];previous=read(mix/'REGISTRATION.json')
    evaluation=previous['order'];assert set(keys).isdisjoint(evaluation)
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in set(keys+evaluation)}
    refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        for r in read(f)['arms']['original70']['rows']:
            if r['problem_id'] in data:refs[r['problem_id'],r['seed']]=r
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    source_rows={}
    for name,h in src['receipts'].items():
        f=out/name;assert hash_file(f)==h
        s=int(f.stem.split('-')[-1]);source_rows.update({(k,s):r for k,r in read(f)['rows'].items()})
    def source_fetch(k,s):
        r=source_rows[k,s];return r['actions'],r['calls'].get('384')
    source=dataset(keys,set(plan['trusted']),source_fetch,refs,data,tok,seeds)
    for j,s in enumerate(seeds):assert source['ref'][j].sum(axis=0).tolist()==src['totals'][str(s)]['original']
    fgroup,fold=groups(keys,data);fopen=fold[source['i']];best=None
    for paid in (False,True):
        x,y,metrics=design(source,paid);pred=np.empty(y.shape)
        for f in range(5):
            tr=fopen!=f;te=~tr
            pred[te]=predict(fit(x[tr],y[tr],fgroup[source['i'][tr]]),x[te])
        for price in PRICES:
            actual,actions=allocate(source,metrics,pred,price)
            a=actual.sum(axis=1);b=source['ref'].sum(axis=1)
            excess=max(0,(a[:,1]/(.49*b[:,1])).max()-1,(a[:,2]/b[:,2]).max()-1)
            rank=(excess,-min(a[:,0]-b[:,0]),-sum(a[:,0]),sum(a[:,1]),int(paid))
            if best is None or rank<best[0]:best=rank,paid,price,actual
    _,paid,price,actual=best
    x,y,_=design(source,paid)
    model=dict(registration=pre,training=hash_file(out/'SOURCE.json'),paid=paid,price=price,heads=fit(x,y,fgroup[source['i']]),
               source_calibration=report(actual,source['ref']))
    frozen=register(out/'FROZEN.json',model)
    model=read(out/'FROZEN.json')
    # Construct deployment metrics on the already exposed development panel only after model freeze.
    site=Path(__file__).resolve().parents[2]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
    payload=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    assert payload['receipt']==hash_file(mix/'margin/SOURCE.json') and evaluation==[q['id'] for q in payload['items']]
    dev_rows={q['id']:q for q in payload['items']};raw384={}
    for name,h in read(p/'native-tail/AUDIT.json')['receipts'].items():
        f=p/'native-tail'/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
        raw384.update({(k,s):r['384'] for k,r in read(f)['rows'].items()})
    def dev_fetch(k,s):
        q=dev_rows[k];r=q['seeds'][str(s)]
        metrics={c:r['caps'][c]['value'] for c in ACTIONS[:2]};metrics['original']=r['original']
        metrics['full']=metrics['384'] if q['trusted'] else (np.array(r['original'])+
                    [0,0,len(tok.encode(q['question'],add_special_tokens=False).ids)]).tolist()
        return metrics,raw384.get((k,s))
    dev=dataset(evaluation,set(previous['cheap']),dev_fetch,refs,data,tok,seeds)
    x,_,metrics=design(dev,model['paid'])
    actual,picks=allocate(dev,metrics,predict(model['heads'],x),model['price'])
    result=report(actual,dev['ref'])
    atomic(out/'TRANSFER.json',dict(frozen=frozen,source_only=True,development_n=len(evaluation),seeds=seeds,
            actions=np.bincount(picks,minlength=3).tolist(),result=result))
    print(frozen,model['paid'],model['price'],model['source_calibration']['totals'],result['totals'])


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
