"""Test how well the numerical values in a partially observed native solution identify an answer."""
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer

NUMBER=re.compile(r'(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?![\w.]|,\d)')
CONCLUSION=re.compile(r'(?:thus|therefore|answer|result|total|equals|hence|gives|so\b)[^\n]{0,32}$',re.I)


def evidence(text,stem,options):
    observations={v:[] for v in options}
    for m in NUMBER.finditer(text):
        if m.end()==len(text):continue
        try:v=Fraction(m[0].replace(',',''))
        except ZeroDivisionError:continue
        if v in observations:observations[v].append((m.start(),text[max(0,m.start()-56):m.start()]))
    given={s.replace(',','') for s in NUMBER.findall(stem)}
    result=[]
    for v,hits in observations.items():
        tails=[prefix for _,prefix in hits]
        positions=[i/max(1,len(text)) for i,_ in hits]
        result.append([float(bool(hits)),np.log1p(len(hits)),max(positions,default=0),
                       sum(p>.75 for p in positions),sum(p.rstrip().endswith('=') for p in tails),
                       sum(bool(CONCLUSION.search(p)) for p in tails),int(str(v) in given),
                       float(v.denominator==1),np.log1p(abs(float(v))),
                       int(v in (0,1,100)),sum(p.rstrip().endswith(('+','-','*','/')) for p in tails)])
    return np.asarray(result)


def run(root):
    p=study_dir(root);tail=p/'native-tail';out=tail/'text-evidence';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)), measured=hash_file(tail/'AUDIT.json'),
        design='Only the 256 source questions. Start at the observed native gate, then cap 96 or 224. Identify each offered number in the complete historical prefix and only consumed native tokens, exclude terminal partial number. Compare text-only option ranking vs text plus physically measured numeric log-likelihood. Logistic ridge C=.1 trained on other questions. Inner question-held scores calibrate when to purchase complete original rather than emit a short answer, using 48% generation and no total increase. Text-only continuation shares native trajectory with zero numerical calls. Paid variant charges even discarded numerical read and emission. Report both seeds and closed-stage native answers. Never use future text as input.'))
    plan=read(p/'REGISTRATION.json');ids=plan['training'];seeds=plan['seeds'];n=len(ids)
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in ids}
    references={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        for row in read(f)['arms']['original70']['rows']:
            if row['problem_id'] in data:references[row['problem_id'],row['seed']]=row
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    def decode(v):return tok.decode(v,skip_special_tokens=True)
    def length(t):return len(tok.encode(t,add_special_tokens=False).ids)
    _,fold=groups(ids,data);fold=np.tile(fold,2);folds=np.unique(fold)
    orig=np.zeros((2*n,3),int)
    report={};ledger=read(tail/'AUDIT.json');source=read(p/'AUDIT.json')
    for cap in (96,224):
        base=orig.copy();features=[];gold=[];bills=[];emit=[];suffix=[];states=[]
        for j,s in enumerate(seeds):
            for off in range(0,n,8):
                name=f'{off//8:02d}-{s}.json'
                assert hash_file(tail/name)==ledger['receipts'][name] and hash_file(p/name)==source['receipts'][name]
                small=read(tail/name)['rows'];source_rows=read(p/name)['rows']
                for i,k in enumerate(ids[off:off+8],j*n+off):
                    q=data[k];a=small[k][str(cap)];ro=a['read']
                    base[i]=[int(grade_answer(a['text'],q['answer'],q['grader']).correct),a['gen'],a['total']]
                    orig[i]=source_rows[k]['original']
                    if ro is None:continue
                    r=references[k,s];raw=r['raw'];cont=(raw.get('continuation') or {}).get('token_ids',[])
                    stem,menu=q['question'].rsplit(' Answer choices are ',1)
                    texts=menu.removesuffix('. Give the numerical value.').split(', ');vs=list(map(Fraction,texts))
                    prefix=decode(r['original_state']['reasoning'])
                    last=decode(cont[:cap])+'\n'+decode(raw['answer']['token_ids'][:max(0,cap-len(cont))])
                    sig=np.c_[evidence(prefix,stem,vs),evidence(last,stem,vs)]
                    signals=np.asarray(ro['scores'])
                    features.append(np.c_[sig,signals,signals-signals.max()]);states.append(i)
                    gold.append([v==Fraction(q['answer']) for v in vs])
                    bills.append([ro['generated'],ro['generated']+ro['submitted']])
                    emit.append([length(r'\boxed{'+v+'}') for v in texts])
                    suffix.append([length(v+'}') for v in texts])
        assert base.reshape(2,n,3).sum(axis=1).tolist()==ledger['by_cap'][str(cap)]['totals']
        arr=np.asarray(features);idx=np.asarray(states);flag=fold[idx];truth=np.asarray(gold)
        costs=np.asarray(bills);canonical=np.asarray(emit);suffix=np.asarray(suffix);seq=np.arange(len(idx))
        for paid in (False,True):
            xx=arr if paid else arr[:,:,:-2]
            def predict(train,test):
                model=make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=500))
                model.fit(xx[train].reshape(-1,xx.shape[-1]),truth[train].ravel())
                return model.decision_function(xx[test].reshape(-1,xx.shape[-1])).reshape(-1,5)
            short=base.copy();routed=base.copy();counts=[];fold_cuts=[]
            for f in folds:
                tr=flag!=f;te=~tr;scores=np.zeros(truth.shape)
                scores[te]=predict(tr,te)
                for inner in folds:
                    if inner!=f:scores[flag==inner]=predict(tr&(flag!=inner),flag==inner)
                top=scores.argmax(axis=1);margin=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
                answer=base[idx].copy();answer[:,0]=truth[seq,top]
                full=orig[idx].copy()
                if paid:
                    answer[:,1:]+=(suffix[seq,top]-costs[:,0])[:,None]
                    full[:,1:]+=costs
                else:
                    answer[:,1:]+=canonical[seq,top,None]-costs
                best=None
                for cut in np.r_[-np.inf,np.unique(margin[tr]),np.inf]:
                    buy=margin<cut;trial=base.copy();trial[idx]=np.where(buy[:,None],full,answer)
                    mask=(fold!=f).reshape(2,n)[0]
                    totals=trial.reshape(2,n,3)[:,mask].sum(axis=1);ref=orig.reshape(2,n,3)[:,mask].sum(axis=1)
                    excess=max(0,(totals[:,1]/(.48*ref[:,1])).max()-1,(totals[:,2]/ref[:,2]).max()-1)
                    rank=(excess,-min(totals[:,0]-ref[:,0]),-sum(totals[:,0]),sum(totals[:,1]))
                    if best is None or rank<best[0]:best=rank,cut
                cut=best[1];buy=(margin<cut)&te
                short[idx[te]]=answer[te];routed[idx[te]]=answer[te];routed[idx[buy]]=full[buy]
                counts.append([int(np.sum(buy&(idx//n==j))) for j in range(2)])
                fold_cuts.append(str(cut))
            report[f'{cap}-'+('paid' if paid else 'text')]=dict(short=short.reshape(2,n,3).sum(axis=1).tolist(),
                routed=routed.reshape(2,n,3).sum(axis=1).tolist(),fold_purchases=counts,cuts=fold_cuts)
    atomic(out/'SOURCE.json',dict(registration=reg,seeds=seeds,reference=orig.reshape(2,n,3).sum(axis=1).tolist(),results=report))
    print(report)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
