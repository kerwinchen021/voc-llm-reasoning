"""Score each offered value using the question and exact operations on its given quantities."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

import freeze_abstention_budget as train
from audit_archived_prefix_allocation import groups
from audit_range_fallback import solve
from audit_source_equation_policy import body_features
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from reserve_next_author_numeric import numeric_options
from stochastic_voc import mathqa_validation_extension_online as legacy


def rows(body,options):
    vals=list(map(Fraction,options))
    bound=sorted(vals)
    numbers=train.program.quantities(body)[:10]
    relations=defaultdict(lambda:np.zeros(19))
    for i,a in enumerate(numbers):
        unary=(a,-a,abs(a),a*a,a/100,a*100,1/a if a else None)
        for j,v in enumerate(unary):
            if v in vals:
                relations[v][j]+=1
        for b in numbers[i+1:]:
            binary=(a+b,a-b,b-a,a*b,a/b if b else None,b/a if a else None,
                    100*a/b if b else None,100*b/a if a else None,(a+b)/2,
                    (a-b)/b if b else None,(b-a)/a if a else None,abs(a-b))
            for j,v in enumerate(binary,7):
                if v in vals:
                    relations[v][j]+=1
    data=[]
    for v in vals:
        gaps=[abs(float(v-w)) for w in vals if w!=v]
        data.append([bound.index(v)/4,np.sign(float(v)),np.log1p(abs(float(v))),
                     float(v.denominator==1),np.log1p(v.denominator),np.log1p(min(gaps)),
                     np.log1p(max(gaps)),float(abs(v) in (0,1,10,100)),len(numbers),
                     *np.log1p(relations[v])])
    return data


def run(root):
    p=study_dir(root)
    out=p/'candidate-arithmetic'
    out.mkdir(exist_ok=True)
    registration=register(out/'REGISTRATION.json',dict(
        code=hash_file(Path(__file__)),bank=hash_file(p/'formula-classes/SOURCE.json'),
        design='Only verified author-train bank, protected against the archived 896 plus earlier protected panels. Retain distinct all-numeric five-choice records. Inputs contain question, all offered values and exact simple unary/pair arithmetic; no answer positions, gold equations, native output or label features. Compare intrinsic value/menu-only, with 19 exact arithmetic indicators, and with 24 question-only SVD coordinates. Train histogram gradient boosting on author train only, fixed depth and iteration count. On the 256 archival source questions, calibrate one abstention cutoff on other four question-family folds against 48% generation and 100% total, fallback to Original70, pay tokenized question on all. Compare shared label-aware feasibility. No reserved inference. Report real CPU time separate from replay.'))
    raw=read(p/'REGISTRATION.json')
    ids,seeds=raw['training'],raw['seeds']
    data={v['id']:v for v in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    assert hash_file(train.MATHQA)==train.MATHQA_SHA
    with ZipFile(train.MATHQA) as z:
        author=json.loads(z.read('train.json'))
    gram=train.SOURCE.overlap.trigrams
    sig=train.program.source.exposure.signature
    protected=[train.stem(q['question']) for q in data.values()]
    blocked=set(map(sig,protected))
    initial=[i for i in read(p.parent.parent/'FROZEN.json')['program_bank_ids'] if sig(author[i]['Problem']) not in blocked]
    near=train.SOURCE.overlap.nearest({j:gram(v) for j,v in enumerate(protected)}, {i:gram(author[i]['Problem']) for i in initial})
    clean=[i for i in initial if near[i][1]<.85]
    assert len(clean)==read(p.parent/'AUDIT.json')['bank_size']
    stems=[];features=[];labels=[];bank=[];seen=set()
    for i in clean:
        r=author[i];opt=numeric_options(r['options']);key=r['correct'].strip().lower()
        if not opt or len(opt)!=5 or key not in opt:continue
        vs=[v[1] for v in opt.values()]
        if len(set(vs))!=5:continue
        # Repeated variants of an author template do not gain extra training weight.
        signature=sig(r['Problem'])
        if signature in seen:continue
        seen.add(signature);bank.append(i);stems.append(r['Problem'])
        features.append(rows(r['Problem'],vs));labels.extend(int(c==key) for c in opt)
    vector=TfidfVectorizer(analyzer=body_features,min_df=2)
    svd=TruncatedSVD(n_components=24,random_state=937)
    latent=svd.fit_transform(vector.fit_transform(stems))
    def combine(x,z):
        return np.c_[np.asarray(x).reshape(-1,len(x[0][0])), np.repeat(z,5,axis=0)]
    x=combine(features,latent)
    stems=[];xs=[];answers=[];menus=[]
    for k in ids:
        q=data[k];stem,menu=q['question'].rsplit(' Answer choices are ',1)
        opts=menu.removesuffix('. Give the numerical value.').split(', ')
        xs.append(rows(stem,opts));stems.append(stem);menus.append(opts)
        answers.append([Fraction(v)==Fraction(q['answer']) for v in opts])
    test=combine(xs,svd.transform(vector.transform(stems)))
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    def length(t):return len(tok.encode(t,add_special_tokens=False).ids)
    query=np.asarray([length(data[k]['question']) for k in ids])
    original=np.zeros((2,len(ids),3),int)
    ledger=read(p/'AUDIT.json')['receipts']
    for j,s in enumerate(seeds):
        for off in range(0,len(ids),8):
            f=p/f'{off//8:02d}-{s}.json';assert hash_file(f)==ledger[f.name]
            original[j,off:off+8]=[read(f)['rows'][k]['original'] for k in ids[off:off+8]]
    _,fold=groups(ids,data)
    reference=original.sum(axis=1)
    budget=reference[:,0]+1
    results={}
    for name,w in [('surface',9),('arithmetic',28),('with_text',x.shape[1])]:
        model=HistGradientBoostingClassifier(max_iter=100,learning_rate=.08,max_leaf_nodes=15,
                l2_regularization=2.,early_stopping=False,random_state=937)
        tick=perf_counter();model.fit(x[:,:w],labels);fit_secs=perf_counter()-tick
        tick=perf_counter();scores=model.predict_proba(test[:,:w])[:,1].reshape(-1,5);score_secs=perf_counter()-tick
        top=scores.argmax(axis=1);idx=np.arange(len(ids))
        margin=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
        right=np.array(answers)[idx,top]
        emitted=np.array([length(r'\boxed{'+menus[i][a]+'}') for i,a in enumerate(top)])
        immediate=np.c_[right,emitted,query+emitted]
        full=original.copy();full[:,:,2]+=query
        actual=full.copy();takes=np.zeros(len(ids),bool);cuts=[]
        for f in range(5):
            tr=fold!=f;ref=original[:,tr].sum(axis=1);best=None
            for cut in np.r_[np.inf,np.unique(margin[tr])]:
                selected=margin>=cut
                totals=np.where(selected[None,:,None],immediate[None],full)[:,tr].sum(axis=1)
                excess=max(0,(totals[:,1]/(.48*ref[:,1])).max()-1,(totals[:,2]/ref[:,2]).max()-1)
                rank=(excess,-min(totals[:,0]-ref[:,0]),-sum(totals[:,0]),sum(totals[:,1]))
                if best is None or rank<best[0]:best=(rank,cut)
            use=(fold==f)&(margin>=best[1]);actual[:,use]=immediate[use];takes|=use
            cuts.append(float(best[1]) if np.isfinite(best[1]) else None)
        totals=actual.sum(axis=1)
        oracle=solve(np.broadcast_to(immediate,full.shape),full,reference,budget)
        results[name]=dict(correct_all=int(right.sum()),adopted=int(takes.sum()),correct_adopted=int(right[takes].sum()),
            totals=totals.tolist(),oracle=oracle,fit_seconds=fit_secs,scoring_seconds=score_secs,cuts=cuts,
            passes=bool(np.all(totals[:,0]>=budget) and np.all(2*totals[:,1]<=reference[:,1]) and np.all(totals[:,2]<=reference[:,2])),
            predictions={k:[int(a),float(m)] for k,a,m in zip(ids,top,margin,strict=True)})
    atomic(out/'SOURCE.json',dict(registration=registration,source_only=True,author_count=len(bank),
        bank_hash=sha256(json.dumps(bank).encode()).hexdigest(),seeds=seeds,reference=reference.tolist(),results=results))
    print({k:[v['correct_all'],v['totals']] for k,v in results.items()})


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
