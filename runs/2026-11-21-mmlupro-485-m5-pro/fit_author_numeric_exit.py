"""Learn whether a previously rejected executable numerical option is trustworthy on author-train families."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import json
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
import freeze_abstention_budget as old
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
from measure_executable_candidates import retrieve
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file,MODEL
from stochastic_voc import mathqa_validation_extension_online as legacy


def build_features(candidates,i,stem,options,author):
    own=[v for v in candidates if v['index']==i];other=[v for v in candidates if v['index']!=i]
    first=max(own,key=lambda v:v['similarity']);sim=first['similarity'];rival=max((v['similarity'] for v in other),default=0.)
    value=Fraction(options[i]);numbers=old.program.quantities(stem);words=set(old.program.terms(stem));near=set(old.program.terms(author[first['source_index']]['Problem']))
    ops=Counter(c for c in first['trace'] if c in '+-*/')
    return [sim,rival,sim-rival,float(np.log1p(max(v['support'] for v in own))),len(own),len(other),
        len({v['index'] for v in other}),first['length'],len(numbers),len(words&near)/max(1,len(words|near)),
        float(value in numbers),float(value.denominator==1),float(value<0),*[ops[c] for c in '+-*/']]


def rank(rows,stem,opts,author,model):
    if not rows:return None
    indices=sorted({v['index'] for v in rows});x=np.array([build_features(rows,i,stem,opts,author) for i in indices]);z=(x-model['mean'])/model['sd']
    logits=np.clip(z,-5,5)@np.array(model['weights'])+model['bias'];j=int(logits.argmax());return indices[j],float(logits[j])


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'author-exit';out.mkdir(exist_ok=True)
    assert hash_file(old.MATHQA)==old.MATHQA_SHA
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),bank=hash_file(e/'DATA.json'),lexical=hash_file(e/'executable/FROZEN.json'),
        scope='Train an additional CPU-only executable-option exit on 1,600 hash-selected MathQA author train cases from the protected verified 3769-case bank, with five external retrieval indexes. Strict question separation by connected numeric-masked signature or >=.85 trigram similarity; each query retrieves only from four other folds. Deterministic calibration fold 0 held out of logistic fitting. Train only where existing lexical threshold rejects and executable candidates exist. Rank distinct returned options by CPU-only terms, support, similarity, length and program operations. Select widest calibration threshold at >=80% observed precision with at least 10 accepted or abstain. This is an author-program subset; outside validation, previous program-gate selection may differ. Freeze before applying to additional270 and prior351; add only where original trusted and lexical exits both declined. No new model calls. Report coverage even when threshold abstains.'))
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    archive={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())};stems=[old.stem(q['question']) for q in archive.values()]
    sig=old.program.source.exposure.signature;gram=old.SOURCE.overlap.trigrams;blocked=set(map(sig,stems));raw=[i for i in read(p.parent.parent/'FROZEN.json')['program_bank_ids'] if sig(author[i]['Problem']) not in blocked]
    nearest=old.SOURCE.overlap.nearest({i:gram(q) for i,q in enumerate(stems)},{i:gram(author[i]['Problem']) for i in raw})
    ids=[i for i in raw if nearest[i][1]<.85];assert len(ids)==3769
    names=[str(i) for i in ids];records={str(i):dict(question=author[i]['Problem']+' Answer choices are ') for i in ids}
    gids,fold=groups(names,records);fam=dict(zip(ids,gids.tolist(),strict=True));folds=dict(zip(ids,fold.tolist(),strict=True))
    wanted=[];seen=set()
    for i in sorted(ids,key=lambda i:sha256(('author-exit-v1/'+str(i)).encode()).digest()):
        if fam[i] in seen:continue
        seen.add(fam[i]);wanted.append(i)
        if len(wanted)==1600:break
    assert len(wanted)==1600
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')));encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    threshold=read(e/'executable/FROZEN.json')['threshold'];receipts={};cases={}
    for fold in range(5):
        path=out/f'author-{fold}.json';pool=[i for i in ids if folds[i]!=fold];test=[i for i in wanted if folds[i]==fold]
        assert not {fam[i] for i in test}.intersection(fam[i] for i in pool)
        if not path.exists():
            tick=perf_counter();bank,index=old.bank_index(author,pool);items={}
            for i in test:
                row=author[i];o=old.numeric_options(row['options']);opts=[v[0] for v in o.values()];stem=row['Problem']
                candidates,_=retrieve(stem+' Answer choices are '+', '.join(opts)+'. Give the numerical value.',bank,index,encode)
                if not candidates or max(c['similarity'] for c in candidates)>=threshold:continue
                label=list(o).index(row['correct'].strip().lower());items[str(i)]=dict(options=opts,gold=label,candidates=candidates)
            atomic(path,dict(registration=reg,n=len(test),rows=items,seconds=perf_counter()-tick))
        data=read(path);assert data['registration']==reg;receipts[path.name]=hash_file(path);cases.update({int(i):v for i,v in data['rows'].items()})
    x=[];y=[];w=[]
    for i,r in cases.items():
        if folds[i]==0:continue
        offered=sorted({v['index'] for v in r['candidates']})
        for c in offered:
            x.append(build_features(r['candidates'],c,author[i]['Problem'],r['options'],author));y.append(int(c==r['gold']));w.append(1/len(offered))
    scale=StandardScaler().fit(x,sample_weight=w);m=LogisticRegression(C=.5,max_iter=1000).fit(np.clip(scale.transform(x),-5,5),y,sample_weight=w)
    model=dict(weights=m.coef_[0].tolist(),bias=float(m.intercept_[0]),mean=scale.mean_.tolist(),sd=scale.scale_.tolist())
    calib=[]
    for i,r in cases.items():
        if folds[i]!=0:continue
        c,score=rank(r['candidates'],author[i]['Problem'],r['options'],author,model);calib.append((score,c==r['gold']))
    calib.sort(reverse=True);good=0;cut=None;n_cal=0
    for n,(score,hit) in enumerate(calib,1):
        good+=hit
        if n>=10 and good/n>=.8 and (n==len(calib) or calib[n][0]!=score):cut=score;n_cal=n
    frozen=register(out/'FROZEN.json',dict(registration=reg,model=model,cut=cut,calibration_queries=sum(folds[i]==0 for i in wanted),candidates_calibration=len(calib),accepted=n_cal,correct=sum(hit for _,hit in calib[:n_cal]),training_queries=sum(folds[i]!=0 for i in wanted),training_candidate_questions=sum(folds[i]!=0 for i in cases),receipts=receipts))
    panels={}
    for panel in ('source','transfer'):
        reader=read(e/'executable'/(panel.upper()+'.json'));kept=[];all_new=[];old_n=0
        for name,h in reader['receipts'].items():
            file=e/'executable'/name;assert hash_file(file)==h
            for k,row in read(file)['rows'].items():
                cand=row['candidates']
                if not cand:continue
                if max(z['similarity'] for z in cand)>=threshold:old_n+=1;continue
                q=archive[k];stem,menu=q['question'].rsplit(' Answer choices are ',1);opts=menu.removesuffix('. Give the numerical value.').split(', ')
                c,score=rank(cand,stem,opts,author,model);correct=Fraction(opts[c])==Fraction(q['answer']);outcome=dict(id=k,choice=c,score=score,correct=correct)
                all_new.append(outcome)
                if cut is not None and score>=cut:kept.append(outcome)
        panels[panel]=dict(current_lexical=old_n,candidate_questions=len(all_new),unthresholded_correct=sum(v['correct'] for v in all_new),accepted=kept)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=frozen,panels=panels,calibration_curve=[[n,sum(hit for _,hit in calib[:n])] for n in (5,10,20,40,80) if n<=len(calib)]))
    print('calibration',n_cal,len(calib),'panels',[(s,len(v['accepted']),v['unthresholded_correct'],v['candidate_questions']) for s,v in panels.items()])


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
