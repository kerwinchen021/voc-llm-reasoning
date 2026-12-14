"""Predict whether a five-request verifier will fire, using author prompts only."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import re
import sys

import numpy as np
from sklearn.linear_model import Ridge
from transformers import AutoTokenizer
from audit_archived_prefix_allocation import groups
from audit_mathqa_paid_state_budget import features
from collect_sciq_word_reviews import register
from evaluate_rotated_option_adapter import incumbent,policy
import freeze_abstention_budget as old
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def descriptor(question):
    stem=question.rsplit(' Answer choices are ',1)[0];menu=options(question)
    numeric=np.array([float(Fraction(v.replace(',',''))) for v in menu]);ss=np.sort(numeric)
    scale=max(1.,np.max(np.abs(ss)));gaps=np.diff(ss)/scale
    # The feature dimension is the same for four and five actual choices.
    words=re.findall(r'[a-z]+',stem.lower())
    return features(question,False)+[len(menu),np.mean([len(v) for v in menu]),sum('/' in v for v in menu),sum('.' in v for v in menu),
        np.mean(ss<0),np.mean(ss==0),np.mean(ss%1==0),np.log1p(scale),ss.std()/scale,
        np.min(gaps),np.max(gaps),np.mean(gaps),np.std(gaps),sum(v in stem.split() for v in menu),
        *[int(w in words) for w in ('train','distance','integer','positive','number','meters','minute','hour','work','cost','interest','money','years','days','probability','area')]]


def fit(x,y):
    mean=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-6]=1
    m=Ridge(alpha=48.).fit(np.clip((x-mean)/sd,-5,5),y)
    return dict(mean=mean.tolist(),sd=sd.tolist(),weights=m.coef_.tolist(),bias=float(m.intercept_))


def predict(model,x):
    return np.clip((x-np.array(model['mean']))/model['sd'],-5,5)@model['weights']+model['bias']


def permitted(model,x,threshold):
    return np.ones(len(x),bool) if threshold is None else predict(model,x)>=threshold


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';ver=e/'option-adapter/verifier';teacher=ver/'evaluation';out=ver/'purchase';out.mkdir(exist_ok=True)
    a=read(teacher/'AUDIT.json');fr=read(teacher/'FROZEN.json');assert fr['winner']=='adapted'
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),teacher=hash_file(teacher/'AUDIT.json'),teacher_cut=fr['cut'],
        scope='Use the 598 already scored author validation questions as development for a separate pre-query gate. Train on four family folds. Target is log1p(frozen teacher margin), no answer labels. '
        'In the fifth fold, retain at least 97.5% of author examples where the teacher would accept; if fewer than 8 such examples use always-query. Threshold chosen only by ranks among calibration positives. '
        'Predict before physically submitting any candidate query, using only stem and displayed numeric options after prior two symbolic lookups. If skip, take unmodified incumbent. '
        'Report all previous exposed MathQA groups including costs and misses, no new formal validation.'))
    rows={}
    for name,h in a['receipts'].items():
        if name.startswith('pilot-adapted-') or name.startswith('held-rest-'):
            f=teacher/name;assert hash_file(f)==h;rows.update(read(f)['rows'])
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    keys=sorted(rows,key=int);assert len(keys)==598
    records={}
    for k in keys:
        q=author[int(k)];menu=old.numeric_options(q['options'])
        records[k]=dict(question=q['Problem']+' Answer choices are '+', '.join(v[0] for v in menu.values())+'. Give the numerical value.')
    _,fold=groups(keys,records);xx=np.array([descriptor(records[k]['question']) for k in keys])
    margin=np.array([rows[k]['margin'] for k in keys]);high=margin>=fr['cut'];cal=fold==0
    model=fit(xx[~cal],np.log1p(margin[~cal]));signal=predict(model,xx[cal]);positive=np.sort(signal[high[cal]])
    threshold=None
    if len(positive)>=8:threshold=float(positive[int(np.floor(.025*len(positive)))])
    allow=permitted(model,xx[cal],threshold)
    register(out/'FROZEN.json',dict(registration=reg,model=model,cut=threshold,n_train=int(sum(~cal)),n_cal=int(sum(cal)),
        cal_trigger=int(high[cal].sum()),cal_trigger_kept=int((allow&high[cal]).sum()),cal_probed=int(allow.sum())))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())};tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    results={}
    for panel,bench in a['panels'].items():
        ids,base,ref,eligible=incumbent(root,p,e,bank,panel);paid={}
        for name,h in a['receipts'].items():
            if name.startswith(panel+'-'):
                f=teacher/name;assert hash_file(f)==h;paid.update(read(f)['rows'])
        assert set(paid)==eligible
        before,_=policy(ids,base,ref,paid,bank,tok,fr['cut']);assert before.sum(axis=1).tolist()==bench['result']['totals']
        order=list(paid);mask=permitted(model,np.array([descriptor(bank[k]['question']) for k in order]),threshold)
        subset={k:paid[k] for k,yes in zip(order,mask,strict=True) if yes}
        after,adopted=policy(ids,base,ref,subset,bank,tok,fr['cut'])
        results[panel]=dict(n=len(ids),old_probes=len(paid),probes=len(subset),accepted=adopted['accepted'],
            missed=sorted(set(bench['changes']['ids'])-set(adopted['ids'])),result=report(after,ref),previous=before.sum(axis=1).tolist())
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),panels=results))
    print(len(positive),threshold,{k:(v['probes'],len(v['missed']),v['result']['totals']) for k,v in results.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
