"""Fit a small stopping table conditioned only on the current original Q action."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer
import audit_archived_math_concordance as archive
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer

CAPS=('224','384','416','448','full')
ACTIONS=('STOP','CONTINUE','VERIFY','RESTART')


def fit(cost,ref,trust,actions,mask,conditional):
    # cost: options x seeds x questions x metrics; trusted rows already identical across options.
    full=ref[:,mask].sum(axis=1)
    fixed=cost[0][:,mask&trust].sum(axis=1)
    states=np.arange(len(ACTIONS)) if conditional else np.array([0])
    bill=[]
    for a in states:
        use=(actions==a if conditional else np.ones_like(actions,bool)) & (mask&~trust)[None,:]
        bill.append((cost*use[None,:,:,None]).sum(axis=2))
    configs=np.array(list(product(range(len(CAPS)),repeat=len(states))))
    totals=np.broadcast_to(fixed,(len(configs),*fixed.shape)).copy()
    for g,b in enumerate(bill):totals+=b[configs[:,g]]
    excess=np.maximum(0,np.maximum((totals[:,:,1]/(.49*full[:,1])).max(axis=1)-1,
                                  (totals[:,:,2]/full[:,2]).max(axis=1)-1))
    order=np.lexsort((configs.sum(axis=1),totals[:,:,1].sum(axis=1),-totals[:,:,0].sum(axis=1),
                      -(totals[:,:,0]-full[:,0]).min(axis=1),excess))
    return configs[order[0]]


def run(root):
    p=study_dir(root);mixed=p/'mixed-budget';d=mixed/'margin';legacy=archive.legacy
    pre=register(d/'ACTION_REGISTRATION.json',dict(code=hash_file(Path(__file__)), source=hash_file(mixed/'SOURCE.json'),
        frontier=hash_file(d/'REGISTRATION.json'),caps=list(CAPS),actions=list(ACTIONS),
        scope='351 development questions. Keep trusted program actions fixed. For unresolved questions choose tail budget based solely on the real four-way Original70 decision already made at the shared initial state. Fit one fixed cap vs four action-specific caps; enumerate tables on other four question-family folds, cap training generation at 49% and total at original, then maximize worst-seed correct gain, summed correct, minimize generation. Both seeds and all rows of a question stay together. No intermediate option read on continued runs. Report all held totals, not a fresh validation result.'))
    if sys.argv[-1]=='--register':return
    source=read(mixed/'REGISTRATION.json');ids=source['order'];seeds=source['seeds'];n=len(ids)
    cheaper=set(source['cheap']);trust=np.array([k in cheaper for k in ids])
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in ids}
    actions=np.zeros((2,n),int);ref=np.zeros((2,n,3),int);cost=np.zeros((len(CAPS),2,n,3),int)
    pos={k:i for i,k in enumerate(ids)};tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    def length(t):return len(tok.encode(t,add_special_tokens=False))
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        batch=read(f);j=seeds.index(batch['seed'])
        for k,c,o in zip(batch['ids'],batch['arms']['candidate']['rows'],batch['arms']['original70']['rows'],strict=True):
            if k not in pos:continue
            i=pos[k];q=data[k];problem=Problem(k,q['question'],q['answer'],q['grader'])
            hit,g=legacy.regrade(o,problem);ref[j,i]=[hit,g,g+archive.submitted.inputs(o,q['question'],tok)[1]]
            if trust[i]:
                hit,g=legacy.regrade(c,problem);emit=length(r'\boxed{'+str(c['prediction'])+'}')
                cost[:,j,i]=[hit,g+emit,g+emit+length(q['question'])+archive.submitted.inputs(c,q['question'],tok)[1]]
            else:
                actions[j,i]=ACTIONS.index(o['raw']['action'])
                cost[-1,j,i]=ref[j,i]+[0,0,length(q['question'])]
    checks=[read(p/'native-tail/AUDIT.json'),read(d/'SOURCE.json')]
    unresolved=[k for k in ids if k not in cheaper]
    for j,s in enumerate(seeds):
        for off in range(0,len(unresolved),8):
            records=[]
            for src,audit in zip([p/'native-tail',d],checks,strict=True):
                f=src/f'{off//8:02d}-{s}.json';assert hash_file(f)==audit['receipts'][f.name]
                records.append(read(f)['rows'])
            for k in unresolved[off:off+8]:
                q=data[k];i=pos[k]
                for a,cap in enumerate(CAPS[:-1]):
                    v=records[0][k][cap] if a<2 else records[1][k]['actions'][cap]
                    cost[a,j,i]=[int(grade_answer(v['text'],q['answer'],q['grader']).correct),v['gen'],v['total']+length(q['question'])]
    base=read(mixed/'SOURCE.json');assert ref.sum(axis=1).tolist()==base['reference']
    for a,c in enumerate(CAPS):
        comp=base['fixed'].get('original' if c=='full' else c,checks[1]['by_cap'].get(c))
        assert cost[a].sum(axis=1).tolist()==comp
    fold=np.zeros(n,int)
    for subset in (~trust,trust):
        keys=[k for k,use in zip(ids,subset,strict=True) if use]
        _,fold[subset]=groups(keys,data)
    reports={};ix=np.random.default_rng(103313).integers(n,size=(10000,n))
    for conditional in (False,True):
        actual=ref.copy();tables=[];name='by_action' if conditional else 'single'
        for f in range(5):
            configs=fit(cost,ref,trust,actions,fold!=f,conditional)
            tables.append([CAPS[c] for c in configs])
            for j in range(2):
                ii=np.flatnonzero(fold==f)
                selected=configs[actions[j,ii]] if conditional else np.repeat(configs[0],len(ii))
                actual[j,ii]=cost[selected,j,ii]
        totals=actual.sum(axis=1);baseline=ref.sum(axis=1);ci=[]
        for j in range(2):
            ca=actual[j,ix].sum(axis=1);co=ref[j,ix].sum(axis=1)
            ci.append(np.quantile(np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])],[.025,.975],axis=0).T.tolist())
        reports[name]=dict(tables=tables,totals=totals.tolist(),paired95=ci,
            pass_both=bool(np.all(totals[:,0]>baseline[:,0]) and np.all(2*totals[:,1]<=baseline[:,1]) and np.all(totals[:,2]<=baseline[:,2])))
    atomic(d/'ACTION.json',dict(registration=pre,measured=hash_file(d/'SOURCE.json'),reference=base['reference'],
        source_only=True,seeds=seeds,counts={a:int(((actions==j)&~trust).sum()) for j,a in enumerate(ACTIONS)},results=reports))
    print(reports)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
