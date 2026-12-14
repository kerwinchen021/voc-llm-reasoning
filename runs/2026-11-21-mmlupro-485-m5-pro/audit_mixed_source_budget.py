"""Calibrate the remaining generation budget after accounting for the historical symbolic branch."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer

from audit_archived_prefix_allocation import groups,train_score
import audit_archived_math_concordance as archive
from collect_sciq_word_reviews import register
import freeze_abstention_budget as train
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer

TRUSTED=('existing','expanded')
ACTIONS=('cascade','original','96','224','384')


def run(root):
    p=study_dir(root);out=p/'mixed-budget';out.mkdir(exist_ok=True)
    legacy=archive.legacy;parent=read(p/'REGISTRATION.json');hard=parent['training'];seeds=parent['seeds']
    roster=legacy.ROOT/'cohort896.jsonl';program=legacy.ROOT/'PROGRAM_DECISIONS.json'
    data={q['id']:q for q in map(json.loads,roster.read_text().splitlines())}
    routes=read(program)['programs'];all_ids=sorted(data)
    labels,_=groups(all_ids,data);family=dict(zip(all_ids,labels,strict=True))
    counts=Counter(v[0] for v in routes.values())
    exclude=set(hard+parent['transfer']+read(p.parent/'draft64/REGISTRATION.json')['ids'])
    used={family[k] for k in exclude}
    target=round(len(hard)*sum(counts[a] for a in TRUSTED)/sum(n for a,n in counts.items() if a not in TRUSTED))
    cheap=[]
    for k in sorted(all_ids,key=lambda k:sha256(('mixed-program-source/v1/'+k).encode()).digest()):
        if routes[k][0] in TRUSTED and family[k] not in used:
            cheap.append(k);used.add(family[k])
        if len(cheap)==target:break
    assert len(cheap)==target and set(cheap).isdisjoint(exclude)
    ids=hard+cheap;n=len(ids);h=len(hard)
    pre=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),roster=hash_file(roster),routes=hash_file(program),
        source=hash_file(p/'REGISTRATION.json'),tail=hash_file(p/'native-tail/AUDIT.json'),order=ids,cheap=cheap,seeds=seeds,
        archive_route_counts=dict(counts),scope='The 256 source questions were selected only from existing/expanded abstentions. Add hash-selected distinct trusted families in the historical question-level proportion, excluding prior 64, source and reserved 128 families. Both seeds remain paired. Compare fixed remaining actions and a five-fold question-only router after paying symbolic query. Trusted answers and archived costs conserved. For unresolved questions pay CPU-equivalent query on every path; cascade includes its actual originally selected route (including weak projection), native alternatives use Original70 trajectories and actual partial-context numerical read. Choose price on four training folds (48% generation, total <= Original70); report held outcomes, clamp-free uncertainty, no formal claim. No transfer readouts or new end-to-end timing.'))
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    pos={k:i for i,k in enumerate(ids)};ns=len(seeds)
    rewards=np.zeros((len(ACTIONS),ns,n,3),int);ref=np.zeros((ns,n,3),int)
    paid_query=np.array([len(tok.encode(data[k]['question'],add_special_tokens=False)) for k in ids])
    archive_audit=read(legacy.OUTPUT/'AUDIT.json');seen=set()
    for name,digest in archive_audit['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==digest
        batch=read(f);j=seeds.index(batch['seed'])
        for k,c,o in zip(batch['ids'],batch['arms']['candidate']['rows'],batch['arms']['original70']['rows'],strict=True):
            if k not in pos:continue
            i=pos[k];q=data[k];problem=Problem(k,q['question'],q['answer'],q['grader'])
            assert (j,k) not in seen and k==c['problem_id']==o['problem_id'];seen.add((j,k))
            def billed(r):
                correct,g=legacy.regrade(r,problem)
                tot=archive.submitted.inputs(r,q['question'],tok)[1]+g
                if r['route'] in legacy.PROGRAMS:
                    emit=len(tok.encode(r'\boxed{'+str(r['prediction'])+'}',add_special_tokens=False))
                    g+=emit;tot+=emit+paid_query[i]
                return np.array([correct,g,tot],int)
            ref[j,i]=billed(o)
            rewards[0,j,i]=billed(c)
            if i>=h:
                assert c['route'] in TRUSTED
                rewards[:,j,i]=rewards[0,j,i]
            else:
                assert c['route'] not in TRUSTED
                if c['route'] not in legacy.PROGRAMS:rewards[0,j,i,2]+=paid_query[i]
                rewards[1,j,i]=ref[j,i]+[0,0,paid_query[i]]
    assert len(seen)==ns*n
    base=read(p/'native-tail/AUDIT.json');assert ref[:,:h].sum(axis=1).tolist()==base['original']
    for j,s in enumerate(seeds):
        for off in range(0,h,8):
            f=p/'native-tail'/f'{off//8:02d}-{s}.json';assert hash_file(f)==base['receipts'][f.name]
            records=read(f)['rows']
            for i,k in enumerate(hard[off:off+8],off):
                q=data[k]
                for a,cap in enumerate(ACTIONS[2:],2):
                    v=records[k][cap];hit=grade_answer(v['text'],q['answer'],q['grader']).correct
                    rewards[a,j,i]=[hit,v['gen'],v['total']+paid_query[i]]
    fold=np.empty(n,int)
    for part in (slice(0,h),slice(h,n)):
        partids=ids[part];_,fold[part]=groups(partids,data)
    feats=np.asarray([np.r_[train.prompt_features(data[k]['question']),
                      routes[k][0]=='projected',routes[k][0]=='two_projected'] for k in hard])
    actual=rewards[0].copy();choices=np.zeros(h,int);prices=[]
    for f in range(5):
        tr=fold!=f;te=~tr
        # Learn the differences vs keeping the actual cascade, not the outcome of the original paper comparator.
        differences=(rewards[:,:,:h]-rewards[0,:,:h]).mean(axis=1).transpose(1,0,2).astype(float)
        differences[:,:,1:]/=1024
        predict=train_score(feats[tr[:h]],differences[tr[:h]].reshape(tr[:h].sum(),-1),np.flatnonzero(tr[:h]))
        d=predict(feats).reshape(h,len(ACTIONS),3)
        best=None
        for price in (0,.025,.05,.1,.15,.2,.3,.4,.6,.8,1.,1.5,2.,3.,5.,10.,100.):
            picked=(d[:,:,0]-price*d[:,:,1]).argmax(axis=1)
            trial=rewards[0].copy()
            for i,a in enumerate(picked):trial[:,i]=rewards[a,:,i]
            totals=trial[:,tr].sum(axis=1);base_tr=ref[:,tr].sum(axis=1)
            excess=max(0,(totals[:,1]/(.48*base_tr[:,1])).max()-1,(totals[:,2]/base_tr[:,2]).max()-1)
            score=(excess,-min(totals[:,0]-base_tr[:,0]),-sum(totals[:,0]),sum(totals[:,1]))
            if best is None or score<best[0]:best=score,price,picked
        prices.append(best[1]);choices[te[:h]]=best[2][te[:h]]
    for i,a in enumerate(choices):actual[:,i]=rewards[a,:,i]
    ix=np.random.default_rng(103313).integers(n,size=(10000,n));ci=[]
    for j in range(2):
        ca=actual[j,ix].sum(axis=1);co=ref[j,ix].sum(axis=1)
        ci.append(np.quantile(np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])],[.025,.975],axis=0).T.tolist())
    result=dict(registration=pre,source_only=True,seeds=seeds,n=n,trusted_n=target,
        reference=ref.sum(axis=1).tolist(),trusted_reference=ref[:,h:].sum(axis=1).tolist(),
        trusted=rewards[0,:,h:].sum(axis=1).tolist(),fixed={a:v.sum(axis=1).tolist() for a,v in zip(ACTIONS,rewards,strict=True)},
        routed=actual.sum(axis=1).tolist(),actions=dict(zip(ACTIONS,np.bincount(choices,minlength=len(ACTIONS)).tolist(),strict=True)),
        prices=prices,paired95=ci)
    atomic(out/'SOURCE.json',result);print(result,flush=True)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
