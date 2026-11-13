"""Fit a small one-sided loss-risk head on paired 256/384 training prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest
from scripts.joint_value_v2 import rich_features
from scripts.token004_design import COHORT as LAST_COHORT, STUDY as LAST, exclusions
from voc_controller.pipeline import read_jsonl, write_json
from voc_controller.state import State, features


STUDY = Path('artifacts/quality-speed-20261113')
BANK = Path('examples/cohorts/quality-speed-20261113')
PRIVATE = Path('outputs/quality-speed-cloud')
MODEL = STUDY/'risk-head.json'
MODES = ('eager','graph')
POLICIES = ('Fixed384','QualityVoC')


def inputs(state):
    return np.r_[features(state),rich_features(state),len(state.prompt)/128]


def training_pairs():
    roots = [Path('artifacts')/p/'run'/role for p,roles in (
        ('global-gpu-study-20261110',('test','timing16')),('joint-voc-20261111',('test','timing8')),
        ('dense-stop-20261113',('timing8',))) for role in roles]
    roots.append(Path('outputs/token004-tail-cloud/development/raw/dev64'))
    rows, hashes, seen = [], {}, set()
    for root in roots:
        files=[root/('Fixed_'+str(b)+'_batch_8')/'batches.jsonl' for b in (256,384)]
        if not all(f.is_file() for f in files):
            continue
        groups=[]
        for file in files:
            hashes[str(file)]=digest(file)
            groups.append({q['problem_id']:q for b in read_jsonl(file) for q in b['queries']})
        short,anchor=groups
        for pid,q in anchor.items():
            if not pid.startswith('gsm8k:train:') or pid in seen or pid not in short or q['state_id']!=short[pid]['state_id']:
                continue
            if q['state']['finish_reason']!='length':
                continue
            state=State.from_dict(q['state'])
            fold=int(hashlib.sha256(pid.encode()).hexdigest()[:8],16)%4
            rows.append((pid,fold,inputs(state),int(q['correct'] and not short[pid]['correct']),
                         int(short[pid]['correct'] and not q['correct']),q['full_generated_tokens']-short[pid]['full_generated_tokens']))
            seen.add(pid)
    return rows,hashes


def fit(x,y):
    from scipy.optimize import minimize
    from scipy.special import expit
    center=x.mean(0);scale=np.maximum(.1,x.std(0))
    xx=np.c_[np.ones(len(x)),np.clip((x-center)/scale,-4,4)]
    def objective(w):
        logits=xx@w
        return (np.logaddexp(0,logits).sum()-y@logits+4*(w[1:]@w[1:]),
                xx.T@(expit(logits)-y)+np.r_[0,8*w[1:]])
    result=minimize(objective,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B')
    if not result.success:raise ValueError(result.message)
    return dict(center=center.tolist(),scale=scale.tolist(),weights=result.x.tolist())


def risk(x,model):
    z=np.clip((x-np.asarray(model['center']))/model['scale'],-4,4)
    logit=model['weights'][0]+z@model['weights'][1:]
    return 1/(1+np.exp(-np.clip(logit,-50,50)))


def train():
    rows,hashes=training_pairs(); x=np.asarray([r[2] for r in rows]); y=np.asarray([r[3] for r in rows])
    fold=np.asarray([r[1] for r in rows]);out=np.zeros(len(rows))
    for f in range(4):
        held=fold==f
        out[held]=risk(x[held],fit(x[~held],y[~held]))
    # A loss is specifically a Fixed384-correct question made wrong at 256.
    # Cut only below the first cross-fitted loss, at most the safest quarter of training examples.
    cutoff=float(min(np.quantile(out,.25),np.min(out[y==1],initial=1.)-1e-8))
    selected=out<=cutoff
    model=fit(x,y)
    model.update(short_budget=256,anchor_budget=384,risk_cutoff=cutoff,training_questions=len(rows),
                 training_losses=int(y.sum()),training_gains=sum(r[4] for r in rows),
                 crossfit_short_count=int(selected.sum()),crossfit_short_losses=int(y[selected].sum()),
                 crossfit_short_gains=sum(r[4] for r,ok in zip(rows,selected) if ok),
                 crossfit_selected_token_saving_sum=sum(r[5] for r,ok in zip(rows,selected) if ok),
                 source_sha256=hashes,split='official GSM8K train only',training_ids=[r[0] for r in rows])
    STUDY.mkdir(exist_ok=True,parents=True);write_json(MODEL,model)
    return {k:model[k] for k in ('training_questions','training_losses','training_gains','risk_cutoff','crossfit_short_count','crossfit_short_losses','crossfit_short_gains')}


def choose(state,policy,head):
    if state.finish_reason!='length': return 0,None
    if policy=='Fixed384': return 384,None
    if policy!='QualityVoC':raise ValueError('Unregistered speed policy')
    score=float(risk(inputs(state),head))
    return (256 if score<=head['risk_cutoff'] else 384),score


def prepare(reader_python=None, reader_path=None):
    from scripts.audit_dense_stop import official
    if (BANK/'manifest.json').exists():raise ValueError('Question bank already registered')
    ids,text=exclusions()
    for p in LAST_COHORT.glob('*.jsonl'):
        for r in read_jsonl(p):
            ids.add(r['id']);text.add(' '.join(r['question'].split()))
    ids.update(json.loads(MODEL.read_text())['training_ids'])
    source=Path('outputs/pinned-gsm8k/train.parquet')
    official_hash=json.loads(Path('examples/cohorts/frozen-dense-confirm-20261113/manifest.json').read_text())['dataset_sha256']['train']
    if digest(source)!=official_hash:raise ValueError('Unrecognized training snapshot')
    pool=[]
    for i,r in enumerate(official(reader_python,reader_path,splits=('train',))['train']):
        pid=f'gsm8k:train:{i}';key=' '.join(r['question'].split())
        if pid in ids or key in text:continue
        pool.append((hashlib.sha256(('quality-speed-v1:'+pid+':'+key).encode()).hexdigest(),dict(id=pid,question=r['question'],
                     answer=r['answer'].rsplit('####',1)[1].strip(),grader='numeric_v2')))
        text.add(key)
    chosen=[r for _,r in sorted(pool)[:128]]
    if len(chosen)!=128:raise ValueError('Insufficient new questions')
    BANK.mkdir(parents=True)
    bank=BANK/'fresh128.jsonl';bank.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen))
    previous=json.loads((LAST/'CLEANUP.json').read_text())
    result=dict(questions=128,question_order='registered consecutive blocks of eight',cohort_sha256=digest(bank),
                official_train_parquet_sha256=official_hash,head_sha256=digest(MODEL),seed=42,primary='graph/QualityVoC',
                same_backend_control='graph/Fixed384',previous_serving_reference='eager/Fixed384',profiles=list(MODES),
                policy_order='Fixed384 first on even blocks, QualityVoC first on odd blocks',
                engine_order=['eager:first8','graph:first8','graph:last8','eager:last8'],warmup_questions='separate old train timing8',
                budget_start=previous['cumulative_planning_usd'],budget_incremental_cap=3.,
                cumulative_cap=json.loads((LAST_COHORT/'manifest.json').read_text())['new_stage_hard_limit_usd'],
                acceptance='Zero previously-correct questions lost. Report every gain, loss, and paired mean/P95 batch and individual response clock.')
    write_json(BANK/'manifest.json',result)
    return {k:result[k] for k in ('questions','cohort_sha256','head_sha256','budget_start','cumulative_cap')}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('train','prepare'))
    p.add_argument('--reader-python');p.add_argument('--reader-path');a=p.parse_args()
    print(json.dumps(train() if a.task=='train' else prepare(a.reader_python,a.reader_path),indent=2))
