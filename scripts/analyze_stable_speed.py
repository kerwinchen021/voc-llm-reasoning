"""Regrade the fixed-order diagnostic and match its 64 questions to the original service."""
import argparse
from dataclasses import asdict
import json
import shutil

import numpy as np

from scripts.analyze_quality_speed import SEGMENTS,paired
from scripts.analyze_token004 import csv_rows
from scripts.audit_compare_study import require,digest
from scripts.audit_dense_stop import official
from scripts.audit_token004 import unpack,read
from scripts.quality_speed_design import BANK,MODEL,PRIVATE,STUDY,choose
from scripts.verify_study_source import verify
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl,write_json
from voc_controller.state import State


def analyze(reader_python,reader_path):
    stage='stable-speed';p=PRIVATE/stage;target=STUDY/stage;target.mkdir(exist_ok=True)
    alloc=read(STUDY/(stage+'-allocation.json'));s=read(p/'source.json')
    require(alloc['status']=='stopped' and alloc['within_cap'] and alloc['archive_verified'] and
            alloc['archive_sha256']==digest(p/'results.tar.gz') and s['source_commit']==alloc['source_commit']
            and s['archive_sha256']==alloc['bundle_sha256']==digest(p/'source.tar.gz'),'Unconfirmed archive or shutdown')
    for dep in (BANK/'manifest.json',BANK/'fresh128.jsonl',MODEL,STUDY/'STABLE_PROTOCOL.md'):
        require(s['file_sha256'][str(dep)]==digest(dep),'Changed frozen input')
    shutil.copyfile(p/'source.json',target/'SOURCE_BUNDLE.json')
    (target/'EXECUTED_SOURCE_COMMIT').write_text(s['source_commit']+'\n')
    provenance=verify(target);unpack(p/'results.tar.gz',p/'raw')
    raw=p/'raw';require((raw/'exit_code.txt').read_text().strip()=='0' and 'NVIDIA L4' in (raw/'hardware.csv').read_text(),'Incomplete run')
    reg=read(BANK/'manifest.json');require(digest('outputs/pinned-gsm8k/train.parquet')==reg['official_train_parquet_sha256'],'Unverified gold')
    ref=official(reader_python,reader_path,splits=('train',))['train'];bank=read_jsonl(BANK/'fresh128.jsonl')[:64]
    first=PRIVATE/'quality-speed'/'raw';prior=read_jsonl(first/'eager-first'/'batches.jsonl')
    prior=[b for b in prior if b['configuration']['policy']=='Fixed384']
    require(read(STUDY/'quality-speed'/'AUDIT.json')['status']=='passed' and len(prior)==8,'Prior comparison missing')
    suffixes={}
    for old in prior:
        for q in old['queries']:
            a=q['action_record'];cont=a['continuation']
            if a['answer']:
                finish=cont['finish_reason'] if cont else q['state']['finish_reason']
                suffixes[finish]=a['finalization_token_ids']
    head=read(MODEL);groups={};prep=[];metrics=[];physical=[]
    for seg in SEGMENTS:
        m=read(raw/seg/'manifest.json');mode=seg.split('-')[0]
        ids=list({'eager-first':range(4),'graph-all':range(8),'eager-last':range(4,8)}[seg])
        require(m['status']=='complete' and m['indices']==ids and m['source']==alloc['source_commit']
                and m['bank_sha256']==reg['cohort_sha256'] and m['head_sha256']==reg['head_sha256']
                and m['actual']['enforce_eager']==(mode=='eager') and not m['actual']['cache']
                and (mode=='eager' or m['actual']['cudagraph_mode']=='FULL_DECODE_ONLY'),'Profile changed')
        prep.append(dict(segment=seg,load_s=m['load_s'],warmup_s=m['warmup_s']))
        rows=read_jsonl(raw/seg/'batches.jsonl')
        policies=['Fixed384','QualityVoC'] if mode=='graph' else ['Fixed384']
        expected=[(i,pol) for i in ids for pol in (policies if i%2==0 else reversed(policies))]
        require([(b['block'],b['policy']) for b in rows]==expected,'Schedule changed')
        for b in rows:
            i=b['block'];pol=b['policy'];name='stable/'+mode+'/'+pol
            require(b['order']==[r['id'] for r in bank[8*i:8*i+8]]==[q['problem_id'] for q in b['queries']]
                    and b['grading_excluded'] and b['prefix_s']+b['controller_s']<=b['continuation_end_s']<=b['wall_seconds'],
                    'Changed block, subject order or clocks')
            adapted=[]
            for q in b['queries']:
                st=State.from_dict(q['state']);budget,score=choose(st,pol,head);answer=q['answer'];cont=q['continuation']
                record=ref[int(st.problem_id.rsplit(':',1)[1])]
                require(st.question==record['question'] and q['state_id']==st.id and q['seed']==derived_seed(42,st.id,'rollout:0')
                        and st.prefix_seed==42 and 0<len(st.reasoning)<=256 and st.remaining==5632 and q['budget']==budget
                        and ((score is None and q['risk'] is None) or (score is not None and abs(q['risk']-score)<1e-10))
                        and bool(cont)==bool(budget) and q['error'] is None,'Decision or seed mismatch')
                require(cont is None or 0<len(cont['token_ids'])<=budget,'Unverified continuation length')
                if answer:
                    original_end=cont['finish_reason'] if cont else st.finish_reason
                    require(q['suffix']==suffixes[original_end] and 0<len(answer['token_ids'])<=4096
                            and q['response_s']==b['wall_seconds'],'Changed final prefix, tokens or release clock')
                    grade=asdict(grade_answer(answer['text'],record['answer'].rsplit('####',1)[1].strip(),'numeric_v2'))
                    require(all(q[k]==v for k,v in grade.items()),'Official paired grade changed')
                else:
                    require(cont and cont['finish_reason']=='eos' and q['status']=='premature_eos' and not q['correct']
                            and q['response_s']==b['continuation_end_s'],'Unexpected missing answer')
                nt=len(st.reasoning)+sum(len(g['token_ids']) for g in (cont,answer) if g)
                require(nt==q['full_generated_tokens'],'All stages must enter the token ledger')
                adapted.append({**q,'decision':{'budget':budget},'latency_seconds':q['response_s'],
                                'action_record':dict(continuation=cont,answer=answer,prediction=q.get('prediction'))})
            groups.setdefault(name,[]).append(dict(block_index=i,queries=adapted,wall_seconds=b['wall_seconds']))
    groups['original/eager/Fixed384']=prior
    draws=np.random.default_rng(20261113).integers(8,size=(20000,8))
    comparisons={};discordant={}
    for name,rows in groups.items():
        require(len(rows)==8,'Incomplete comparison')
        qs=[q for b in rows for q in b['queries']];w=[b['wall_seconds'] for b in rows]
        metrics.append(dict(name=name,correct=sum(q['correct'] for q in qs),accuracy=np.mean([q['correct'] for q in qs]),
                            full_tokens=np.mean([q['full_generated_tokens'] for q in qs]),mean_response_s=np.mean([q['latency_seconds'] for q in qs]),
                            mean_batch_s=np.mean(w),p95_batch_s=np.quantile(w,.95),short_256=sum(q['decision']['budget']==256 for q in qs)))
        for b in rows:
            physical.append(dict(name=name,block=b['block_index'],wall_s=b['wall_seconds'],correct=sum(q['correct'] for q in b['queries'])))
    for c,r in [('stable/graph/QualityVoC','stable/eager/Fixed384'),('stable/graph/QualityVoC','original/eager/Fixed384'),
                ('stable/graph/QualityVoC','stable/graph/Fixed384'),('stable/graph/Fixed384','stable/eager/Fixed384'),
                ('stable/eager/Fixed384','original/eager/Fixed384')]:
        key=c+' vs '+r;comparisons[key],discordant[key]=paired(groups[c],groups[r],draws)
    result=dict(questions=64,fresh_distinct_across_both_studies=128,observed_only_repeated_subset=True,measurements=metrics,comparisons=comparisons,
                startup=prep,scope='Post-first-run fixed-order diagnosis. The chosen first half of the prior bank is fixed before serving.',
                bootstrap_draws=20000,paired_blocks=8)
    shutil.copyfile(p/'results.tar.gz',target/'results.tar.gz')
    write_json(target/'AUDIT.json',dict(status='passed',regraded_requests=192,physical_batches=24,source=provenance,
                                     archive_sha256=alloc['archive_sha256'],actual_tokens_recounted=True,policy_replayed=True))
    write_json(target/'RESULTS.json',result);write_json(target/'discordant.json',discordant)
    csv_rows(target/'measurements.csv',metrics);csv_rows(target/'batches.csv',physical)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reader-python');p.add_argument('--reader-path');a=p.parse_args()
    print(json.dumps(analyze(a.reader_python,a.reader_path)['measurements'],indent=2))
