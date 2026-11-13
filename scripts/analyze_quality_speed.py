"""Regrade the 2x2 comparison and quantify runtime and controller effects separately."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.analyze_token004 import csv_rows
from scripts.audit_batch_study import trace_check
from scripts.audit_compare_study import digest, require
from scripts.audit_dense_stop import official
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.audit_joint_v2 import ledger
from scripts.audit_token004 import read,unpack
from scripts.measure_quality_speed import cell, WARMUP
from scripts.quality_speed_design import BANK, MODEL, POLICIES, PRIVATE, STUDY, choose
from scripts.verify_study_source import verify
from voc_controller.pipeline import read_jsonl,write_json
from voc_controller.state import State


SEGMENTS=('eager-first','graph-all','eager-last')
PAIRS=(('graph/QualityVoC','eager/Fixed384'),('graph/QualityVoC','graph/Fixed384'),
       ('graph/Fixed384','eager/Fixed384'),('eager/QualityVoC','eager/Fixed384'),
       ('graph/QualityVoC','eager/QualityVoC'))


def evaluate_raw(raw,gold,source):
    bank=read_jsonl(BANK/'fresh128.jsonl')
    head=read(MODEL)
    records={}
    maximum_trace_delay=0.
    startup=[]
    for segment in SEGMENTS:
        folder=raw/segment; manifest=read(folder/'manifest.json')
        mode=segment.split('-')[0]
        indices=list({'eager-first':range(8),'graph-all':range(16),'eager-last':range(8,16)}[segment])
        require(manifest['status']=='complete' and manifest['blocks']==indices and manifest['source']==source
                and manifest['profile']==mode and manifest['bank_sha256']==digest(BANK/'fresh128.jsonl')
                and manifest['head_sha256']==digest(MODEL) and manifest['warmup_sha256']==digest(WARMUP)
                and manifest['seed']==42 and manifest['model']=='Qwen/Qwen3-0.6B'
                and manifest['revision']=='c1899de289a04d12100db370d81485cdf75e47ca','Changed runtime inputs')
        runtime=manifest['runtime']['actual']
        require(runtime['vllm']=='0.11.2' and not runtime['cache'] and runtime['enforce_eager']==(mode=='eager')
                and (mode=='eager' or 'FULL' in runtime['cudagraph_mode']),'Changed execution')
        startup.append(dict(segment=segment,load_s=manifest['load_s'],warmup_s=manifest['warmup_s'],runtime=runtime))
        sealed=read_jsonl(folder/'sealed.jsonl')
        choices={(q['batch_id'],q['state_id']):q for q in sealed}
        batches=read_jsonl(folder/'batches.jsonl')
        order=[(i,p) for i in indices for p in (POLICIES if i%2==0 else tuple(reversed(POLICIES)))]
        require(len(batches)==len(order) and len(sealed)==len(choices)==len(batches)*8,'Incomplete physical segment')
        for (i,policy),b in zip(order,batches):
            name=mode+'/'+policy;bid=f'{mode}:{i}:{policy}';cfg=cell(mode,policy)
            qs=b['queries'];states=[State.from_dict(q['state']) for q in qs]
            require(b['status']=='complete' and not b['fixture_only'] and b['configuration']==cfg
                    and b['configuration_id']==cfg['configuration_id'] and b['batch_id']==bid and b['block_index']==i
                    and b['actual_batch_size']==b['requested_batch_size']==8 and b['gpu_count']==1
                    and b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines']
                    and [s.problem_id for s in states]==[r['id'] for r in bank[8*i:8*i+8]],'Mismatched batch')
            actual=[];replayed=[choose(s,policy,head) for s in states]
            for q,s,(budget,_) in zip(qs,states,replayed):
                decision=q['decision']
                choice=choices.pop((bid,s.id))
                require(choice['state']==q['state'] and choice['decision']==decision and choice['configuration_id']==cfg['configuration_id'],
                        'Pre-outcome decision differs')
                require(budget==decision['budget'] and decision['action_id']==('CONTINUE'+str(budget) if budget else 'STOP')
                        and decision['feature_index'] is None and decision['predictions'] is None
                        and max_numeric_difference(dict(policy=policy,risk=[v for _,v in replayed]),decision['joint_metadata'])<1e-10,
                        'Shortening or fallback does not reproduce')
                actual.extend(ledger(q,run_seed=42))
            maximum_trace_delay=max(maximum_trace_delay,trace_check(b,actual))
            check_grades(qs,[q['action_record'] for q in qs],gold,'numeric_v2')
            total=(datetime.fromisoformat(b['completed_at_utc'])-datetime.fromisoformat(b['admitted_at_utc'])).total_seconds()
            latencies=[q['latency_seconds'] for q in qs]
            require(abs(total-b['wall_seconds'])<.12 and max(latencies)<=b['wall_seconds']+1e-6
                    and min(latencies)+1e-6>=b['prefix_stage_wall_seconds']+b['controller_stage_wall_seconds']
                    and b['feature_stage']['gpu_forward_calls']==0,'Resource clock differs')
            records.setdefault(name,[]).append(b)
        require(not choices,'Unconsumed decisions')
    require(len(records)==4 and all(len(v)==16 for v in records.values()),'Incomplete 2x2 measurements')
    return records,dict(regraded_requests=512,physical_measurement_batches=64,distinct_fresh_questions=128,
                        maximum_trace_delay_s=maximum_trace_delay,load_and_warmup=startup,
                        decisions_replayed=True,token_ids_and_engine_trace_verified=True)


def paired(candidate,reference,sampled):
    n=len(candidate)
    wins=losses=same_prefix=same_sequence=same_prediction=0
    transitions=Counter();different=[];per_batch=[]
    for ca,rb in zip(candidate,reference):
        c,r=ca['queries'],rb['queries']
        correct=[];tokens=[];timing=[]
        for x,y in zip(c,r):
            require(x['problem_id']==y['problem_id'],'Pairing mismatch')
            win=x['correct'] and not y['correct'];loss=y['correct'] and not x['correct']
            wins+=int(win);losses+=int(loss)
            shared=x['state_id']==y['state_id'];same_prefix+=int(shared)
            def tokens_for(q):
                return [q['state']['reasoning'],*[(q['action_record'][k] or {}).get('token_ids') for k in ('continuation','answer')]]
            same_sequence+=int(shared and tokens_for(x)==tokens_for(y))
            same_prediction+=int(x['action_record'].get('prediction')==y['action_record'].get('prediction'))
            transitions[(y['decision']['budget'],x['decision']['budget'])]+=1
            if win or loss:
                different.append(dict(problem_id=x['problem_id'],candidate_correct=x['correct'],reference_correct=y['correct'],
                                same_checkpoint=shared,candidate_budget=x['decision']['budget'],reference_budget=y['decision']['budget']))
            correct.append([x['correct'],y['correct']]);tokens.append([x['full_generated_tokens'],y['full_generated_tokens']])
            timing.append([x['latency_seconds'],y['latency_seconds']])
        per_batch.append([np.mean(correct,axis=0),np.mean(tokens,axis=0),np.mean(timing,axis=0),[ca['wall_seconds'],rb['wall_seconds']]])
    v=np.asarray(per_batch);draw=v[sampled].mean(1);obs=v.mean(0)
    def estimate(value,samples):
        return dict(value=float(value),paired_block_95=np.quantile(samples,[.025,.975]).tolist())
    report=dict(questions=n*8,wins=wins,losses=losses,same_checkpoint=same_prefix,identical_generated_sequences=same_sequence,
                same_final_prediction=same_prediction,observed_no_reference_correct_loss=losses==0,
                budget_transitions={str(a)+' to '+str(b):c for (a,b),c in sorted(transitions.items())},
                accuracy_difference_pp=estimate(100*(obs[0,0]-obs[0,1]),100*(draw[:,0,0]-draw[:,0,1])))
    for j,key in ((1,'tokens_saved_percent'),(2,'response_time_saved_percent'),(3,'batch_time_saved_percent')):
        report[key]=estimate(100*(1-obs[j,0]/obs[j,1]),100*(1-draw[:,j,0]/draw[:,j,1]))
    q95=np.quantile(v[:,3,:],.95,axis=0);boot95=np.quantile(v[sampled,3,:],.95,axis=1)
    report['p95_batch_saved_percent']=estimate(100*(1-q95[0]/q95[1]),100*(1-boot95[:,0]/boot95[:,1]))
    report['throughput_ratio']=float(obs[3,1]/obs[3,0])
    return report,different


def report(reader_python,reader_path):
    stage='quality-speed';private=PRIVATE/stage;public=STUDY/stage
    public.mkdir(exist_ok=True)
    a=read(STUDY/(stage+'-allocation.json'));source=read(private/'source.json')
    require(a['status']=='stopped' and a['archive_verified'] and a['within_cap'] and
            digest(private/'results.tar.gz')==a['archive_sha256'] and source['source_commit']==a['source_commit']
            and digest(private/'source.tar.gz')==a['bundle_sha256']==source['archive_sha256'],'Archive changed')
    for name in (str(MODEL),str(BANK/'manifest.json'),str(BANK/'fresh128.jsonl'),str(WARMUP)):
        require(source['file_sha256'][name]==digest(name),'Unfrozen study input')
    shutil.copyfile(private/'source.json',public/'SOURCE_BUNDLE.json')
    (public/'EXECUTED_SOURCE_COMMIT').write_text(source['source_commit']+'\n')
    provenance=verify(public)
    raw=private/'raw'
    unpack(private/'results.tar.gz',raw)
    require((raw/'exit_code.txt').read_text().strip()=='0' and 'NVIDIA L4' in (raw/'hardware.csv').read_text(),'Incomplete GPU experiment')
    reg=read(BANK/'manifest.json')
    require(digest('outputs/pinned-gsm8k/train.parquet')==reg['official_train_parquet_sha256'],'Official labels changed')
    gold=official(reader_python,reader_path,splits=('train',))
    records,audit=evaluate_raw(raw,gold,source['source_commit'])
    audit.update(source=provenance,archive_sha256=a['archive_sha256'],status='passed')
    shutil.copyfile(private/'results.tar.gz',public/'results.tar.gz')
    write_json(public/'AUDIT.json',audit)
    measurements=[];clocks=[];paired_reports={};differences={}
    sampled=np.random.default_rng(20261113).integers(16,size=(20000,16))
    for name,rows in sorted(records.items()):
        q=[x for b in rows for x in b['queries']];wall=[b['wall_seconds'] for b in rows]
        counts=Counter(v['decision']['budget'] for v in q)
        measurements.append(dict(name=name,questions=len(q),correct=sum(x['correct'] for x in q),
            accuracy=float(np.mean([x['correct'] for x in q])),tokens=float(np.mean([x['full_generated_tokens'] for x in q])),
            mean_latency_s=float(np.mean([x['latency_seconds'] for x in q])),mean_batch_s=float(np.mean(wall)),
            p95_batch_s=float(np.quantile(wall,.95)),qps=8/float(np.mean(wall)),short_256=counts[256],anchor_384=counts[384],ended=counts[0]))
        for b in rows:
            clocks.append(dict(name=name,block=b['block_index'],wall_s=b['wall_seconds'],
                mean_response_s=np.mean([x['latency_seconds'] for x in b['queries']]),
                mean_tokens=np.mean([x['full_generated_tokens'] for x in b['queries']]),
                correct=sum(x['correct'] for x in b['queries']),prefix_s=b['prefix_stage_wall_seconds'],
                controller_s=b['controller_stage_wall_seconds']))
    for c,r in PAIRS:
        key=f'{c} vs {r}'
        paired_reports[key],differences[key]=paired(records[c],records[r],sampled)
    result=dict(primary=reg['primary'],reference=reg['previous_serving_reference'],new_questions=128,
        role='Prospectively frozen study on a fresh official-train holdout; project formal test bank unused',
        measurements=measurements,comparisons=paired_reports,bootstrap='20000 paired draws of the same 16 physical blocks',
        preparation=audit['load_and_warmup'])
    write_json(STUDY/'RESULTS.json',result);write_json(STUDY/'discordant.json',differences)
    csv_rows(STUDY/'measurements.csv',measurements);csv_rows(STUDY/'batches.csv',clocks)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reader-python');p.add_argument('--reader-path');a=p.parse_args()
    print(json.dumps(report(a.reader_python,a.reader_path)['measurements'],indent=2))
