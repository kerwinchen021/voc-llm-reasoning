"""Optional additional paired seeds on identical saved training prefixes.

This only runs inside a separately protected, explicitly launched study. It
never regenerates a fitting prefix or converts marginal accuracies into joint
labels, and it never allocates a cloud instance.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,os,random,shutil,time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.audit_joint_v2 import ledger
from scripts.audit_batch_study import trace_check
from scripts.collect_joint_v2 import action_results
from scripts.continuous_backend import ContinuousBackend
from scripts.dense_stop_design import ACTIONS,REGISTRY
from scripts.joint_actions_v2 import SPECS,available
from voc_controller.pipeline import initialize,read_jsonl,write_json
from voc_controller.state import State


def aggregate(original,batches,repeats,actions=None):
    byid={r['state']['problem_id']:r for r in original};samples={p:{} for p in byid}
    require(len(byid)==len(original),'Duplicate saved prefix')
    observed_actions={p:list(r['observed']) if actions is None else [a for a in actions if a in available(State.from_dict(r['state']))] for p,r in byid.items()}
    for b in batches:
        expected=[]
        for q in b['queries']:
            p=q['state']['problem_id'];require(p in byid and State.from_dict(q['state']).id==State.from_dict(byid[p]['state']).id,'Paired extension changed its prefix')
            expected+=ledger(q,repeat=b['repeat'],deployment=False)
            if b['kind']!='uniform':continue
            a=b['target_action_id'];require(a in (ACTIONS if actions is None else actions) and 0<=b['repeat']<repeats,'Changed paired extension action/seed')
            if a not in observed_actions[p]:continue
            require(q['decision']['action_id']==a,'Eligible extension intervention changed')
            row=samples[p].setdefault(a,{})
            require(b['repeat'] not in row,'Duplicate extension seed')
            row[b['repeat']]=[float(q['correct']),q['action_record']['cost']['generated_tokens']/1024,
                q['action_record']['cost']['input_tokens_submitted']/1024]
        trace_check(b,expected)
    result=[]
    for r in original:
        labels={}
        for a in observed_actions[r['state']['problem_id']]:
            rows=samples[r['state']['problem_id']].get(a,{})
            require(set(rows)==set(range(repeats)),'Incomplete actual extended labels')
            labels[a]=np.mean(list(rows.values()),axis=0).tolist()
        result.append({**r,'observed':labels})
    return result


def extend(package,config,output):
    package=Path(package);original=json.loads((package/'new-training-items.json').read_text())
    manifest=json.loads((package/'manifest.json').read_text());old=read_jsonl(package/'resource-batches.jsonl')
    require(manifest['status']=='complete' and manifest['uniform_label_repeats']==4 and len(original)==128,'Wrong original paired bank')
    original_check=aggregate(original,old,4)
    require(max(abs(a-b) for x,y in zip(original,original_check) for k in x['observed'] for a,b in zip(x['observed'][k],y['observed'][k]))<1e-10,'Original aggregates do not reproduce')
    cfg,spec,problems,backend,dst,m=initialize(config,output,'paired_repair_label_extension',None)
    reg=json.loads(REGISTRY.read_text());ids=[r['state']['problem_id'] for r in original]
    require(not backend.fixture_only and cfg.purpose=='development' and cfg.answer_budget==4096 and cfg.seeds==[42]
        and [p.id for p in problems]==ids and m['dataset']['sha256']==reg['cohort_sha256']['train128.jsonl'],'Changed extension bank/solver')
    m.update(source_script_sha256=digest(__file__),uniform_label_repeats=8,only_additional_repeats=[4,5,6,7],
        original_manifest_sha256=digest(package/'manifest.json'),original_batches_sha256=digest(package/'resource-batches.jsonl'),
        original_features_sha256=digest(package/'features.npy'),counts=dict(new_queries=0,new_batches=0,errors=0),
        prefix_regenerated=False,features_forwarded_again=False,serving_measurement=False,started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json',m);extra=[];start=time.perf_counter()
    with ContinuousBackend(backend) as adapter,(dst/'additional-batches.jsonl').open('x') as raw:
        for block in range(16):
            group=problems[8*block:8*(block+1)];states=[State.from_dict(r['state']) for r in original[8*block:8*(block+1)]]
            schedule=[(a,r) for r in range(4,8) for a in ACTIONS];random.Random(202611132000+block).shuffle(schedule)
            for target,repeat in schedule:
                require(time.time()<int(os.environ['VOC_COLLECTION_DEADLINE']),'Protected additional-label deadline')
                acts=[target if target in available(s) else 'STOP' for s in states];begin=len(adapter.events)
                results,wall=action_results(adapter,group,states,acts,repeat);queries=[]
                for s,a,(row,latency,intervention) in zip(states,acts,results):
                    queries.append(dict(state=s.to_dict(),decision=dict(action_id=a,requested_action_id=target,action=SPECS[a][0],budget=SPECS[a][1],**intervention),
                        repeat=repeat,action_record=row,latency_seconds=latency,correct=row['correct']))
                b=dict(block_index=block,kind='uniform',target_action_id=target,repeat=repeat,queries=queries,
                    action_wall_seconds=wall,prefix_wall_seconds=0.,feature_stage=dict(wall_seconds=0.,gpu_forward_calls=0,
                        source='Reuse original exact prefixes and frozen features for training only; no prefix/encoder charge fabricated.'),
                    engine_trace=adapter.events[begin:])
                raw.write(json.dumps(b)+'\n');raw.flush();extra.append(b);m['counts']['new_queries']+=8;m['counts']['new_batches']+=1
            m.update(wall_s=time.perf_counter()-start,current_block=block);write_json(dst/'manifest.json',m)
            print(json.dumps(dict(block=block,**m['counts'])),flush=True)
    require(m['counts']==dict(new_queries=1536,new_batches=192,errors=0),'Incomplete additional sampling')
    combined=old+extra;items=aggregate(original,combined,8)
    (dst/'resource-batches.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined));write_json(dst/'new-training-items.json',items)
    shutil.copyfile(package/'features.npy',dst/'features.npy')
    m.update(status='complete',combined_counts=dict(queries=3328,batches=416),wall_s=time.perf_counter()-start,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),new_fitting_questions=0,scope='1536 newly executed training requests plus1792 reused requests;128 saved prefixes,8 paired uniform repeats. Not a new question bank or a serving benchmark.')
    write_json(dst/'manifest.json',m);return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('package','config','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=extend(a.package,a.config,a.output);print(json.dumps(r['counts']))
