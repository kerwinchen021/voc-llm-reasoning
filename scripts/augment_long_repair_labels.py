"""Measure a bounded long continuation on the same saved training prefixes."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,os,random,shutil,time
from scripts.audit_compare_study import digest,require
from scripts.collect_joint_v2 import action_results
from scripts.continuous_backend import ContinuousBackend
from scripts.dense_stop_design import REGISTRY
from scripts.extend_paired_repair_labels import aggregate
from scripts.joint_actions_v2 import SPECS,available
from scripts.paired_repair_lora import LONG_ACTIONS
from voc_controller.pipeline import initialize,read_jsonl,write_json
from voc_controller.state import State


def contexts(block):
    rows=[('uniform',r) for r in range(4)]+[('half_stop_long1536',0),('half_short_long1536',0)]
    random.Random(202611133000+block).shuffle(rows);return rows


def augment(package,config,output):
    package=Path(package);original=json.loads((package/'new-training-items.json').read_text());old=read_jsonl(package/'resource-batches.jsonl')
    manifest=json.loads((package/'manifest.json').read_text())
    require(manifest['status']=='complete' and manifest['uniform_label_repeats']==4 and len(original)==128,'Wrong four-repeat origin')
    check=aggregate(original,old,4)
    require(all(a['observed']==b['observed'] for a,b in zip(original,check)),'Original aggregate mismatch')
    cfg,spec,problems,backend,dst,m=initialize(config,output,'paired_repair_long_action_augmentation',None)
    reg=json.loads(REGISTRY.read_text());ids=[r['state']['problem_id'] for r in original]
    require(not backend.fixture_only and cfg.purpose=='development' and cfg.answer_budget==4096 and cfg.seeds==[42]
        and [p.id for p in problems]==ids and m['dataset']['sha256']==reg['cohort_sha256']['train128.jsonl'],'Changed training source or solver')
    m.update(source_script_sha256=digest(__file__),uniform_label_repeats=4,allowed_training_actions=list(LONG_ACTIONS),
        original_manifest_sha256=digest(package/'manifest.json'),original_batches_sha256=digest(package/'resource-batches.jsonl'),
        original_features_sha256=digest(package/'features.npy'),counts=dict(new_queries=0,new_batches=0,errors=0),
        prefix_regenerated=False,features_forwarded_again=False,serving_measurement=False,started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json',m);extra=[];started=time.perf_counter()
    with ContinuousBackend(backend) as adapter,(dst/'additional-batches.jsonl').open('x') as raw:
        for block in range(16):
            group=problems[8*block:8*(block+1)];states=[State.from_dict(r['state']) for r in original[8*block:8*(block+1)]]
            for kind,repeat in contexts(block):
                require(time.time()<int(os.environ['VOC_COLLECTION_DEADLINE']),'Protected long-label deadline')
                wanted=['CONTINUE1536' if kind=='uniform' or (i+block)%2 else 'STOP' if kind=='half_stop_long1536' else 'CONTINUE128' for i in range(8)]
                acts=[a if a in available(s) else 'STOP' for a,s in zip(wanted,states)];event=len(adapter.events)
                results,wall=action_results(adapter,group,states,acts,repeat);queries=[]
                for s,w,a,(row,latency,intervention) in zip(states,wanted,acts,results):
                    queries.append(dict(state=s.to_dict(),decision=dict(action_id=a,requested_action_id=w,action=SPECS[a][0],budget=SPECS[a][1],**intervention),
                        repeat=repeat,action_record=row,latency_seconds=latency,correct=row['correct']))
                b=dict(block_index=block,kind=kind,target_action_id='CONTINUE1536' if kind=='uniform' else None,repeat=repeat,queries=queries,
                    action_wall_seconds=wall,prefix_wall_seconds=0.,feature_stage=dict(wall_seconds=0.,gpu_forward_calls=0,
                        source='Saved identical training prefix/features; no repeated prefix or encoder execution claimed.'),engine_trace=adapter.events[event:])
                raw.write(json.dumps(b)+'\n');raw.flush();extra.append(b);m['counts']['new_queries']+=8;m['counts']['new_batches']+=1
            m.update(current_block=block,wall_s=time.perf_counter()-started);write_json(dst/'manifest.json',m)
            print(json.dumps(dict(block=block,**m['counts'])),flush=True)
    require(m['counts']==dict(new_queries=768,new_batches=96,errors=0),'Incomplete bounded-long sampling')
    combined=old+extra;items=aggregate(original,combined,4,actions=LONG_ACTIONS)
    (dst/'resource-batches.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined));write_json(dst/'new-training-items.json',items)
    shutil.copyfile(package/'features.npy',dst/'features.npy')
    m.update(status='complete',combined_counts=dict(queries=2560,batches=320),wall_s=time.perf_counter()-started,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),new_fitting_questions=0,
        scope='512 new uniform long-action outcomes plus256 actual mixed-context requests;1792 old requests reused.128 saved prefixes,4 paired seeds per eligible action. A larger action menu, not more independent questions.')
    write_json(dst/'manifest.json',m);return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('package','config','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(augment(a.package,a.config,a.output)['counts']))
