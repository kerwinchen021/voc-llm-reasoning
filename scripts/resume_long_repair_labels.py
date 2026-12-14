"""Complete only missing contexts after a sealed, stopped collection timeout."""
from pathlib import Path
from contextlib import nullcontext
import argparse,json,os,shutil,time
from scripts.audit_compare_study import digest,require
from scripts.augment_long_repair_labels import contexts
from scripts.collect_joint_v2 import action_results
from scripts.continuous_backend import ContinuousBackend
from scripts.dense_stop_design import REGISTRY
from scripts.extend_paired_repair_labels import aggregate
from scripts.joint_actions_v2 import SPECS,available
from scripts.paired_repair_lora import LONG_ACTIONS
from voc_controller.pipeline import initialize,read_jsonl,write_json
from voc_controller.state import State


def keys():
    return [(block,kind,repeat) for block in range(16) for kind,repeat in contexts(block)]


def completed_contexts(path):
    data=Path(path).read_bytes();require(data.endswith(b'\n'),'Preserve and reconcile torn raw record; never silently truncate it')
    rows=[json.loads(s) for s in data.splitlines()];actual=[(b['block_index'],b['kind'],b['repeat']) for b in rows]
    require(len(actual)==len(set(actual)) and actual==keys()[:len(actual)],'Do not replay, reorder or select parent contexts')
    require(80<=len(rows)<=96,'Recovery is restricted to a near-complete timed-out collection')
    return rows


def resume(package,parent,config,output):
    package,parent=Path(package),Path(parent);original=json.loads((package/'new-training-items.json').read_text())
    parent_rows=completed_contexts(parent/'additional-batches.jsonl');old=read_jsonl(package/'resource-batches.jsonl')
    require(len(original)==128 and len(old)==224,'Wrong original four-repeat bank')
    check=aggregate(original,old,4);require(all(x['observed']==y['observed'] for x,y in zip(original,check)),'Changed original labels')
    phase=json.loads((parent.parent/'augment-long-phase.json').read_text())
    require(phase['exit_code']==124 and (parent.parent/'exit_code.txt').exists(),'Only the fixed collection timeout is eligible')
    require(not (parent.parent/'test').exists(),'Never recover this branch after a fresh test')
    cfg,spec,problems,backend,dst,m=initialize(config,output,'paired_repair_missing_context_recovery',None)
    reg=json.loads(REGISTRY.read_text());ids=[r['state']['problem_id'] for r in original]
    require(not backend.fixture_only and cfg.purpose=='development' and cfg.answer_budget==4096 and cfg.seeds==[42]
        and [p.id for p in problems]==ids and m['dataset']['sha256']==reg['cohort_sha256']['train128.jsonl'],'Solver or bank changed')
    for b in parent_rows:
        states=[State.from_dict(r['state']) for r in original[b['block_index']*8:b['block_index']*8+8]]
        require(len(b['queries'])==8 and [q['state']['problem_id'] for q in b['queries']]==[s.problem_id for s in states]
            and all(State.from_dict(q['state']).id==s.id and q['repeat']==b['repeat']
                and q['action_record']['status'] in ('ok','invalid_answer','premature_eos') and q['action_record']['cost']['complete'] for q,s in zip(b['queries'],states)),
            'Incomplete or changed retained context')
    shutil.copyfile(parent/'additional-batches.jsonl',dst/'additional-batches.jsonl')
    m.update(uniform_label_repeats=4,allowed_training_actions=list(LONG_ACTIONS),source_script_sha256=digest(__file__),
        parent_batches_sha256=digest(parent/'additional-batches.jsonl'),original_manifest_sha256=digest(package/'manifest.json'),
        retained_parent_contexts=len(parent_rows),retained_parent_requests=len(parent_rows)*8,
        missing_contexts=[list(k) for k in keys()[len(parent_rows):]],counts=dict(new_queries=0,new_batches=0,errors=0),
        prefix_regenerated=False,features_forwarded_again=False,serving_measurement=False,
        interrupted_unpersisted_parent_context_may_have_executed=True,
        scope='Only contexts without a complete persisted parent record are completed. No completed record is replayed or selected by correctness. All earlier allocation time remains charged, including any interrupted in-flight attempt.')
    write_json(dst/'manifest.json',m);extra=list(parent_rows);started=time.perf_counter()
    context=ContinuousBackend(backend) if len(parent_rows)<96 else nullcontext(None)
    with context as adapter,(dst/'additional-batches.jsonl').open('a') as raw:
        for block,kind,repeat in keys()[len(parent_rows):]:
            require(time.time()<int(os.environ['VOC_COLLECTION_DEADLINE']),'Protected missing-context deadline')
            group=problems[block*8:block*8+8];states=[State.from_dict(r['state']) for r in original[block*8:block*8+8]]
            wanted=['CONTINUE1536' if kind=='uniform' or (i+block)%2 else 'STOP' if kind=='half_stop_long1536' else 'CONTINUE128' for i in range(8)]
            acts=[a if a in available(s) else 'STOP' for a,s in zip(wanted,states)];event=len(adapter.events)
            result,wall=action_results(adapter,group,states,acts,repeat);queries=[]
            for s,w,a,(row,latency,intervention) in zip(states,wanted,acts,result):
                queries.append(dict(state=s.to_dict(),decision=dict(action_id=a,requested_action_id=w,action=SPECS[a][0],budget=SPECS[a][1],**intervention),
                    repeat=repeat,action_record=row,latency_seconds=latency,correct=row['correct']))
            b=dict(block_index=block,kind=kind,target_action_id='CONTINUE1536' if kind=='uniform' else None,repeat=repeat,queries=queries,
                action_wall_seconds=wall,prefix_wall_seconds=0.,feature_stage=dict(wall_seconds=0.,gpu_forward_calls=0,
                    source='Saved identical training prefixes/features; no regenerated prefix/encoder charge claimed.'),engine_trace=adapter.events[event:])
            raw.write(json.dumps(b)+'\n');raw.flush();extra.append(b);m['counts']['new_queries']+=8;m['counts']['new_batches']+=1
            m.update(wall_s=time.perf_counter()-started,complete_contexts=len(extra));write_json(dst/'manifest.json',m)
            print(json.dumps(dict(complete_contexts=len(extra),retained=len(parent_rows),new=m['counts'])),flush=True)
    require(len(extra)==96 and m['counts']['new_queries']==8*(96-len(parent_rows)),'Missing-context recovery incomplete')
    combined=old+extra;items=aggregate(original,combined,4,actions=LONG_ACTIONS)
    (dst/'resource-batches.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined));write_json(dst/'new-training-items.json',items)
    shutil.copyfile(package/'features.npy',dst/'features.npy')
    m.update(status='complete',combined_counts=dict(queries=2560,batches=320),completed_long_contexts=96,new_fitting_questions=0,wall_s=time.perf_counter()-started)
    write_json(dst/'manifest.json',m);return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('package','parent','config','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(resume(a.package,a.parent,a.config,a.output)['counts']))
