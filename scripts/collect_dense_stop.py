"""Four paired outcomes per restricted action on128 new fitting questions."""
from datetime import datetime,timezone
import argparse,json,os,random,time
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.collect_advantage import Features
from scripts.collect_joint_v2 import action_results
from scripts.continuous_backend import ContinuousBackend
from scripts.dense_stop_design import ACTIONS,REGISTRY
from scripts.joint_actions_v2 import SPECS,available
from scripts.measure_batch_voc import prefixes,persist_features
from voc_controller.pipeline import initialize,write_json


def contexts(block):
    rows=[('uniform',a,r) for r in range(4) for a in ACTIONS]
    rows += [('mixed_stop_short',None,0),('mixed_stop_mid',None,0)]
    random.Random(20261113+block).shuffle(rows);return rows


def collect(config,output):
    reg=json.loads(REGISTRY.read_text())
    def preflight(cfg,spec,problems):
        require(cfg.purpose=='development' and cfg.answer_budget==4096 and cfg.seeds==[42]
            and len(problems)==128 and spec['repeats']==4,'Changed paired-label protocol')
    cfg,spec,problems,backend,dst,m=initialize(config,output,'dense_stop_fitting',preflight)
    require(not backend.fixture_only and m['dataset']['sha256']==reg['cohort_sha256']['train128.jsonl'], 'Wrong new fitting bank')
    extractor=Features();vectors=[];items=[];start=time.perf_counter()
    m.update(source_script_sha256=digest(__file__),registry_sha256=digest(REGISTRY),
        frozen_encoder=extractor.metadata,uniform_label_repeats=4,resource_contexts_per_block=14,
        counts=dict(queries=0,batches=0,errors=0),started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json',m)
    try:
        with ContinuousBackend(backend) as adapter,(dst/'resource-batches.jsonl').open('x') as fh:
            for block in range(16):
                group=problems[8*block:8*(block+1)];states,prefix_s=prefixes(adapter,group);hidden,feature=extractor.extract(states)
                vectors.extend(hidden.copy());persist_features(dst/'features.npy',vectors)
                observed={s.id:{a:[] for a in ACTIONS if a in available(s)} for s in states}
                for kind,target,repeat in contexts(block):
                    require(time.time()<int(os.environ['VOC_COLLECTION_DEADLINE']),'Protected collection deadline')
                    wanted=([target]*8 if kind=='uniform' else ['STOP']*4+[
                        'CONTINUE128' if kind=='mixed_stop_short' else 'CONTINUE512']*4)
                    acts=[a if a in available(s) else 'STOP' for a,s in zip(wanted,states)]
                    begin=len(adapter.events);results,wall=action_results(adapter,group,states,acts,repeat);queries=[]
                    for s,w,a,(row,latency,intervention) in zip(states,wanted,acts,results):
                        queries.append(dict(state=s.to_dict(),decision=dict(action_id=a,requested_action_id=w,
                            action=SPECS[a][0],budget=SPECS[a][1],**intervention),repeat=repeat,
                            action_record=row,latency_seconds=latency,correct=row['correct']))
                        if kind=='uniform' and target in observed[s.id]:observed[s.id][target].append(row)
                    fh.write(json.dumps(dict(block_index=block,kind=kind,target_action_id=target,repeat=repeat,
                        queries=queries,action_wall_seconds=wall,prefix_wall_seconds=prefix_s,
                        feature_stage=feature,engine_trace=adapter.events[begin:]))+'\n');fh.flush()
                    m['counts']['queries']+=8;m['counts']['batches']+=1
                for s in states:
                    labels={}
                    for a,samples in observed[s.id].items():
                        require(len(samples)==4,'Missing paired outcomes')
                        labels[a]=[float(np.mean([r['correct'] for r in samples])),
                            float(np.mean([r['cost']['generated_tokens'] for r in samples])/1024),
                            float(np.mean([r['cost']['input_tokens_submitted'] for r in samples])/1024)]
                    items.append(dict(state=s.to_dict(),question_key=' '.join(s.question.split()),observed=labels))
                write_json(dst/'new-training-items.json',items);m.update(wall_s=time.perf_counter()-start,completed_blocks=block+1)
                write_json(dst/'manifest.json',m);print(json.dumps(dict(block=block,**m['counts'])),flush=True)
        require(m['counts']['queries']==1792 and len(items)==128,'Incomplete paired collection');m['status']='complete'
    except BaseException:m['status']='interrupted';raise
    finally:
        m.update(wall_s=time.perf_counter()-start,finished_at_utc=datetime.now(timezone.utc).isoformat());write_json(dst/'manifest.json',m)
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();collect(a.config,a.output)
