"""Registered35-policy measurements and a resource-only on-policy calibration."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,random,time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_models import predict as gain_predict
from scripts.advantage_policy import plan as previous_plan
from scripts.collect_advantage import Features
from scripts.continuous_backend import ContinuousBackend
from scripts.dense_stop_design import OLD,REGISTRY,configurations
from scripts.dense_stop_policy import mean_values,plan
from scripts.joint_actions_v2 import available,REFERENCE,SPECS
from scripts.measure_batch_voc import persist_features
from scripts.measure_lora_study import measured
from scripts.train_advantage_voc import prior_values
from scripts.train_dense_stop import coherent
from voc_controller.pipeline import initialize,write_json


def select(cell,states,features,models,prefix_s,feature_s):
    family=cell['family'];values=resources=meta=None
    if family=='fixed':
        budgets=[cell['budget'] if s.finish_reason=='length' else 0 for s in states]
        aa=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    else:
        priors=prior_values([{'state':s.to_dict()} for s in states],features)
        if family=='previous':
            values=gain_predict(models['previous'],states,priors,hidden=features)
            aa,resources,meta=previous_plan(values,states,models['previous_cost'],cell['price'],prefix_seconds=prefix_s,feature_seconds=feature_s)
        else:
            values=coherent(gain_predict(models['head'],states,priors,hidden=features))
            if family=='confidence':
                aa=['STOP' if v['STOP']['probability']>=cell['threshold'] or REFERENCE not in available(s) else REFERENCE for s,v in zip(states,values)]
                meta=dict(policy='matched_new_head_confidence',threshold=cell['threshold'],fallback=False)
            else:
                if family=='mean_control':values=mean_values(values,models['means'])
                aa,resources,meta=plan(values,states,models['cost'],cell['price'],cell['objective'],prefix_s,feature_s)
        budgets=[SPECS[a][1] for a in aa]
    return aa,budgets,values,resources,meta


def evaluate(config,output,model,role,*,registry=REGISTRY,definitions=None):
    registry=Path(registry);reg=json.loads(registry.read_text());cfg,spec,problems,backend,dst,m=initialize(config,output,'dense_stop_measurement',None)
    n=len(problems);bank={'timing':'timing8.jsonl','calibration':'cal32.jsonl'}.get(role,f'test{n}.jsonl')
    require(role in ('timing','calibration','test') and n in ((8,) if role=='timing' else (32,) if role=='calibration' else (32,64))
        and not backend.fixture_only and m['dataset']['sha256']==reg['cohort_sha256'][bank]
        and m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Wrong frozen solver or registered cohort')
    model=Path(model);paths=dict(head=model/'head.json',cost=model/'resource-model.json',means=model/'mean-gains.json',
        previous=OLD/'model/head.json',previous_cost=OLD/'model/resource-model.json')
    models={k:json.loads(p.read_text()) for k,p in paths.items()};extractor=Features();cells=list(definitions if definitions is not None else configurations())
    if role=='calibration':cells=[c for c in cells if c['family']=='dense_stop' and c['objective']=='joint' and c['price'] in (.025,.12,.34)]
    random.Random(42).shuffle(cells);handles={};arrays={};counts=dict(queries=0,batches=0,errors=0)
    for c in cells:
        d=dst/c['name'];d.mkdir();handles[c['name']]={k:(d/(k+'.jsonl')).open('x') for k in ('states','batches')};arrays[c['name']]=[]
    m.update(configurations=sorted(cells,key=lambda c:c['configuration_id']),role=role,service_mode='continuous',
        source_script_sha256=digest(__file__),source_registry_sha256=digest(registry),model_sha256={k:digest(p) for k,p in paths.items()},
        upstream_weights_sha256=extractor.metadata['adapter_and_head_sha256'],counts=counts,
        evaluated_question_ids=[p.id for p in problems],started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json',m);start=time.perf_counter()
    try:
        with ContinuousBackend(backend) as adapter:
            for block in range(n//8):
                rotation=7*block%len(cells)
                for cell in cells[rotation:]+cells[:rotation]:
                    require(time.time()<int(__import__('os').environ['VOC_MEASUREMENT_DEADLINE']),'Protected measurement deadline')
                    name=cell['name'];out=handles[name]
                    def save_choice(row):out['states'].write(json.dumps(row)+'\n');out['states'].flush()
                    def save_features(v):
                        first=len(arrays[name]);arrays[name].extend(v.copy());persist_features(dst/name/'features.npy',arrays[name]);return list(range(first,first+len(v)))
                    b=measured(adapter,problems[8*block:8*(block+1)],cell,models,extractor,
                        f'block{block}:{name}:0',save_choice,save_features,select_policy=select)
                    b['block_index']=block;out['batches'].write(json.dumps(b)+'\n');out['batches'].flush()
                    counts['queries']+=8;counts['batches']+=1;m.update(wall_s=time.perf_counter()-start,current_block=block,current_configuration=name)
                    write_json(dst/'manifest.json',m);print(json.dumps(dict(configuration=name,block=block,**counts)),flush=True)
        m['status']='complete'
    except BaseException:m['status']='interrupted';raise
    finally:
        for row in handles.values():
            for f in row.values():f.close()
        m.update(wall_s=time.perf_counter()-start,finished_at_utc=datetime.now(timezone.utc).isoformat());write_json(dst/'manifest.json',m)
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','output','model','role'):p.add_argument('--'+k,required=True)
    p.add_argument('--registry');a=p.parse_args()
    reg=Path(a.registry) if a.registry else REGISTRY
    evaluate(a.config,a.output,a.model,a.role,registry=reg,definitions=json.loads(reg.read_text()).get('configurations') if a.registry else None)
