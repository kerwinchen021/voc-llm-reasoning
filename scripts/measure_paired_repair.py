"""Prospective31-policy serving measurements with paid encoder/planner work."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,os,random,time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.continuous_backend import ContinuousBackend
from scripts.dense_stop_design import OLD
from scripts.dense_stop_policy import mean_values
from scripts.joint_actions_v2 import SPECS,REFERENCE,available
from scripts.measure_batch_voc import persist_features
from scripts.measure_dense_stop import select as dense_select
from scripts.measure_lora_study import measured
from scripts.paired_repair_design import REGISTRY,PREVIOUS,configurations
from scripts.paired_repair_features import RepairFeatures
from scripts.paired_repair_lora import predict_record
from scripts.paired_repair_plan import plan
from voc_controller.pipeline import initialize,write_json


def paths(model):
    model=Path(model)
    return dict(repair=model/'final/controller.json',cost=model/'resource-model.json',means=model/'mean-gains.json',
        previous=PREVIOUS/'run/model/head.json',previous_cost=PREVIOUS/'run/model/resource-model.json',previous_means=PREVIOUS/'run/model/mean-gains.json',
        old_previous=OLD/'model/head.json',old_previous_cost=OLD/'model/resource-model.json')


def select(cell,states,features,models,prefix_s,feature_s):
    family=cell['family'];values=resources=meta=None
    if family=='fixed':
        budgets=[cell['budget'] if s.finish_reason=='length' else 0 for s in states];aa=['CONTINUE'+str(n) if n else 'STOP' for n in budgets]
    elif family=='previous':
        prior=dict(head=models['previous'],cost=models['previous_cost'],means=models['previous_means'],previous=models['old_previous'],previous_cost=models['old_previous_cost'])
        return dense_select({**cell,'family':'dense_stop'},states,features,prior,prefix_s,feature_s)
    else:
        values=predict_record(models['repair'],states,features)
        if family=='confidence':
            ref=cell.get('reference_action_id',REFERENCE)
            aa=['STOP' if v['STOP']['probability']>=cell['threshold'] or ref not in available(s) else ref for s,v in zip(states,values)]
            meta=dict(policy='matched_paired_repair_confidence',threshold=cell['threshold'],reference_action_id=ref,fallback=False,
                selected_quality_forecast_scope='Long-action outcome forecasts may be unavailable if the selected model retains the short menu; confidence uses STOP probability only.')
        else:
            if family=='mean_control':values=mean_values(values,models['means'])
            aa,resources,meta=plan(values,states,models['cost'],cell['price'],cell['objective'],prefix_s,feature_s,tuple(models['repair']['allowed_actions']))
        budgets=[SPECS[a][1] for a in aa]
    return aa,budgets,values,resources,meta


def evaluate(config,output,model,role):
    reg=json.loads(REGISTRY.read_text());cfg,spec,problems,backend,dst,m=initialize(config,output,'paired_repair_measurement',None)
    n=len(problems);bank={'timing':'timing8.jsonl','calibration':'cal32.jsonl'}.get(role,f'test{n}.jsonl')
    require(role in ('timing','calibration','test') and n in ((8,) if role=='timing' else (32,) if role=='calibration' else (32,64))
        and not backend.fixture_only and m['dataset']['sha256']==reg['cohort_sha256'][bank]
        and m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Changed frozen solver or registered bank')
    pp=paths(model);models={k:json.loads(p.read_text()) for k,p in pp.items()};extractor=RepairFeatures(Path(model)/'final');cells=configurations()
    if role=='calibration':cells=[c for c in cells if c['family']=='paired_repair' and c['objective']=='joint' and c['price'] in (.025,.12,.34)]
    random.Random(42).shuffle(cells);handles={};arrays={};counts=dict(queries=0,batches=0,errors=0)
    for cell in cells:
        folder=dst/cell['name'];folder.mkdir();handles[cell['name']]={k:(folder/(k+'.jsonl')).open('x') for k in ('states','batches')};arrays[cell['name']]=[]
    m.update(configurations=sorted(cells,key=lambda c:c['configuration_id']),role=role,service_mode='continuous',counts=counts,
        source_script_sha256=digest(__file__),source_registry_sha256=digest(REGISTRY),model_sha256={k:digest(p) for k,p in pp.items()},
        controller_feature_models=extractor.metadata,evaluated_question_ids=[p.id for p in problems],started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json',m);start=time.perf_counter()
    try:
        with ContinuousBackend(backend) as adapter:
            for block in range(n//8):
                rotation=7*block%len(cells)
                for cell in cells[rotation:]+cells[:rotation]:
                    require(time.time()<int(os.environ['VOC_MEASUREMENT_DEADLINE']),'Protected paired-repair measurement deadline')
                    name=cell['name'];out=handles[name]
                    def save_choice(r):out['states'].write(json.dumps(r)+'\n');out['states'].flush()
                    def save_features(v):
                        first=len(arrays[name]);arrays[name].extend(v.copy());persist_features(dst/name/'features.npy',arrays[name]);return list(range(first,first+len(v)))
                    b=measured(adapter,problems[8*block:8*(block+1)],cell,models,extractor,f'block{block}:{name}:0',save_choice,save_features,select_policy=select)
                    b['block_index']=block;out['batches'].write(json.dumps(b)+'\n');out['batches'].flush();counts['queries']+=8;counts['batches']+=1
                    m.update(wall_s=time.perf_counter()-start,current_block=block,current_configuration=name);write_json(dst/'manifest.json',m)
                    print(json.dumps(dict(configuration=name,block=block,**counts)),flush=True)
        m['status']='complete'
    except BaseException:m['status']='interrupted';raise
    finally:
        for row in handles.values():
            for h in row.values():h.close()
        m.update(wall_s=time.perf_counter()-start,finished_at_utc=datetime.now(timezone.utc).isoformat());write_json(dst/'manifest.json',m)
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','output','model','role'):p.add_argument('--'+k,required=True)
    a=p.parse_args();evaluate(a.config,a.output,a.model,a.role)
