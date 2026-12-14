"""Same-question full-cost comparison of a frozen restart-risk controller."""
from datetime import datetime,timezone
import json,random,time
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.restart_risk_design import REGISTRY,OLD,configurations
from scripts.restart_risk_policy import choose,calibrate
from scripts.measure_lora_study import measured
from scripts.measure_tail_stage import exact_hidden_batch
from scripts.joint_actions_v2 import available,REFERENCE,SPECS
from scripts.joint_budgeted_v3 import choose as old_choose
from scripts.continuous_backend import ContinuousBackend
from scripts.measure_batch_voc import persist_features
from scripts.semantic_features import prefix_hash
from voc_controller.pipeline import initialize,write_json

class Features:
    def __init__(self,new):
        from scripts.lora_value_controller import load_trained
        self.networks={};self.metadata={}
        for family,path in (('lora_old',OLD),('new',new)):
            net,record=load_trained(path);self.networks[family]=net
            self.metadata[family]={k:record[k] for k in ('model_id','revision','adapter_and_head_sha256')}
    def extract(self,states,family):
        import torch
        torch.cuda.synchronize();started=time.perf_counter();values=exact_hidden_batch(self.networks['lora_old' if family=='lora_old' else 'new'],states);torch.cuda.synchronize()
        return values,dict(wall_seconds=time.perf_counter()-started,gpu_forward_calls=1,gpu_sequences=len(states),prefix_sha256=[prefix_hash(s) for s in states],source='Shared exact-prefix batched BF16 feature implementation; no truncation.')

def select(cell,states,features,models,prefix_s,feature_s):
    family=cell['family'];values=resource=meta=None
    if family=='fixed':
        if 'action_id' in cell:
            aa=[cell['action_id'] if cell['action_id'] in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP' for s in states];budgets=[SPECS[a][1] for a in aa]
        else:
            budgets=[cell['budget'] if s.finish_reason=='length' else 0 for s in states];aa=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    elif family=='lora_old':
        aa,values,resource,meta=old_choose(models['old'],states,features,mode='budgeted',prefix_seconds=prefix_s,feature_seconds=feature_s);budgets=[SPECS[a][1] for a in aa]
    elif family=='confidence':
        from scripts.joint_confidence_value_v3 import predict
        values=calibrate([predict(models['new'],s.to_dict(),e) for s,e in zip(states,features)],models['cost']['probability_calibration'])
        aa=['STOP' if s.finish_reason!='length' or v['STOP']['probability']>=cell['threshold'] else REFERENCE for s,v in zip(states,values)]
        budgets=[SPECS[a][1] for a in aa];meta=dict(policy='STOP probability threshold; not a paper reproduction',threshold=cell['threshold'],fallback=False,reference_selected=all(a==REFERENCE for a in aa))
    else:
        price=models['primary']['primary_price'] if cell.get('primary_price') else cell['price']
        aa,values,resource,meta=choose(models['new'],models['cost'],states,features,price=price,tail_weight=cell['tail_weight'],prefix_seconds=prefix_s,feature_seconds=feature_s);budgets=[SPECS[a][1] for a in aa]
    return aa,budgets,values,resource,meta

def evaluate(config,output,model,role):
    reg=json.loads(REGISTRY.read_text());cfg,spec,problems,backend,dst,m=initialize(config,output,'restart_risk_evaluation',None)
    require(role in ('timing','test') and not backend.fixture_only,'Require a real registered measurement')
    bank='timing8.jsonl' if role=='timing' else 'test64.jsonl';n=8 if role=='timing' else 64
    require(m['dataset']['sha256']==reg['cohort_sha256'][bank] and len(problems)==n and m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Changed solver/cohort')
    model=Path(model);new=json.loads((model/'controller.json').read_text());cost=json.loads((model/'resource-model.json').read_text());primary=json.loads((model/'PRIMARY_LOCK.json').read_text())
    require(cost['value_model_sha256']==digest(model/'controller.json'),'Mismatched cost/value model')
    old=json.loads((OLD/'controller.json').read_text());old['gpu_usd_per_hour']=new['gpu_usd_per_hour']
    if role=='test':require(not {' '.join(p.question.split()) for p in problems}&set(new['training_questions']),'Train/test overlap')
    models=dict(new=new,cost=cost,primary=primary,old=old);extractor=Features(model);cells=configurations();random.Random(42).shuffle(cells);handles={};arrays={}
    for cell in cells:
        folder=dst/cell['name'];folder.mkdir();handles[cell['name']]={name:(folder/(name+'.jsonl')).open('x') for name in ('states','batches')};arrays[cell['name']]=[]
    m.update(configurations=sorted(cells,key=lambda c:c['configuration_id']),role=role,service_mode='continuous',evaluated_question_ids=[p.id for p in problems],source_script_sha256=digest(__file__),source_registry_sha256=digest(REGISTRY),feature_models=extractor.metadata,model_sha256={name:digest(model/file) for name,file in (('new','controller.json'),('cost','resource-model.json'),('primary','PRIMARY_LOCK.json'))},old_model_sha256=digest(OLD/'controller.json'),started_at_utc=datetime.now(timezone.utc).isoformat(),counts=dict(queries=0,batches=0,errors=0))
    write_json(dst/'manifest.json',m);start=time.perf_counter()
    try:
        with ContinuousBackend(backend) as adapter:
            for block in range(n//8):
                rotation=7*block%len(cells)
                for cell in cells[rotation:]+cells[:rotation]:
                    name=cell['name'];out=handles[name]
                    def save_choice(row):out['states'].write(json.dumps(row)+'\n');out['states'].flush()
                    def save_features(v):
                        first=len(arrays[name]);arrays[name].extend(v.copy());persist_features(dst/name/'features.npy',arrays[name]);return list(range(first,first+len(v)))
                    b=measured(adapter,problems[8*block:8*(block+1)],cell,models,extractor,f'block{block}:{name}:0',save_choice,save_features,select_policy=select);b['block_index']=block
                    out['batches'].write(json.dumps(b)+'\n');out['batches'].flush();m['counts']['queries']+=8;m['counts']['batches']+=1
                    m['wall_s']=time.perf_counter()-start;write_json(dst/'manifest.json',m);print(json.dumps(dict(configuration=name,block=block,**m['counts'])),flush=True)
        m['status']='complete'
    finally:
        for row in handles.values():
            for f in row.values():f.close()
        m.update(wall_s=time.perf_counter()-start,finished_at_utc=datetime.now(timezone.utc).isoformat());write_json(dst/'manifest.json',m)
    return m

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('config','output','model','role'):p.add_argument('--'+name,required=True)
    a=p.parse_args();evaluate(a.config,a.output,a.model,a.role)
