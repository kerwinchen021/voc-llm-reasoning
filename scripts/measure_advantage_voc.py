"""Same-question paid comparison, including the stronger confidence envelope."""
from datetime import datetime, timezone
import argparse, json, random, time
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.advantage_design import ENCODER, REGISTRY, configurations
from scripts.advantage_models import predict as gain_predict
from scripts.advantage_policy import plan
from scripts.collect_advantage import Features
from scripts.train_advantage_voc import prior_values
from scripts.measure_lora_study import measured
from scripts.measure_batch_voc import persist_features
from scripts.joint_actions_v2 import available, REFERENCE, SPECS
from scripts.restart_risk_policy import choose as previous_choose
from scripts.continuous_backend import ContinuousBackend
from voc_controller.pipeline import initialize, write_json


def select(cell, states, features, models, prefix_s, feature_s):
    family=cell['family']; values=resources=meta=None
    if family=='fixed':
        if 'action_id' in cell:
            aa=[cell['action_id'] if cell['action_id'] in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP' for s in states]
            budgets=[SPECS[a][1] for a in aa]
        else:
            budgets=[cell['budget'] if s.finish_reason=='length' else 0 for s in states]
            aa=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    elif family=='risk_previous':
        aa,values,resources,meta=previous_choose(models['previous'],models['previous_cost'],states,features,
            price=cell['price'],tail_weight=cell['tail_weight'],prefix_seconds=prefix_s,feature_seconds=feature_s)
        budgets=[SPECS[a][1] for a in aa]
    else:
        priors=prior_values([{'state':s.to_dict()} for s in states],features)
        if family in ('confidence','matched_confidence'):
            values=priors if family=='confidence' else gain_predict(models['head'],states,priors,hidden=features)
            aa=['STOP' if s.finish_reason!='length' or v['STOP']['probability']>=cell['threshold'] else REFERENCE for s,v in zip(states,values)]
            meta=dict(policy='Frozen prior STOP probability threshold' if family=='confidence' else 'Matched new head STOP probability threshold',threshold=cell['threshold'],fallback=False,
                reference_selected=all(a==REFERENCE for a in aa))
        else:
            values=gain_predict(models['head'],states,priors,hidden=features)
            aa,resources,meta=plan(values,states,models['cost'],cell['price'],prefix_seconds=prefix_s,feature_seconds=feature_s)
        budgets=[SPECS[a][1] for a in aa]
    return aa,budgets,values,resources,meta


def evaluate(config, output, model, role):
    reg=json.loads(REGISTRY.read_text());cfg,spec,problems,backend,dst,m=initialize(config,output,'advantage_evaluation',None)
    n=len(problems);bank='timing8.jsonl' if role=='timing' else f'test{n}.jsonl'
    require(role in ('timing','test') and not backend.fixture_only and n in ((8,) if role=='timing' else (64,128,192))
        and m['dataset']['sha256']==reg['cohort_sha256'][bank]
        and m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Wrong registered solver/cohort')
    model=Path(model);paths={'head':model/'head.json','cost':model/'resource-model.json','primary':model/'PRIMARY_LOCK.json',
        'previous':ENCODER/'controller.json','previous_cost':ENCODER/'resource-model.json'}
    models={k:json.loads(p.read_text()) for k,p in paths.items()};extractor=Features();cells=configurations();random.Random(42).shuffle(cells)
    handles={};arrays={}
    for c in cells:
        folder=dst/c['name'];folder.mkdir();handles[c['name']]={name:(folder/(name+'.jsonl')).open('x') for name in ('states','batches')};arrays[c['name']]=[]
    m.update(configurations=sorted(cells,key=lambda c:c['configuration_id']),role=role,service_mode='continuous',
        source_script_sha256=digest(__file__),source_registry_sha256=digest(REGISTRY),feature_models=extractor.metadata,
        model_sha256={k:digest(p) for k,p in paths.items()},upstream_weights_sha256=digest(ENCODER/'adapter_and_head.safetensors'),
        evaluated_question_ids=[p.id for p in problems],started_at_utc=datetime.now(timezone.utc).isoformat(),counts=dict(queries=0,batches=0,errors=0))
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
                    b=measured(adapter,problems[8*block:8*(block+1)],cell,models,extractor,f'block{block}:{name}:0',save_choice,save_features,select_policy=select)
                    b['block_index']=block;out['batches'].write(json.dumps(b)+'\n');out['batches'].flush()
                    m['counts']['queries']+=8;m['counts']['batches']+=1;m.update(wall_s=time.perf_counter()-start,current_block=block,current_configuration=name)
                    write_json(dst/'manifest.json',m);print(json.dumps(dict(configuration=name,block=block,**m['counts'])),flush=True)
        m['status']='complete'
    finally:
        for row in handles.values():
            for f in row.values():f.close()
        m.update(wall_s=time.perf_counter()-start,finished_at_utc=datetime.now(timezone.utc).isoformat());write_json(dst/'manifest.json',m)
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','output','model','role'):p.add_argument('--'+k,required=True)
    a=p.parse_args();evaluate(a.config,a.output,a.model,a.role)
