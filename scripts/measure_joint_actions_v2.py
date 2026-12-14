"""Registered six-action joint-control measurements with fully paid overhead."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.batch_value import choose_batch
from scripts.budget_gain import BUDGETS,choose as choose_old,predictions
from scripts.collect_joint_v2 import planned_prefix
from scripts.continuous_backend import ContinuousBackend
from scripts.joint_actions_v2 import REFERENCE,SPECS,available,choose
from scripts.measure_batch_voc import OLD,MODEL,FIXED_BUDGETS,prefixes,persist_features
from scripts.semantic_features import FrozenFeatures
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.pipeline import initialize,write_json,grade

OLD_BATCH=Path('artifacts/global-gpu-study-20261110/run/model/controller.json')
REGISTRY=Path('examples/cohorts/joint-voc-20261111/manifest.json')


def configurations(smoke=False):
    cells=[]
    def add(name,family,**kwargs):
        cells.append({'name':name+'_batch_8','configuration_id':MODEL+'::'+name+'_batch_8',
            'family':family,'batch_size':8,**kwargs})
    if smoke:
        for a in SPECS:add('Action_'+a,'action',action_id=a)
        return cells
    for b in FIXED_BUDGETS:add('Fixed_'+str(b),'fixed',budget=b)
    add('OriginalVoC_lambda_0.1','original',price=.1)
    add('BatchVoC_v1_cost_0.1_latency_0.05','previous',price=.1,latency_price=.05)
    for a in ('VERIFY512','RESTART512'):add('FixedAction_'+a,'action',action_id=a)
    for mode in ('accuracy_only','token_only','utility'):add('JointVoC_v2_'+mode,'joint',mode=mode)
    for c,l in ((.75,1.),(1.,.8),(1.,1.),(1.25,1.),(1.,1.25)):
        add(f'JointVoC_v2_guarded_cost_{c:g}_latency_{l:g}','joint',mode='guarded',cost_ratio=c,latency_ratio=l)
    for name,disabled in (('budget_only',('VERIFY512','RESTART512')),('no_verify',('VERIFY512',)),('no_restart',('RESTART512',))):
        add('JointVoC_v2_'+name,'ablation',mode='guarded',disabled=list(disabled))
    require(len(cells)==24,'Changed registered configuration count')
    return cells


def select(cell,states,features,models,prefix_s,feature_s):
    family=cell['family'];values=resources=metadata=None
    if family=='fixed':
        budgets=[cell['budget'] if s.finish_reason=='length' else 0 for s in states]
        actions=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    elif family=='action':
        actions=[cell['action_id'] if cell['action_id'] in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP' for s in states]
        budgets=[SPECS[a][1] for a in actions]
    elif family=='original':
        model=models['original'];values=[predictions(model,s.to_dict()) for s in states]
        budgets=[choose_old(v,list(BUDGETS) if s.finish_reason=='length' else [0],1536,.1,
            model['risk'],model['widths']) for s,v in zip(states,values)]
        actions=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    elif family=='previous':
        budgets,values,resources=choose_batch(models['previous'],states,features,.1,.05)
        actions=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    else:
        actions,values,resources,metadata=choose(models['joint'],states,features,
            mode=cell['mode'],cost_ratio=cell.get('cost_ratio',1.),latency_ratio=cell.get('latency_ratio',1.),
            quality_risk=.1,resource_risk=.25,prefix_seconds=prefix_s,feature_seconds=feature_s,disabled=cell.get('disabled',()))
        budgets=[SPECS[a][1] for a in actions]
    return actions,budgets,values,resources,metadata


def action_spec(action_id,budget):
    # The fixed-budget sweep includes intermediate budgets outside the learned menu.
    return ('CONTINUE',budget) if action_id.startswith('CONTINUE') else SPECS[action_id]


def measured(adapter,problems,cell,models,extractor,batch_id,save_choice,save_features):
    admitted=datetime.now(timezone.utc).isoformat();start=time.perf_counter();event_start=len(adapter.events)
    states,prefix_s=prefixes(adapter,problems)
    uses=(cell['family']=='previous' and models['previous']['encoder']['family']=='semantic') or (
        cell['family'] in ('joint','ablation') and models['joint']['encoder']['family']=='semantic_math')
    if uses:features,feature_record=extractor.extract(states)
    else:features=np.zeros((len(states),1024),dtype=np.float32);feature_record={'wall_seconds':0.,'gpu_forward_calls':0,'prefix_sha256':[]}
    controller_start=time.perf_counter()
    actions,budgets,values,resources,metadata=select(cell,states,features,models,prefix_s,feature_record['wall_seconds'])
    # Independent intervention construction is stored before any continuation outcome.
    plans=[planned_prefix(adapter,s,a if a in SPECS else REFERENCE) for s,a in zip(states,actions)]
    controller_s=time.perf_counter()-controller_start
    indices=save_features(features) if uses else [None]*len(states)
    decisions=[]
    for i,(s,a,b,index,plan) in enumerate(zip(states,actions,budgets,indices,plans)):
        action,_=action_spec(a,b)
        d={'action_id':a,'action':action,'budget':b,'controller_s':controller_s,'feature_index':index,
            'feature_vector_sha256':None if index is None else hashlib.sha256(features[i].tobytes()).hexdigest(),
            'predictions':None if values is None else values[i],'predicted_resources':resources,'joint_metadata':metadata,**plan}
        decisions.append(d)
        save_choice({'configuration_id':cell['configuration_id'],'batch_id':batch_id,'state_id':s.id,
            'state':s.to_dict(),'decision':d,'repeat':0,'fixture_only':adapter.fixture_only})
    def one(s,d):
        row=execute(adapter,s,d['action'],max(1,d['budget']),4096,derived_seed(42,s.id,'rollout:0'),
            ['STOP','CONTINUE','VERIFY','RESTART'])
        return row,time.perf_counter()-start
    with ThreadPoolExecutor(len(states)) as pool:
        futures=[pool.submit(one,s,d) for s,d in zip(states,decisions)];outcomes=[f.result() for f in futures]
    wall=time.perf_counter()-start;finished=datetime.now(timezone.utc).isoformat();queries=[]
    for p,s,d,(row,latency) in zip(problems,states,decisions,outcomes):
        row['fixture_only']=adapter.fixture_only;row=grade(row,p)
        require(row['status'] in ('ok','invalid_answer','premature_eos') and row['cost']['complete'],'Preserve unsuccessful request without replacement')
        if d['action']!='STOP':require(row['intervention_prefix_token_ids']==d['intervention_prefix_token_ids']+row['continuation']['token_ids'],'Intervention prefix differs from sealed plan')
        require(row['verification']==d['verification'],'Verification differs from sealed plan')
        queries.append({'problem_id':p.id,'state_id':s.id,'state':s.to_dict(),'decision':d,'repeat':0,
            'correct':bool(row['correct']),'status':row['status'],'action_record':row,'latency_seconds':latency,
            'full_generated_tokens':len(s.reasoning)+row['cost']['generated_tokens'],'fixture_only':adapter.fixture_only})
    return {'batch_id':batch_id,'configuration_id':cell['configuration_id'],'configuration':cell,
        'status':'complete','fixture_only':adapter.fixture_only,'gpu_count':1,'requested_batch_size':8,'actual_batch_size':len(states),
        'queries':queries,'wall_seconds':wall,'admitted_at_utc':admitted,'completed_at_utc':finished,
        'prefix_stage_wall_seconds':prefix_s,'feature_stage':feature_record,'controller_stage_wall_seconds':controller_s,
        'offline_grading_excluded':True,'checkpoint_barrier_shared_with_baselines':True,'engine_trace':adapter.events[event_start:]}


def evaluate(config,output,model_path=None,smoke=False):
    registry=json.loads(REGISTRY.read_text())
    def preflight(cfg,spec,problems):
        require(cfg.answer_budget==4096 and cfg.seeds==[42] and len(problems)%8==0,'Changed solver protocol')
        require(len(problems)==8 if smoke else True,'Smoke must contain eight training questions')
    cfg,spec,problems,backend,destination,m=initialize(config,output,'joint_voc_v2_smoke' if smoke else 'joint_voc_v2_evaluation',preflight)
    require(not backend.fixture_only and m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Require original real solver')
    paths={} if smoke else {'original':OLD,'previous':OLD_BATCH,'joint':Path(model_path)}
    models={k:json.loads(p.read_text()) for k,p in paths.items()}
    require(all(v['solver_model']==backend.metadata for v in models.values()),'Frozen trained runtime differs')
    rate_adaptation=None
    if not smoke:
        rate_adaptation={'original_gpu_usd_per_hour':models['previous']['gpu_usd_per_hour'],
            'actual_region_gpu_usd_per_hour':models['joint']['gpu_usd_per_hour'],
            'scope':'Only the verified regional dollar multiplier changes; all learned weights, runtime predictions and policy prices remain frozen.'}
        models['previous']['gpu_usd_per_hour']=models['joint']['gpu_usd_per_hour']
    if cfg.purpose=='evaluation':
        keys={' '.join(p.question.split()) for p in problems}
        require(not keys&set(models['joint']['training_questions']),'Training/test overlap')
        require(m['dataset']['sha256'] in {registry['cohort_sha256'][f'test{n}.jsonl'] for n in (64,96,128)},'Unregistered test cohort')
    extractor=FrozenFeatures() if not smoke else None
    cells=configurations(smoke);random.Random(42).shuffle(cells);ordered=sorted(cells,key=lambda c:c['configuration_id'])
    writers={};arrays={};counts={'queries':0,'batches':0,'errors':0}
    for c in ordered:
        d=destination/c['name'];d.mkdir();writers[c['name']]={n:(d/(n+'.jsonl')).open('x') for n in ('states','batches')};arrays[c['name']]=[]
    m.update(configurations=ordered,counts=counts,service_mode='continuous',source_script_sha256=digest(__file__),
        supporting_source_sha256={n:digest('scripts/'+n) for n in ('collect_joint_v2.py','joint_actions_v2.py','joint_value_v2.py','continuous_backend.py','semantic_features.py','batch_value.py')},
        model_sha256={k:digest(p) for k,p in paths.items()},previous_controller_regional_rate_adaptation=rate_adaptation,
        frozen_feature_model=None if extractor is None else extractor.metadata,
        started_at_utc=datetime.now(timezone.utc).isoformat(),accuracy_used_for_runtime_planning=False)
    write_json(destination/'manifest.json',m);started=time.perf_counter()
    try:
        with ContinuousBackend(backend) as adapter:
            for block in range(len(problems)//8):
                rotation=7*block%len(cells)
                for cell in cells[rotation:]+cells[:rotation]:
                    name=cell['name'];handles=writers[name]
                    def save_choice(r):handles['states'].write(json.dumps(r)+'\n');handles['states'].flush()
                    def save_features(vectors):
                        first=len(arrays[name]);arrays[name].extend(vectors.copy());persist_features(destination/name/'features.npy',arrays[name])
                        return list(range(first,first+len(vectors)))
                    batch=measured(adapter,problems[8*block:8*(block+1)],cell,models,extractor,f'block{block}:{name}:0',save_choice,save_features)
                    batch['block_index']=block;handles['batches'].write(json.dumps(batch)+'\n');handles['batches'].flush()
                    counts['queries']+=8;counts['batches']+=1
                    m.update(counts=dict(counts),wall_s=time.perf_counter()-started,current_block=block,current_configuration=name);write_json(destination/'manifest.json',m)
                    print(json.dumps({'configuration_complete':name,'block':block,**counts}),flush=True)
        m['status']='complete'
    except BaseException:m['status']='interrupted';raise
    finally:
        for handles in writers.values():
            for handle in handles.values():handle.close()
        m.update(counts=dict(counts),wall_s=time.perf_counter()-started,finished_at_utc=datetime.now(timezone.utc).isoformat());write_json(destination/'manifest.json',m)
    return m


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--model');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    evaluate(a.config,a.output,a.model,a.smoke)
