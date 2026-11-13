"""New batch-control collection and fresh end-to-end measurements.

Gold grading follows the timed completion. Controller inputs are causal states
and, when selected, freshly computed frozen-model features.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import time
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.batch_value import choose_batch
from scripts.budget_gain import BUDGETS,choose,predictions
from scripts.continuous_backend import ContinuousBackend
from scripts.semantic_features import FrozenFeatures,prefix_hash
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.batching import BatchingBackend
from voc_controller.pipeline import grade,initialize,write_json
from voc_controller.state import State,checkpoint

MODEL='Qwen/Qwen3-0.6B'
TOKEN_PRICES=(0.,.025,.05,.075,.1,.15,.2,.3,.5,.8)
RESOURCE_PRICES=(0.,.025,.05,.1,.2)
FIXED_BUDGETS=(0,64,128,256,384,512,768,1024,1536)
OLD=Path('artifacts/budget-large-20261109/run/controller.json')
SECONDARY=Path('artifacts/full-budget-selection-20261109/controller.json')


def persist_features(path,rows):
    path=Path(path);temporary=path.with_suffix('.npy.temporary')
    with temporary.open('wb') as handle:np.save(handle,np.asarray(rows,dtype=np.float32),allow_pickle=False)
    temporary.replace(path)


def configurations(smoke=False):
    cells=[]
    def add(name,family,batch=8,**kwargs):
        cells.append({'name':name+'_batch_'+str(batch),'configuration_id':MODEL+'::'+name+'_batch_'+str(batch),
                      'family':family,'batch_size':batch,**kwargs})
    for budget in ((0,128,512,1536) if smoke else FIXED_BUDGETS):add('Fixed_'+str(budget),'fixed',budget=budget)
    for price in ((.1,) if smoke else TOKEN_PRICES):add(f'OriginalVoC_lambda_{price:g}','original',price=price)
    add('FullBudgetVoC_lambda_0.1','secondary',price=.1)
    if not smoke:
        for price in TOKEN_PRICES[1:]:add(f'RefitTokenVoC_lambda_{price:g}','refit_token',price=price)
        for cost in RESOURCE_PRICES:
            for latency in RESOURCE_PRICES:
                add(f'BatchVoC_cost_{cost:g}_latency_{latency:g}','batch',price=cost,latency_price=latency)
        for batch,budgets in ((1,(0,1536)),(4,(0,512,1536))):
            for budget in budgets:add('Fixed_'+str(budget),'fixed',batch=batch,budget=budget)
    return cells


def prefixes(adapter,problems,seed=42):
    start=time.perf_counter()
    with ThreadPoolExecutor(len(problems)) as pool:
        states=list(pool.map(lambda p:checkpoint(adapter,p,256,5632,seed),problems))
    return states,time.perf_counter()-start


def actions(adapter,problems,states,budgets,repeat):
    start=time.perf_counter()
    def one(state,budget):
        row=execute(adapter,state,'CONTINUE' if budget else 'STOP',max(1,budget),4096,
                    derived_seed(42,state.id,f'rollout:{repeat}'),['STOP','CONTINUE'])
        return row,time.perf_counter()-start
    with ThreadPoolExecutor(len(states)) as pool:
        futures=[pool.submit(one,s,b) for s,b in zip(states,budgets)]
        outcomes=[f.result() for f in futures]
    wall=time.perf_counter()-start;rows=[]
    for problem,(row,latency) in zip(problems,outcomes):
        row['fixture_only']=adapter.fixture_only;row=grade(row,problem)
        require(row['status'] in ('ok','invalid_answer','premature_eos') and row['cost']['complete'],'Preserve failed action without replacement')
        rows.append((row,latency))
    return rows,wall


def select(cell,states,features,models):
    started=time.perf_counter();family=cell['family'];values=None;resources=None
    if family=='fixed':budgets=[cell['budget'] if s.finish_reason=='length' else 0 for s in states]
    elif family in ('original','secondary'):
        model=models[family];values=[predictions(model,s.to_dict()) for s in states]
        budgets=[choose(v,list(BUDGETS) if s.finish_reason=='length' else [0],1536,cell['price'],
                        model['risk'],model['widths']) for s,v in zip(states,values)]
    else:
        budgets,values,resources=choose_batch(models['refit'],states,features,cell['price'],
                    cell.get('latency_price',0.),token_only=family=='refit_token')
    return budgets,values,resources,time.perf_counter()-started


def measured(adapter,problems,cell,models,extractor,batch_id,save_choice,save_features):
    admitted_at=datetime.now(timezone.utc).isoformat();start=time.perf_counter()
    event_start=len(adapter.events) if isinstance(adapter,ContinuousBackend) else None
    states,prefix_s=prefixes(adapter,problems)
    uses=cell['family'] in ('refit_token','batch') and models['refit']['encoder']['family']=='semantic'
    if uses:features,feature_record=extractor.extract(states)
    else:features=np.zeros((len(states),1024),dtype=np.float32);feature_record={'wall_seconds':0.,'gpu_forward_calls':0,'prefix_sha256':[]}
    budgets,values,resources,controller_s=select(cell,states,features,models)
    feature_ids=save_features(features) if uses else [None]*len(states)
    decisions=[]
    for i,(state,budget,index) in enumerate(zip(states,budgets,feature_ids)):
        decision={'budget':budget,'controller_s':controller_s,'feature_index':index,
            'feature_vector_sha256':None if index is None else __import__('hashlib').sha256(features[i].tobytes()).hexdigest(),
            'predictions':None if values is None else values[i],'predicted_resources':resources}
        decisions.append(decision)
        save_choice({'configuration_id':cell['configuration_id'],'batch_id':batch_id,'state_id':state.id,
                     'state':state.to_dict(),'decision':decision,'repeat':0,'fixture_only':adapter.fixture_only})
    # Record each request's actual finish before offline gold grading.
    action_start=time.perf_counter()
    def one(state,budget):
        row=execute(adapter,state,'CONTINUE' if budget else 'STOP',max(1,budget),4096,
                    derived_seed(42,state.id,'rollout:0'),['STOP','CONTINUE'])
        return row,time.perf_counter()-start
    with ThreadPoolExecutor(len(states)) as pool:
        futures=[pool.submit(one,s,b) for s,b in zip(states,budgets)]
        outcomes=[f.result() for f in futures]
    wall=time.perf_counter()-start;finished_at=datetime.now(timezone.utc).isoformat();queries=[]
    for p,state,decision,(row,latency) in zip(problems,states,decisions,outcomes):
        row['fixture_only']=adapter.fixture_only;row=grade(row,p)
        require(row['status'] in ('ok','invalid_answer','premature_eos') and row['cost']['complete'],'Preserve failed request')
        queries.append({'problem_id':p.id,'state_id':state.id,'state':state.to_dict(),'decision':decision,
            'repeat':0,'correct':bool(row['correct']),'status':row['status'],'action_record':row,
            'latency_seconds':latency,'full_generated_tokens':len(state.reasoning)+row['cost']['generated_tokens'],
            'fixture_only':adapter.fixture_only})
    return {'batch_id':batch_id,'configuration_id':cell['configuration_id'],'configuration':cell,
        'status':'complete','fixture_only':adapter.fixture_only,'gpu_count':0 if adapter.fixture_only else 1,
        'requested_batch_size':cell['batch_size'],'actual_batch_size':len(problems),'queries':queries,
        'wall_seconds':wall,'admitted_at_utc':admitted_at,'completed_at_utc':finished_at,
        'prefix_stage_wall_seconds':prefix_s,'feature_stage':feature_record,'controller_stage_wall_seconds':controller_s,
        'offline_grading_excluded':True,'checkpoint_barrier_shared_with_baselines':True,
        'engine_trace':[] if event_start is None else adapter.events[event_start:]}


def evaluate(config,output,refit_path=None,smoke=False,service_mode='continuous'):
    registry=json.loads(Path('examples/cohorts/batch-voc-20261110/manifest.json').read_text())
    def preflight(cfg,spec,problems):
        require(cfg.answer_budget==4096 and cfg.seeds==[42] and len(problems)%8==0,'Changed inference protocol')
    cfg,spec,problems,backend,destination,m=initialize(config,output,'batch_voc_smoke' if smoke else 'batch_voc_evaluation',preflight)
    require(m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Historical solver package changed')
    models={'original':json.loads(OLD.read_text()),'secondary':json.loads(SECONDARY.read_text())}
    if refit_path:models['refit']=json.loads(Path(refit_path).read_text())
    require(all(model['solver_model']==backend.metadata for model in models.values()),'Frozen solver/runtime differs from trained controllers')
    keys={' '.join(p.question.split()) for p in problems}
    if cfg.purpose=='evaluation':
        require(not keys&set(models['refit']['training_questions']),'Training/test question overlap')
        require(m['dataset']['sha256'] in {registry['cohort_sha256'][f'test{n}.jsonl'] for n in (64,96,128)},'Unregistered test cohort')
    extractor=FrozenFeatures() if refit_path and models['refit']['encoder']['family']=='semantic' else None
    cells=configurations(smoke);random.Random(42).shuffle(cells)
    ordered=sorted(cells,key=lambda c:c['configuration_id'])
    writers={};feature_arrays={};counts={'queries':0,'batches':0,'errors':0}
    for cell in ordered:
        d=destination/cell['name'];d.mkdir()
        writers[cell['name']]={'states':(d/'states.jsonl').open('x'),'batches':(d/'batches.jsonl').open('x')}
        feature_arrays[cell['name']]=[]
    m.update(service_mode=service_mode,configurations=ordered,counts=counts,source_script_sha256=digest(__file__),
        supporting_source_sha256={n:digest('scripts/'+n) for n in ('continuous_backend.py','semantic_features.py','batch_value.py')},
        model_sha256={k:digest(p) for k,p in [('original',OLD),('secondary',SECONDARY),*([('refit',Path(refit_path))] if refit_path else [])]},
        frozen_feature_model=None if extractor is None else extractor.metadata,
        started_at_utc=datetime.now(timezone.utc).isoformat(),accuracy_used_for_runtime_planning=False)
    write_json(destination/'manifest.json',m);started=time.perf_counter()
    context=ContinuousBackend(backend) if service_mode=='continuous' else BatchingBackend(backend)
    try:
        with context as adapter:
            for block in range(len(problems)//8):
                rotation=(7*block)%len(cells);current=cells[rotation:]+cells[:rotation]
                for cell in current:
                    name=cell['name'];handles=writers[name]
                    def save_choice(record):handles['states'].write(json.dumps(record)+'\n');handles['states'].flush()
                    def save_features(vectors):
                        first=len(feature_arrays[name]);feature_arrays[name].extend(vectors.copy())
                        persist_features(destination/name/'features.npy',feature_arrays[name])
                        return list(range(first,first+len(vectors)))
                    for offset in range(0,8,cell['batch_size']):
                        bid=f'block{block}:{name}:{offset}'
                        batch=measured(adapter,problems[8*block+offset:8*block+offset+cell['batch_size']],
                            cell,models,extractor,bid,save_choice,save_features)
                        batch['block_index']=block
                        handles['batches'].write(json.dumps(batch)+'\n');handles['batches'].flush()
                        counts['queries']+=len(batch['queries']);counts['batches']+=1
                        m.update(counts=dict(counts),wall_s=time.perf_counter()-started,current_block=block,current_configuration=name)
                        write_json(destination/'manifest.json',m)
                    print(json.dumps({'configuration_complete':name,'block':block,**counts}),flush=True)
        m['status']='complete'
    except BaseException:
        m['status']='interrupted';raise
    finally:
        for name,handles in writers.items():
            for handle in handles.values():handle.close()
            if feature_arrays[name]:persist_features(destination/name/'features.npy',feature_arrays[name])
        m.update(counts=dict(counts),wall_s=time.perf_counter()-started,finished_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(destination/'manifest.json',m)
    return m


def collect_training(config,output,old_snapshot):
    cfg,spec,problems,backend,destination,m=initialize(config,output,'batch_voc_training')
    require(cfg.purpose=='development' and len(problems)==64 and cfg.answer_budget==4096,'Training cohort changed')
    require(m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Frozen core changed')
    extractor=FrozenFeatures();old=json.loads(Path(old_snapshot).read_text())['items']
    old_vectors=[];old_start=time.perf_counter()
    for i in range(0,len(old),8):
        vectors,_=extractor.extract([State.from_dict(r['state']) for r in old[i:i+8]]);old_vectors.extend(vectors)
    persist_features(destination/'old-features.npy',old_vectors)
    m.update(source_script_sha256=digest(__file__),old_training_sha256=digest(old_snapshot),
        frozen_feature_model=extractor.metadata,old_feature_forward_calls=len(old),
        old_feature_wall_seconds=time.perf_counter()-old_start,counts={'queries':0,'batches':0,'errors':0})
    write_json(destination/'manifest.json',m);started=time.perf_counter();new=[];new_vectors=[]
    try:
        with ContinuousBackend(backend) as adapter,(destination/'resource-batches.jsonl').open('x') as output_batches,(destination/'prefix-states.jsonl').open('x') as state_file:
            for block in range(8):
                group=problems[8*block:8*(block+1)];states,prefix_s=prefixes(adapter,group)
                vectors,feature=extractor.extract(states);new_vectors.extend(vectors)
                persist_features(destination/'new-features.npy',new_vectors)
                observed={s.id:{b:[] for b in (BUDGETS if s.finish_reason=='length' else (0,))} for s in states}
                for s in states:state_file.write(json.dumps({'state':s.to_dict(),'prefix_sha256':prefix_hash(s)})+'\n');state_file.flush()
                plans=[('uniform',b,r) for r in range(4) for b in BUDGETS]
                plans += [('round_robin',None,r) for r in range(2)]
                plans += [('half_stop_long',None,r) for r in range(2)]
                plans += [('half_mid_long',None,r) for r in range(2)]
                random.Random(42+block).shuffle(plans)
                for kind,target,repeat in plans:
                    requested=([target]*8 if kind=='uniform' else
                        [BUDGETS[i%4] for i in range(8)] if kind=='round_robin' else
                        [0 if i<4 else 1536 for i in range(8)] if kind=='half_stop_long' else
                        [512 if i<4 else 1536 for i in range(8)])
                    budgets=[b if s.finish_reason=='length' else 0 for b,s in zip(requested,states)]
                    results,wall=actions(adapter,group,states,budgets,repeat);queries=[]
                    for s,b,(row,latency) in zip(states,budgets,results):
                        queries.append({'state':s.to_dict(),'decision':{'budget':b},'repeat':repeat,
                            'action_record':row,'latency_seconds':latency,'correct':row['correct']})
                        if kind=='uniform' and target in observed[s.id]:observed[s.id][target].append(row)
                    batch={'block_index':block,'kind':kind,'target_budget':target,'repeat':repeat,'queries':queries,
                        'action_wall_seconds':wall,'prefix_wall_seconds':prefix_s,'feature_stage':feature,
                        'equivalent_full_batch_seconds':prefix_s+feature['wall_seconds']+wall,
                        'equivalent_full_mean_latency_seconds':prefix_s+feature['wall_seconds']+np.mean([v for row,v in results]),
                        'cost_role':'Training-only counterfactual-equivalent work, not additional measured deployment points'}
                    output_batches.write(json.dumps(batch)+'\n');output_batches.flush()
                    m['counts']['queries']+=8;m['counts']['batches']+=1;m['wall_s']=time.perf_counter()-started
                    write_json(destination/'manifest.json',m)
                for s in states:
                    labels={}
                    for b,samples in observed[s.id].items():
                        require(len(samples)==4,'Incomplete uniform paired labels')
                        labels[b]=[np.mean([r['correct'] for r in samples]),np.mean([r['cost']['generated_tokens'] for r in samples])/1024]
                    new.append({'state':s.to_dict(),'question_key':' '.join(s.question.split()),'observed':labels})
                write_json(destination/'new-training-items.json',new)
                print(json.dumps({'training_block_complete':block,**m['counts']}),flush=True)
        (destination/'new-training-items.json').write_text(json.dumps(new)+'\n')
        persist_features(destination/'new-features.npy',new_vectors)
        m['status']='complete'
    except BaseException:m['status']='interrupted';raise
    finally:
        m.update(wall_s=time.perf_counter()-started,finished_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(destination/'manifest.json',m)
    return m


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('training','evaluation','smoke'))
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--refit-model');parser.add_argument('--service-mode',choices=('continuous','wave_legacy'),default='continuous')
    parser.add_argument('--old-training',default='artifacts/batch-voc-20261110/old-training-items.json')
    args=parser.parse_args()
    if args.stage=='training':collect_training(args.config,args.output,args.old_training)
    else:evaluate(args.config,args.output,args.refit_model,args.stage=='smoke',args.service_mode)


if __name__=='__main__':main()
