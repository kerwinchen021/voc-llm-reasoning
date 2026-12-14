"""Measure closed-batch service configurations; keep B/C actors unchanged.

Records complete prefix/controller/action latency and allocated batch time.
Dollar conversion is a separate step using region- and date-verified prices.
No accuracy is printed or used for runtime-based sample-size decisions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import random
from threading import Lock
import time

from scripts.audit_compare_study import digest,require
from scripts.budget_gain import BUDGETS,predictions,choose
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.batching import BatchingBackend
from voc_controller.pipeline import grade,initialize,write_json
from voc_controller.state import checkpoint


def configurations(include_controllers=True,model_label=None):
    policies=[{'policy':'Fixed_'+str(b),'cap':b,'model_key':None} for b in BUDGETS]
    if include_controllers:
        policies += [{'policy':'BudgetVoC_lambda_0.1','cap':1536,'model_key':'original'},
                     {'policy':'FullBudgetVoC_lambda_0.1','cap':1536,'model_key':'secondary'}]
    prefix='' if model_label is None else model_label+'::'
    return [{**p,'batch_size':n,'configuration_id':prefix+p['policy']+'_batch_'+str(n)}
            for n in (1,4,8) for p in policies]


def decision(configuration,models,state):
    available=list(BUDGETS) if state.finish_reason=='length' else [0]
    if configuration['model_key'] is None:
        return {'budget':max(b for b in available if b<=configuration['cap']),
                'cap':configuration['cap'],'controller_s':0.}
    model=models[configuration['model_key']];started=time.perf_counter()
    values=predictions(model,state.to_dict())
    budget=choose(values,available,configuration['cap'],.1,model['risk'],model['widths'])
    return {'budget':budget,'cap':configuration['cap'],'price':.1,'predictions':values,
            'controller_s':time.perf_counter()-started}


def measured_batch(adapter,problems,configuration,models,batch_id,repeat,save_state):
    """All requests arrive at one admission time; grading follows timed completion."""
    admitted_at_utc=datetime.now(timezone.utc).isoformat();admitted=time.perf_counter()
    def request(problem):
        state=checkpoint(adapter,problem,256,5632,42)
        selected=decision(configuration,models,state)
        save_state({'configuration_id':configuration['configuration_id'],'batch_id':batch_id,
                    'repeat':repeat,'state_id':state.id,'state':state.to_dict(),'decision':selected,
                    'fixture_only':adapter.fixture_only})
        seed=derived_seed(state.prefix_seed,state.id,f'rollout:{repeat}')
        row=execute(adapter,state,'STOP' if selected['budget']==0 else 'CONTINUE',
                    max(1,selected['budget']),4096,seed,['STOP','CONTINUE'])
        latency=time.perf_counter()-admitted
        return problem,state,selected,row,latency
    outcomes=[];errors=[]
    with ThreadPoolExecutor(max_workers=len(problems)) as pool:
        futures=[pool.submit(request,p) for p in problems]
        for problem,future in zip(problems,futures):
            try:outcomes.append(future.result())
            except Exception as exc:errors.append({'problem_id':problem.id,'error':type(exc).__name__+': '+str(exc)})
    wall=time.perf_counter()-admitted;completed_at_utc=datetime.now(timezone.utc).isoformat();rows=[]
    # Ground-truth scoring and result-file writes are offline instrumentation.
    for problem,state,selected,row,latency in outcomes:
        row['fixture_only']=adapter.fixture_only
        row=grade(row,problem)
        if row['status'] in ('runtime_error','grading_error','unresolved_gold'):
            errors.append({'problem_id':problem.id,'error':row.get('error') or row['status']})
        rows.append({'problem_id':problem.id,'repeat':repeat,'latency_seconds':latency,
            'full_generated_tokens':len(state.reasoning)+row['cost']['generated_tokens'],
            'correct':bool(row['correct']),'status':row['status'],'state_id':state.id,
            'state':state.to_dict(),'decision':selected,'action_record':row,
            'fixture_only':adapter.fixture_only})
    return {'batch_id':batch_id,'configuration_id':configuration['configuration_id'],
        'configuration':configuration,'status':'failed' if errors else 'complete',
        'fixture_only':adapter.fixture_only,'gpu_count':0 if adapter.fixture_only else 1,
        'requested_batch_size':configuration['batch_size'],'actual_batch_size':len(problems),
        'admitted_at_utc':admitted_at_utc,'completed_at_utc':completed_at_utc,
        'wall_seconds':wall,'queries':rows,'errors':errors,
        'admission':'Synchronized closed batch; no simulated external arrival queue',
        'latency_scope':'Admission to full answer, including checkpoint, controller, shared batching window and instrumentation state write'}


def run(config_path,output,original_model=None,secondary_model=None):
    require(bool(original_model)==bool(secondary_model),'Supply both frozen controllers or run fixed policies only')
    model_paths={} if not original_model else {'original':original_model,'secondary':secondary_model}
    models={k:json.loads(Path(p).read_text()) for k,p in model_paths.items()}
    def preflight(config,spec,problems):
        require(config.backend in ('vllm','fixture') and config.answer_budget==4096 and
                spec['checkpoints']==[256] and spec['remaining_tokens']==5632 and spec['repeats']==1 and
                config.seeds==[42],
                'Service benchmark protocol changed')
        require(len(problems)>0 and len(problems)%8==0,'Need complete eight-question blocks')
        require(len({p.id for p in problems})==len(problems) and
                len({' '.join(p.question.split()) for p in problems})==len(problems),'Duplicate benchmark question')
        if config.backend!='fixture':
            require(config.purpose=='development' and config.data.split=='train' and
                    len(config.model.revision)==40 and all(c in '0123456789abcdef' for c in config.model.revision),
                    'Use a frozen model revision and a separately registered training-split development cohort')
        for model in models.values():
            require(not set(model['training_questions'])&{' '.join(p.question.split()) for p in problems},
                    'Resource benchmark overlaps controller training')
    config,spec,problems,backend,destination,manifest=initialize(config_path,output,'resource_benchmark',preflight)
    if not backend.fixture_only:
        require(manifest['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7',
                'Frozen inference implementation changed')
        for model in models.values():
            require(len(model['training_questions'])==320 and model['sampling']==config.to_dict()['sampling'],
                    'Frozen controller training/sampling changed')
            require(model['solver_model']==backend.metadata,'Frozen backbone/backend changed')
    cells=configurations(bool(models),config.model.id);counts={'queries':0,'batches':0,'configuration_blocks':0,'errors':0}
    manifest.update(configurations=cells,counts=counts,model_sha256={k:digest(p) for k,p in model_paths.items()},
        timing_scope='closed_batch_service_end_to_end',model_loading_excluded_from_query_metrics=True,
        batch_window_seconds=.01,source_script_sha256=digest(__file__),
        cross_configuration_exact_prefixes_guaranteed=False,
        accuracy_used_for_runtime_planning=False,started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(destination/'manifest.json',manifest);started=time.perf_counter();lock=Lock()
    try:
        with (destination/'states.jsonl').open('x') as states,(destination/'batches.jsonl').open('x') as batches:
            def save_state(item):
                with lock:states.write(json.dumps(item)+'\n');states.flush()
            with BatchingBackend(backend) as adapter:
                order=list(cells);random.Random(42).shuffle(order)
                for block_index in range(len(problems)//8):
                    block=problems[8*block_index:8*(block_index+1)]
                    rotation=(6*block_index)%len(order);current=order[rotation:]+order[:rotation]
                    for cell in current:
                        for offset in range(0,8,cell['batch_size']):
                            batch_id=f"block{block_index}:{cell['configuration_id']}:{offset}"
                            batch=measured_batch(adapter,block[offset:offset+cell['batch_size']],
                                cell,models,batch_id,0,save_state)
                            batch['block_index']=block_index
                            batches.write(json.dumps(batch)+'\n');batches.flush()
                            counts['batches']+=1;counts['queries']+=len(batch['queries']);counts['errors']+=len(batch['errors'])
                            manifest.update(counts=dict(counts),wall_s=time.perf_counter()-started)
                            write_json(destination/'manifest.json',manifest)
                            require(batch['status']=='complete','Preserve failed service batch; do not score or replace it')
                        counts['configuration_blocks']+=1
                        print(json.dumps({'block':block_index,'configuration':cell['configuration_id'],
                            **counts,'wall_s':time.perf_counter()-started}),flush=True)
            manifest['status']='complete'
    except BaseException:
        manifest['status']='interrupted';raise
    finally:
        manifest.update(counts=dict(counts),wall_s=time.perf_counter()-started,
                        finished_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(destination/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--original-model');parser.add_argument('--secondary-model')
    args=parser.parse_args();run(args.config,args.output,args.original_model,args.secondary_model)


if __name__=='__main__':main()
