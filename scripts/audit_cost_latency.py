"""Audit real service measurements before estimating physical-resource envelopes."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess

from scripts.audit_budget_trial import CORE_SHA,require_committed_files
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import check_grades,max_numeric_difference
from scripts.cost_latency_metrics import summarize_batches
from scripts.measure_cost_latency import configurations,decision
from scripts.resource_prefix_diagnostics import summarize_prefixes
from scripts.verify_resource_prices import verify as verify_prices,utc
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def verify_query(query,configuration,models):
    state=State.from_dict(query['state']);row=query['action_record'];selected=query['decision']
    require(not query['fixture_only'] and query['repeat']==0 and state.id==query['state_id']==row['state_id'] and
            state.problem_id==query['problem_id']==row['problem_id'],'Query identity/fixture mismatch')
    require(state.remaining==5632 and state.prefix_seed==42 and 0<len(state.reasoning)<=256 and
            state.finish_reason in ('length','think_end'),'Checkpoint protocol changed')
    require(row['seed']==derived_seed(42,state.id,'rollout:0') and row['fixture_only'] is False and
            row['status'] in ('ok','invalid_answer','premature_eos') and row['error'] is None,
            'Frozen seed, real origin or outcome status changed')
    require(row['cost']['complete'] and row['action']==('CONTINUE' if selected['budget'] else 'STOP') and
            row['verification'] is None,'Incomplete or changed action')
    regenerated=decision(configuration,models,state)
    expected=json.loads(json.dumps({k:v for k,v in regenerated.items() if k!='controller_s'}))
    require(max_numeric_difference(expected,{k:v for k,v in selected.items() if k!='controller_s'})<=1e-8,
            'Frozen service decision did not reproduce')
    require(math.isfinite(selected['controller_s']) and selected['controller_s']>=0,'Invalid controller timing')
    cont=row['continuation'];answer=row['answer'];budget=selected['budget'];prefix=list(state.prompt+state.reasoning)
    require((cont is not None)==bool(budget),'Action continuation mismatch')
    if cont:
        require(len(cont['token_ids'])<=budget and row['intervention_prefix_token_ids']==prefix+cont['token_ids'],
                'Continuation exceeded budget or changed prefix')
    if answer:require(len(answer['token_ids'])<=4096,'Truncated or changed final-answer allowance')
    generated=sum(len(g['token_ids']) for g in (cont,answer) if g)
    submitted=(len(prefix) if cont else 0)+(len(prefix)+(len(cont['token_ids']) if cont else 0)+
                len(row['finalization_token_ids']) if answer else 0)
    cost=row['cost']
    require(all(type(cost[k]) in (int,float) and math.isfinite(cost[k]) and cost[k]>=0 for k in
        ('generated_tokens','input_tokens_submitted','inference_calls','inference_s','solver_s','tool_s')),
        'Nonfinite or negative measured cost')
    require(query['latency_seconds']+1e-6>=state.prefix_wall_s+selected['controller_s']+cost['solver_s'],
            'Request timing omitted prefix/controller/action work')
    require(generated==cost['generated_tokens'] and query['full_generated_tokens']==len(state.reasoning)+generated and
            cost['input_tokens_submitted']==submitted and cost['inference_calls']==int(cont is not None)+int(answer is not None),
            'Full token/call ledger mismatch')
    require(cost['tool_calls']==0 and cost['tool_s']==0 and
            abs(cost['inference_s']-sum(g['elapsed_s'] for g in (cont,answer) if g))<1e-7,
            'Unregistered tool use or generation time ledger mismatch')
    require(type(query['correct']) is bool and query['correct']==row['correct'] and
            query['status']==row['status'],'Query grading summary changed')
    return row


def audit(runs,original_model,secondary_model,choice_commit,official_train,price_snapshot,machine_record):
    import pyarrow.parquet as pq
    registry=json.loads(Path('examples/cohorts/cost-latency-20261109/manifest.json').read_text())
    require(digest(official_train)==registry['official_train_parquet_sha256'],'Official train snapshot changed')
    price=verify_prices(json.loads(Path(price_snapshot).read_text()),json.loads(Path(machine_record).read_text()))
    models={k:json.loads(Path(p).read_text()) for k,p in [('original',original_model),('secondary',secondary_model)]}
    model_hashes={k:digest(p) for k,p in [('original',original_model),('secondary',secondary_model)]}
    require(model_hashes=={'original':'3abc524ac4297f8d9fd11d0d8b3af78d03fd08c362f08350bffb2b39133a59fd',
                          'secondary':'9b991d3b64fd57cb102a2003de852d6b6a762276569a0186ed1c728633abc277'},
            'Resource benchmark controller differs from the registered frozen pair')
    candidates={m['model_id']:m['revision'] for m in registry['models']};reports=[];all_batches=[];sealed={};all_saved=[]
    for directory in map(Path,runs):
        sealed.update(require_committed_files([directory/'manifest.json',directory/'states.jsonl'],choice_commit))
        m=json.loads((directory/'manifest.json').read_text());backend=m['model'];mid=backend['model_id']
        require(m['status']=='complete' and m['purpose']=='resource_benchmark' and not m['fixture_only'] and
                m['source_sha256']==CORE_SHA and m['graders']==['numeric_v2'] and
                m['accuracy_used_for_runtime_planning'] is False,'Incomplete/fixture or changed benchmark protocol')
        source=subprocess.check_output(['git','show',m['git_commit']+':scripts/measure_cost_latency.py'])
        require(hashlib.sha256(source).hexdigest()==m['source_script_sha256'],'Executed measurement source differs')
        require(mid in candidates and backend['resolved_revision']==candidates[mid] and backend['backend']=='vllm' and
                backend['dtype']=='float16' and backend['prefix_caching'] is False and backend['device']=='cuda',
                'Unregistered solver, precision, cache or device')
        include=mid=='Qwen/Qwen3-0.6B';cells=configurations(include,mid)
        require(m['configurations']==cells and m['model_sha256']==(model_hashes if include else {}),
                'Frozen policy suite or controller bytes changed')
        if include:require(all(model['solver_model']==backend for model in models.values()),'Controller backbone mismatch')
        require(m['dataset']['sha256'] in {registry['cohort_sha256'][n] for n in
                ('pilot8.jsonl','extension8.jsonl','extension16.jsonl')},'Unregistered resource cohort')
        require(m['settings']['checkpoints']==[256] and m['settings']['remaining_tokens']==5632 and
                m['settings']['step_tokens']==1536 and m['settings']['repeats']==1 and
                m['settings']['actions']==['STOP','CONTINUE'] and m['run_config']['answer_budget']==4096 and
                m['run_config']['sampling']==models['original']['sampling'] and m['run_config']['seeds']==[42],
                'Registered service intervention or sampling protocol changed')
        cohort_name=next(n for n in ('pilot8.jsonl','extension8.jsonl','extension16.jsonl')
                         if registry['cohort_sha256'][n]==m['dataset']['sha256'])
        ids=[r['id'] for r in read_jsonl(Path('examples/cohorts/cost-latency-20261109')/cohort_name)]
        random.Random(42).shuffle(ids);require(ids==m['dataset']['ids'],'Resource question order changed')
        batches=read_jsonl(directory/'batches.jsonl');saved=read_jsonl(directory/'states.jsonl')
        all_saved.extend(saved)
        state_keys={};actions=[];items=[]
        for item in saved:
            key=(item['batch_id'],item['state_id'])
            require(key not in state_keys and not item['fixture_only'],'Duplicate/fixture saved resource state')
            state_keys[key]=item
        order=list(cells);random.Random(42).shuffle(order);expected=[]
        for block in range(len(ids)//8):
            rotation=(6*block)%len(order);current=order[rotation:]+order[:rotation]
            for cell in current:
                for offset in range(0,8,cell['batch_size']):
                    expected.append((f"block{block}:{cell['configuration_id']}:{offset}",cell,
                                     ids[8*block+offset:8*block+offset+cell['batch_size']]))
        require(len(expected)==len(batches),'Missing service batches')
        for batch,(bid,cell,expected_ids) in zip(batches,expected):
            require(batch['batch_id']==bid and batch['configuration']==cell and
                    batch['configuration_id']==cell['configuration_id'] and not batch['fixture_only'] and
                    batch['gpu_count']==1 and batch['status']=='complete' and not batch['errors'],
                    'Batch order/configuration/real execution changed')
            require([r['problem_id'] for r in batch['queries']]==expected_ids,'Lost or reordered request')
            elapsed=(utc(batch['completed_at_utc'])-utc(batch['admitted_at_utc'])).total_seconds()
            require(abs(elapsed-batch['wall_seconds'])<.1,'UTC and monotonic batch clocks disagree')
            for query in batch['queries']:
                key=(bid,query['state_id']);item=state_keys.pop(key,None)
                require(item and item['state']==query['state'] and item['decision']==query['decision'] and
                        item['configuration_id']==cell['configuration_id'] and item['repeat']==0,
                        'Pre-answer causal state/decision record changed')
                actions.append(verify_query(query,cell,models));items.append({'state':query['state']})
        require(not state_keys and m['counts']=={'queries':len(items),'batches':len(batches),
            'configuration_blocks':len(cells)*len(ids)//8,'errors':0},'Manifest/query/state counts differ')
        require(not set(models['original']['training_questions'])&{' '.join(i['state']['question'].split()) for i in items},
                'Resource questions overlap frozen controller training')
        grades=check_grades(items,actions,{'train':pq.read_table(official_train).to_pylist()},'numeric_v2')
        all_batches.extend(batches)
        reports.append({'directory':directory.as_posix(),'model':mid,'questions_per_configuration':len(ids),
            'cohort':cohort_name,'grades_reproduced':grades,'measured_configuration_count':len(cells),
            'sha256':{n:digest(directory/n) for n in ('manifest.json','states.jsonl','batches.jsonl')}})
    # Collector batch IDs repeat across disjoint pilot/extension runs. Namespace
    # IDs only in this in-memory aggregation; raw experiment bytes stay intact.
    unique=[]
    for index,batch in enumerate(all_batches):unique.append({**batch,'batch_id':f'aggregate:{index}:'+batch['batch_id']})
    summary=summarize_batches(unique,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour'])
    return {'status':'passed','runs':reports,'summary':summary,'price':price,
        'prefix_diagnostics':summarize_prefixes(all_saved),
        'prefix_diagnostic_source_sha256':digest(Path(__file__).with_name('resource_prefix_diagnostics.py')),
        'price_snapshot_sha256':digest(price_snapshot),'machine_record_sha256':digest(machine_record),
        'frozen_controller_sha256':model_hashes,'choice_seal_commit':choice_commit,
        'committed_choice_files_sha256':sealed,'raw_files_rewritten':False,
        'scope':'Exploratory development benchmark; measured configurations, not a new held-out primary endpoint.',
        'audit_source_sha256':digest(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',required=True,nargs='+')
    for name in ('original-model','secondary-model','choice-commit','official-train','price-snapshot','machine-record','output'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();report=audit(args.runs,args.original_model,args.secondary_model,args.choice_commit,
        args.official_train,args.price_snapshot,args.machine_record)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'runs':len(report['runs']),
                      'configurations':len(report['summary']['configurations'])}))


if __name__=='__main__':main()
