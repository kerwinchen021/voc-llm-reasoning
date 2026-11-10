"""Account for real service batches without treating latency as amortized cost.

This module never starts inference, defines an accuracy/compute preference,
or invents a dollar rate. Optional dollar inputs must have a separate verified
price record; raw allocated seconds remain available without one.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from scripts.audit_compare_study import require


def nonnegative(value,label):
    require(type(value) in (int,float) and math.isfinite(value) and value>=0,
            'Invalid '+label)
    return float(value)


def summarize_batches(batches,gpu_usd_per_hour=None,cpu_memory_usd_per_hour=None):
    require(bool(batches),'Need observed batches')
    require((gpu_usd_per_hour is None)==(cpu_memory_usd_per_hour is None),
            'GPU and CPU/memory rates must be supplied together or both absent')
    if gpu_usd_per_hour is not None:
        nonnegative(gpu_usd_per_hour,'GPU price');nonnegative(cpu_memory_usd_per_hour,'CPU/memory price')
    cells=defaultdict(list);ids=set()
    for batch in batches:
        require(batch['batch_id'] not in ids and batch['status']=='complete','Duplicate or incomplete batch')
        ids.add(batch['batch_id']);wall=nonnegative(batch['wall_seconds'],'batch wall time')
        require(wall>0 and type(batch['gpu_count']) is int and batch['gpu_count']>0,'Need a timed GPU allocation')
        rows=batch['queries']
        require(len(rows)==batch['actual_batch_size'] and 0<len(rows)<=batch['requested_batch_size'],
                'Lost, added or silently dropped batch queries')
        for row in rows:
            latency=nonnegative(row['latency_seconds'],'request latency')
            require(latency<=wall+1e-6 and type(row['correct']) is bool,'Invalid request completion or correctness')
            require(type(row['full_generated_tokens']) is int and row['full_generated_tokens']>=0,
                    'Invalid complete token ledger')
            require(row['status'] not in ('runtime_error','grading_error','unresolved_gold'),
                    'Do not publish an incomplete/error benchmark')
        cells[batch['configuration_id']].append(batch)
    reports=[];cohorts=[]
    for name,values in sorted(cells.items()):
        rows=[r for batch in values for r in batch['queries']]
        keys=[(r['problem_id'],r['repeat']) for r in rows]
        require(len(keys)==len(set(keys)),'Duplicate question/repeat in a service configuration')
        cohorts.append(set(keys))
        total_wall=sum(b['wall_seconds'] for b in values)
        gpu_seconds=sum(b['gpu_count']*b['wall_seconds'] for b in values)
        latencies=np.array([r['latency_seconds'] for r in rows],float);n=len(rows)
        reports.append({'configuration_id':name,'query_count':n,'batch_count':len(values),
            'accuracy':sum(r['correct'] for r in rows)/n,
            'full_generated_tokens':sum(r['full_generated_tokens'] for r in rows)/n,
            'request_latency_mean_seconds':float(latencies.mean()),
            'request_latency_p50_seconds':float(np.quantile(latencies,.5)),
            'request_latency_p95_seconds':float(np.quantile(latencies,.95)),
            'allocated_gpu_seconds_per_query':gpu_seconds/n,
            'allocated_vm_seconds_per_query':total_wall/n,'queries_per_vm_second':n/total_wall,
            'gpu_usd_per_query':gpu_seconds/n*gpu_usd_per_hour/3600 if gpu_usd_per_hour is not None else None,
            'gpu_cpu_memory_usd_per_query':(gpu_seconds*gpu_usd_per_hour+total_wall*cpu_memory_usd_per_hour)/n/3600
                if gpu_usd_per_hour is not None else None,
            'dollar_rates_supplied':gpu_usd_per_hour is not None})
    require(all(c==cohorts[0] for c in cohorts),'Service configurations must cover the same question/repeat cohort')
    return {'configurations':reports,'physical_time_cost_separate':True,
        'money_accounting':'Sum allocated batch GPU/VM seconds divided by all completed queries, multiplied by separately verified hourly rates.',
        'latency_accounting':'Observed per-request completion latency; never divided by batch size.',
        'exclusions':'Model loading, idle time, storage and network are experiment/session costs, reported separately.',
        'invoice_claim':False,'synthetic_measurements_added_by_aggregator':False,
        'input_origin_check':'Caller must audit backend metadata, raw hashes and fixture flags before publication.',
        'price_source_check':'Caller must independently verify currency, region, resource counts, SKU and effective rates.'}
