"""Supplementary token-only ablation replay, AFTER choices are committed.

Original online policies and their deployment-latency figures stay unchanged.
Dispatch measured on the local analysis CPU is reported separately and is not
combined with VM action timings as an apparent VM latency measurement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from scripts.audit_compare_study import audit_collection, digest, require
from scripts.plot_comparison import interval
from scripts.pool_gain_comparisons import compatible
from voc_controller.seal import load_choices
from voc_controller.tradeoff import _replay

PRIMARY='VoC_GainCost_lambda_0.1'


def analyze(comparisons, sealed, model_registry, seal_commit, role, samples=20000):
    require(type(samples) is int and samples>0,'Use positive bootstrap samples')
    require(bool(comparisons) and (len(comparisons)==1 or role=='pooled-supplementary'),
            'Multiple cohorts must stay supplementary')
    registry_path=Path(model_registry);registry=json.loads(registry_path.read_text())
    require(registry['test_outcomes_used'] is False,'Unexpected ablation fitting')
    expected={}
    for filename,sha in registry['models'].items():
        path=registry_path.parent/filename
        require(digest(path)==sha,'Ablation bytes changed after model seal')
        expected[json.loads(path.read_text())['policy_name']]=sha
    sources={}
    for path in sealed:
        metadata=json.loads((Path(path)/'manifest.json').read_text())
        key=metadata['comparison_manifest_sha256'],metadata['name']
        require(key not in sources,'Duplicate ablation seal')
        require(metadata['model_sha256']==expected[metadata['name']],'Sealed model differs from preregistered ablation')
        sources[key]=Path(path)
    policies={name:[] for name in (PRIMARY,*expected)}
    local_times={name:[] for name in expected};choices_changed=Counter()
    inputs=[];previous=None;question_keys=[];used_seals=set()
    for comparison in comparisons:
        manifest,items,rows,proof=audit_collection(comparison,'compare')
        require(manifest['frozen_models'][PRIMARY]['sha256']==registry['original_model_sha256'],
                'Original policy differs from preregistered reference')
        questions=[' '.join(r['state']['question'].split()) for r in items]
        if previous is not None:compatible(previous,manifest,question_keys,questions)
        previous=manifest;question_keys+=questions
        outcomes={}
        for row in rows:outcomes.setdefault((row['state_id'],row['action']),[]).append(row)
        policies[PRIMARY]+=_replay(items,outcomes,lambda item:(item['policies'][PRIMARY]['action'],0.,
                                      item['policies'][PRIMARY].get('overhead',{})))
        for name in expected:
            key=proof['sha256']['manifest.json'],name
            require(key in sources,'Missing outcome-blind choices for one cohort')
            path=sources[key];metadata,choices=load_choices(comparison,path);used_seals.add(key)
            policies[name]+=_replay(items,outcomes,lambda item:(choices[item['state_id']]['action'],0.))
            local_times[name]+=[r['controller_s'] for r in choices.values()]
            choices_changed[name]+=sum(choices[r['state_id']]['action']!=r['policies'][PRIMARY]['action'] for r in items)
        inputs.append(proof['sha256'])
    require(used_seals==sources.keys(),'Unmatched extra choice seals')
    require(len(set(question_keys))==len(question_keys),'Duplicate independent questions')
    n=len(question_keys);rng=random.Random(42)
    indices=np.asarray([rng.choices(range(n),k=n) for _ in range(samples)])
    means={};draws={};points=[]
    for name,rows in policies.items():
        rows.sort(key=lambda r:r['question_key']);means[name]={};draws[name]={}
        for metric in ('accuracy','full_generated_tokens'):
            values=np.asarray([r[metric] for r in rows]);means[name][metric]=float(values.mean())
            draws[name][metric]=values[indices].mean(axis=1)
    for name,rows in policies.items():
        point={'name':name,**means[name],'action_counts':dict(Counter(r['action'] for r in rows)),
            'pointwise_bootstrap_95':{m:interval(v) for m,v in draws[name].items()}}
        if name!=PRIMARY:
            delta={m:{'mean_difference':means[name][m]-means[PRIMARY][m],
                      'bootstrap_95':interval(draws[name][m]-draws[PRIMARY][m])}
                   for m in ('accuracy','full_generated_tokens')}
            utility=draws[name]['accuracy']-draws[PRIMARY]['accuracy']-.1*(draws[name]['full_generated_tokens']-draws[PRIMARY]['full_generated_tokens'])/1024
            delta['token_utility']={'penalty':.1,'mean_difference':delta['accuracy']['mean_difference']-.1*delta['full_generated_tokens']['mean_difference']/1024,
                                    'bootstrap_95':interval(utility)}
            point.update(paired_vs_original=delta,changed_choices_vs_original=choices_changed[name],
                local_analysis_cpu_dispatch_mean_s=sum(local_times[name])/len(local_times[name]))
        points.append(point)
    return {'analysis_role':'supplementary-offline-ablation','cohort_role':role,
        'supplementary_ablations':True,'questions':n,'points':points,
        'choice_seal_git_commit':seal_commit,'cohort_input_sha256':inputs,'model_registry_sha256':digest(model_registry),
        'choice_seals':[{'manifest_sha256':digest(path/'manifest.json'),'choices_sha256':digest(path/'choices.jsonl')}
                       for path in sources.values()],
        'source_sha256':digest(__file__),'bootstrap':{'unit':'paired question after repeat averaging','samples':samples,'seed':42},
        'note':__doc__+' Pointwise exploratory intervals; no simultaneous or population-certainty guarantee. No extra GPU rollouts, test-label fitting or replacement of the primary online result.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparisons',required=True,nargs='+')
    parser.add_argument('--sealed',required=True,nargs='+')
    parser.add_argument('--model-registry',required=True)
    parser.add_argument('--seal-commit',required=True)
    parser.add_argument('--role',required=True,choices=('primary','supplementary','pooled-supplementary'))
    parser.add_argument('--samples',default=20000,type=int)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=analyze(args.comparisons,args.sealed,args.model_registry,args.seal_commit,args.role,args.samples)
    require(not Path(args.output).exists(),'Preserve previous analysis output')
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'questions':report['questions'],'policies':len(report['points']),'token_only':True}))


if __name__=='__main__':main()
