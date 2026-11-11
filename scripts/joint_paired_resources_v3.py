"""Training-only experiment: regress within-prefix resource differences directly.

This module does not replace the frozen v2 GPU generator. Models from its CLI
are development artifacts until separately registered and physically evaluated.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scripts.audit_compare_study import digest,require
from scripts.joint_actions_v2 import REFERENCE,RESOURCE_FIELDS,resource_features


def fit_resources(batches,predictions_by_id,ridge_alpha=1.):
    references={(b['block_index'],b['repeat']):b for b in batches
        if b['kind']=='uniform' and b['target_action_id']==REFERENCE}
    require(len(references)==sum(b['kind']=='uniform' and b['target_action_id']==REFERENCE for b in batches),
        'Duplicate within-block resource reference')
    def values(b):
        x=resource_features([predictions_by_id[q['state']['problem_id']] for q in b['queries']],
            [q['decision']['action_id'] for q in b['queries']])
        y=np.array([b['action_wall_seconds'],np.mean([q['latency_seconds'] for q in b['queries']])])
        return x,y
    pairs={key:values(b) for key,b in references.items()};xs=[];ys=[]
    for b in batches:
        key=b['block_index'],b['repeat'];require(key in pairs,'Missing paired same-block/same-repeat reference')
        ref=references[key]
        require([q['state']['problem_id'] for q in b['queries']]==[q['state']['problem_id'] for q in ref['queries']],
            'Resource contrast does not share the same question block')
        x,y=values(b);rx,ry=pairs[key];xs.append(x-rx);ys.append(y-ry)
    require(len(xs)>len(RESOURCE_FIELDS),'Too few paired resource contexts')
    # Small absolute-reference anchors identify the intercept; the primary
    # same-resource decision depends on differences, whose intercept cancels.
    anchors=[pairs[k] for k in sorted(pairs)];weight=.25
    x=np.r_[xs,weight*np.array([r[0] for r in anchors])]
    y=np.r_[ys,weight*np.array([r[1] for r in anchors])]
    penalty=np.sqrt(ridge_alpha)*np.eye(len(RESOURCE_FIELDS));penalty[0,0]=0.
    return {name:nnls(np.r_[x,penalty],np.r_[y[:,j],np.zeros(len(RESOURCE_FIELDS))],maxiter=2000)[0].tolist()
        for j,name in enumerate(('action_wall_seconds','action_mean_latency_seconds'))}


def train(package,old_training,output,gpu_rate,boosted=False):
    from scripts import train_joint_actions_v2 as original
    from scripts.joint_budgeted_v3 import choose as budgeted_choose
    prior=original.fit_resources;prior_choose=original.choose
    prior_value=original.fit_value;prior_predict=original.predict;prior_families=original.VALUE_FAMILIES
    try:
        original.fit_resources=fit_resources
        original.choose=budgeted_choose
        if boosted:
            from scripts import joint_boosted_value_v3 as trees
            original.fit_value=trees.fit_value;original.predict=trees.predict
            original.VALUE_FAMILIES=(*prior_families,*trees.FAMILIES)
        model,report=original.train(package,old_training,output,gpu_rate)
    finally:
        original.fit_resources=prior;original.choose=prior_choose
        original.fit_value=prior_value;original.predict=prior_predict;original.VALUE_FAMILIES=prior_families
    model['resource_training']='paired_within_block_differences_with_weak_absolute_reference_anchors'
    model['resource_training_source_sha256']=digest(__file__)
    model['deployment_policy']='joint_budgeted_v3'
    model['allocator_source_sha256']=digest('scripts/joint_budgeted_v3.py')
    model['value_dispatch_source_sha256']=digest('scripts/joint_boosted_value_v3.py')
    model['head_confidence_dispatch_source_sha256']=digest('scripts/joint_confidence_value_v3.py')
    if boosted:model['boosted_value_source_sha256']=digest('scripts/joint_boosted_value_v3.py')
    report['resource_training']=model['resource_training'];report['resource_training_source_sha256']=digest(__file__)
    report['allocator_source_sha256']=model['allocator_source_sha256']
    report['value_dispatch_source_sha256']=model['value_dispatch_source_sha256']
    report['head_confidence_dispatch_source_sha256']=model['head_confidence_dispatch_source_sha256']
    report['boosted_candidates_included']=boosted
    report['scope']='Training-only paired-resource/budgeted development. No reference-accuracy floor and0.25s predictive controller reserve. Actual paid work remains measured. Original value model selection and independent v2 experiment remain unchanged; no new GPU result claimed.'
    for name,row in (('controller.json',model),('TRAINING_REPORT.json',report)):
        (Path(output)/name).write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    import shutil
    snapshot=Path(output)/'executed_source';snapshot.mkdir()
    for name in ('joint_paired_resources_v3.py','joint_budgeted_v3.py','joint_boosted_value_v3.py','joint_confidence_value_v3.py',
        'train_joint_actions_v2.py','joint_actions_v2.py','joint_value_v2.py'):
        shutil.copyfile(Path('scripts')/name,snapshot/name)
    return model,report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('package','old-training','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--gpu-rate',required=True,type=float);p.add_argument('--boosted',action='store_true');a=p.parse_args()
    _,r=train(a.package,a.old_training,a.output,a.gpu_rate,a.boosted)
    print(json.dumps({'training_only_paired_resource_check_complete':True,'nested_mc_gain':r['nested_accuracy_gain_mean'],
        'nested_token_saving_percent':r['nested_full_token_saving_percent'],'deployed_v2_changed':False}))
