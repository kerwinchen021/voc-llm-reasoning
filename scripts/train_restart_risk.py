"""Retrain value/utility ranking and empirical tail-risk heads on cached fitting data."""
from __future__ import annotations
import gc,json,time,shutil
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.restart_risk_design import PREVIOUS,REGISTRY,PRICES,configurations
from scripts.restart_risk_policy import train_resources,plan,cross_calibrate
from scripts.train_tail_stage import partitions
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

def utility_loss(raw,target,mask,price=0.):
    """Masked BCE +0.1 cost Huber +0.25 paired gain MSE +0.2 multi-price utility ranking."""
    import torch
    from torch.nn import functional as F
    from scripts.lora_value_controller import combine
    from scripts.lora_value_math import REF
    logits,cost=combine(raw);weights=mask.float();den=weights.sum().clamp_min(1)
    bce=(F.binary_cross_entropy_with_logits(logits,target[:,:,0],reduction='none')*weights).sum()/den
    huber=(F.smooth_l1_loss(cost,target[:,:,1:],reduction='none').mean(-1)*weights).sum()/den
    actual_gain=target[:,:,0]-target[:,REF:REF+1,0];gain=logits.sigmoid()-logits[:,REF:REF+1].sigmoid()
    paired=mask&mask[:,REF:REF+1];paired=paired.clone();paired[:,REF]=False
    gain_loss=((gain-actual_gain).square()*paired).sum()/paired.sum().clamp_min(1)
    truth=target[:,:,0]-price*target[:,:,1];estimate=logits.sigmoid()-price*cost[:,:,0]
    diff=truth[:,:,None]-truth[:,None,:];pred=estimate[:,:,None]-estimate[:,None,:]
    eligible=mask[:,:,None]&mask[:,None,:];w=diff.abs()*eligible
    rank=(F.softplus(-diff.sign()*pred/.1)*w).sum()/w.sum().clamp_min(1)
    return bce+.1*huber+.25*gain_loss+.2*rank,dict(bce=float(bce.detach()),cost=float(huber.detach()),gain=float(gain_loss.detach()),ranking=float(rank.detach()))

def cached():
    return json.loads((PREVIOUS/'old512-training-items.json').read_text())['items']+json.loads((PREVIOUS/'run/training/new-training-items.json').read_text())

def select_primary(items,predictions,cost,batches):
    reference=np.mean([r['observed'].get('CONTINUE512',r['observed']['STOP'])[0] for r in items[512:]])
    rows=[]
    for price in PRICES:
        scores=[];resources=[];ref_chosen=0
        for block in range(16):
            group=items[512+8*block:512+8*(block+1)];states=[State.from_dict(r['state']) for r in group]
            evidence=next(b for b in batches if b['block_index']==block);prefix=evidence['prefix_wall_seconds']
            actions,r,meta=plan([predictions[s.problem_id] for s in states],states,cost,price=price,prefix_seconds=prefix,feature_seconds=.2)
            scores.extend([row['observed'][a][0] for row,a in zip(group,actions)])
            resources.append([r['batch_seconds'],r['mean_latency_seconds']]);ref_chosen+=meta['reference_selected']
        avg=np.mean(resources,axis=0);rows.append(dict(price=price,mc_accuracy=float(np.mean(scores)),predicted_wall_seconds=float(avg[0]),predicted_mean_latency_seconds=float(avg[1]),reference_batches=int(ref_chosen)))
    eligible=[r for r in rows if r['price']>0 and r['mc_accuracy']>=reference-1e-12]
    candidates=eligible or [r for r in rows if r['price']>0]
    base=np.array([max(r['predicted_wall_seconds'] for r in rows),max(r['predicted_mean_latency_seconds'] for r in rows)])
    key=lambda r: ((0 if eligible else -r['mc_accuracy']),r['predicted_wall_seconds']/base[0]+r['predicted_mean_latency_seconds']/base[1],r['price'])
    winner=min(candidates,key=key)
    return dict(primary_price=winner['price'],primary_configuration='Qwen/Qwen3-0.6B::RiskVoC_price_'+f"{winner['price']:g}"+'_batch_8',selection_used_fresh_outcomes=False,reference_mc_accuracy=float(reference),all_prices=rows,selection_rule=json.loads(REGISTRY.read_text())['primary_rule'],scope='Training-OOF MC action replay and predicted mixed-plan resources; not independent savings or physical measurement.')

def train(output,gpu_rate,deadline):
    import torch
    from scripts.lora_value_controller import train_one,predict_items
    output=Path(output);output.mkdir(parents=True,exist_ok=False);items=cached();reg=json.loads(REGISTRY.read_text())
    require(len(items)==640 and torch.cuda.is_available(),'Require cached640 and allocated GPU')
    for path,sha in reg['training_input_sha256'].items():require(digest(path)==sha,'Changed cached training input')
    predicted={};records=[];started=time.perf_counter()
    for number,fold in enumerate(partitions(512,128)):
        net,record=train_one(items,fold['fit'],output/f'outer-{number}',epochs=4,seed=242+number,deadline=deadline,loss_fn=utility_loss,prices=PRICES)
        values,hidden=predict_items(net,record,items,fold['validation']);predicted.update(values)
        np.save(output/f'outer-{number}'/'held-features.npy',hidden,allow_pickle=False);records.append(fold)
        del net,hidden;gc.collect();torch.cuda.empty_cache()
    net,record=train_one(items,list(range(640)),output/'final',epochs=4,seed=242,deadline=deadline,loss_fn=utility_loss,prices=PRICES)
    del net;gc.collect();torch.cuda.empty_cache()
    source_manifest=json.loads((PREVIOUS/'run/training/manifest.json').read_text())
    record.update(family='joint_lora_action_values',encoder=dict(family='semantic_math',semantic_width=1024),solver_model=source_manifest['model'],sampling=source_manifest['run_config']['sampling'],gpu_usd_per_hour=gpu_rate,training_question_count=640,requires_learned_features=True,restart_trainer_source_sha256=digest(__file__))
    (output/'final/controller.json').write_text(json.dumps(record,indent=2)+'\n');shutil.copyfile(output/'final/controller.json',output/'controller.json');shutil.copyfile(output/'final/adapter_and_head.safetensors',output/'adapter_and_head.safetensors')
    batches=read_jsonl(PREVIOUS/'run/training/resource-batches.jsonl');cost=train_resources(batches,predicted);cost['value_model_sha256']=digest(output/'controller.json')
    (output/'resource-model.json').write_text(json.dumps(cost,indent=2)+'\n');(output/'OOF_PREDICTIONS.json').write_text(json.dumps(predicted)+'\n')
    calibrated,calibration=cross_calibrate(items[512:],predicted);cost['probability_calibration']=calibration
    (output/'resource-model.json').write_text(json.dumps(cost,indent=2)+'\n')
    (output/'CALIBRATED_OOF_PREDICTIONS.json').write_text(json.dumps(calibrated)+'\n')
    primary=select_primary(items,calibrated,cost,batches);(output/'PRIMARY_LOCK.json').write_text(json.dumps(primary,indent=2)+'\n')
    report=dict(status='complete',cached_fit_questions=640,outer_folds=records,epochs=4,prices=list(PRICES),loss=utility_loss.__doc__,source_sha256=digest(__file__),input_sha256=reg['training_input_sha256'],fresh_outcomes_used=False,solver_modified=False,wall_seconds=time.perf_counter()-started,primary=primary,scope='Reused prior fitting data only. OOF value predictions, grouped resource calibration and training-side selection are not a nested whole-pipeline performance estimate.')
    (output/'TRAINING_REPORT.json').write_text(json.dumps(report,indent=2)+'\n');return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('output','gpu-rate','deadline'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=train(a.output,float(a.gpu_rate),float(a.deadline));print(json.dumps({'status':r['status'],'primary':r['primary']['primary_configuration']}))
