"""Prepared fixed-recipe paired-repair representation update and training gate."""
from pathlib import Path
import gc,json,time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_head import budget_accuracy
from scripts.dense_stop_design import ACTIONS,OLD,PRICES
from scripts.dense_stop_policy import mean_values
from scripts.dense_stop_policy import plan as previous_plan
from scripts.paired_repair_plan import plan
from scripts.joint_actions_v2 import available,REFERENCE
from scripts.paired_repair_head import paired_counts
from scripts.paired_repair_lora import train_one,predict_items,LONG_ACTIONS
from scripts.restart_risk_policy import train_resources
from scripts.train_advantage_voc import prior_values
from scripts.train_dense_stop import observed,gain_means
from scripts.train_restart_risk import cached
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

DENSE=Path('artifacts/dense-stop-20261113/run')


def reuse_conditionals(old,new,batches,repeats,menu):
    require(len(old)==896 and len(new)==128,'Changed reusable paired bank')
    stage_a=read_jsonl('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl')
    advantage=read_jsonl(OLD/'training/resource-batches.jsonl')
    return ([{} for _ in range(512)]+paired_counts(old[512:640],stage_a,repeats=2,actions=menu)
        +paired_counts(old[640:],advantage,repeats=2,actions=menu)+paired_counts(new,batches,repeats=repeats,actions=menu))


def menu_means(items,menu):
    return {a:float(np.mean([r['observed'][a][0]-r['observed']['STOP'][0] for r in items if a in r['observed']])) for a in menu}


def controls(items,states,priors):
    """Replay frozen four-repeat development actions against real4/8-repeat labels."""
    old=cached()+json.loads((OLD/'training/new-training-items.json').read_text())
    original=json.loads((DENSE/'training/new-training-items.json').read_text())
    require([r['state']['problem_id'] for r in original]==[r['state']['problem_id'] for r in items],'Changed paired representation bank')
    rows=[];cost=json.loads((DENSE/'model/resource-model.json').read_text());locked=json.loads((DENSE/'model/PRIMARY_LOCK.json').read_text())
    def add(name,aa):rows.append(dict(name=name,actions=aa,**observed(items,aa)))
    menu=LONG_ACTIONS if any('CONTINUE1536' in r['observed'] for r in items) else ACTIONS
    for a in menu:add('Fixed_'+a,[a if a in available(s) else 'STOP' for s in states])
    for t in (.7,.8,.9):
        add(f'FrozenConfidence{t}',['STOP' if v['STOP']['probability']>=t or REFERENCE not in available(s) else REFERENCE for s,v in zip(states,priors)])
    for summary in locked['all_models']:
        kind=summary['kind'];oof=json.loads((DENSE/'model'/kind/'OOF_PREDICTIONS.json').read_text());vs=[oof[s.problem_id] for s in states]
        for t in (.7,.8,.9):
            add(f'{kind}_Confidence{t}',['STOP' if v['STOP']['probability']>=t or REFERENCE not in available(s) else REFERENCE for s,v in zip(states,vs)])
        for row in summary['operating_points']:add(f'{kind}_FrozenPrice{row["price"]}',row['actions'])
        mv=[]
        for i,v in enumerate(vs):
            fold=(i//8)%4;fit=old+[r for j,r in enumerate(original) if (j//8)%4!=fold]
            mv.append(mean_values([v],gain_means(fit))[0])
        for price in (0.,*PRICES):
            aa=sum((previous_plan(mv[b:b+8],states[b:b+8],cost,price)[0] for b in range(0,len(states),8)),[])
            add(f'{kind}_FrozenMean{price}',aa)
    return rows


def train(package,output,deadline):
    import torch
    package,output=Path(package),Path(output);output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    m=json.loads((package/'manifest.json').read_text());repeats=m['uniform_label_repeats']
    require(m['status']=='complete' and repeats in (4,8) and 600<deadline-time.time()<=2400,'Wrong prepared training window')
    old=cached()+json.loads((OLD/'training/new-training-items.json').read_text());new=json.loads((package/'new-training-items.json').read_text())
    require(len(old)==896 and len(new)==128 and len({r['question_key'] for r in old+new})==1024,'Changed representation lineage')
    menu=LONG_ACTIONS if any('CONTINUE1536' in r['observed'] for r in new) else ACTIONS
    batches=read_jsonl(package/'resource-batches.jsonl');counts=reuse_conditionals(old,new,batches,repeats,menu);items=old+new
    predictions={};membership=[]
    for fold in range(4):
        fit=list(range(896))+[896+i for i in range(128) if (i//8)%4!=fold]
        held=[896+i for i in range(128) if (i//8)%4==fold]
        net,record=train_one(items,counts,fit,output/f'outer-{fold}',seed=542+fold,deadline=deadline,actions=menu)
        values,hidden=predict_items(net,record,items,held);predictions.update(values)
        np.save(output/f'outer-{fold}/held-features.npy',hidden,allow_pickle=False)
        membership.append(dict(fitting_ids=[items[i]['state']['problem_id'] for i in fit],held_ids=[items[i]['state']['problem_id'] for i in held]))
        (output/'OOF_PREDICTIONS.json').write_text(json.dumps(predictions,allow_nan=False)+'\n')
        (output/'FOLDS.json').write_text(json.dumps(membership,indent=2)+'\n')
        del net,hidden;gc.collect();torch.cuda.empty_cache();print(json.dumps(dict(outer_complete=fold,oof_questions=len(predictions))),flush=True)
    net,record=train_one(items,counts,list(range(1024)),output/'final',seed=542,deadline=deadline,actions=menu)
    final,hidden=predict_items(net,record,items,list(range(1024)))
    (output/'FINAL_FITTING_PREDICTIONS.json').write_text(json.dumps(final,allow_nan=False)+'\n')
    np.save(output/'FINAL_FITTING_FEATURES.npy',hidden,allow_pickle=False)
    del net,hidden;gc.collect();torch.cuda.empty_cache()
    frozen_priors=json.loads((OLD/'model/PRIOR_VALUES.json').read_text())+prior_values(new,np.load(package/'features.npy',allow_pickle=False))
    require(len(frozen_priors)==1024,'Missing saved legacy-resource forecasts')
    physical={}
    for r,p in zip(items,frozen_priors):
        pid=r['state']['problem_id'];v={a:dict(z) for a,z in (predictions[pid] if pid in predictions else final[pid]).items()}
        for a in v:
            if a not in menu:v[a]=dict(p[a])
        physical[pid]=v
    previous=read_jsonl('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl');offset=1+max(b['block_index'] for b in previous)
    cost=train_resources(previous+[{**b,'block_index':b['block_index']+offset} for b in batches],physical)
    states=[State.from_dict(r['state']) for r in new];vs=[predictions[s.problem_id] for s in states];rows=[]
    control=controls(new,states,frozen_priors[896:])
    for price in (0.,*PRICES):
        aa=sum((plan(vs[b:b+8],states[b:b+8],cost,price,actions=menu)[0] for b in range(0,128,8)),[])
        rows.append(dict(price=price,actions=aa,**observed(new,aa)))
        mean=[]
        for i,v in enumerate(vs):
            fold=(i//8)%4;fit=old+[r for j,r in enumerate(new) if (j//8)%4!=fold]
            mean.append(mean_values([v],menu_means(fit,menu))[0])
        ma=sum((plan(mean[b:b+8],states[b:b+8],cost,price,actions=menu)[0] for b in range(0,128,8)),[])
        control.append(dict(name=f'NewMean{price}',actions=ma,**observed(new,ma)))
    for t in (.7,.8,.9):
        aa=['STOP' if v['STOP']['probability']>=t or REFERENCE not in available(s) else REFERENCE for s,v in zip(states,vs)]
        control.append(dict(name=f'NewConfidence{t}',actions=aa,**observed(new,aa)))
        if 'CONTINUE1536' in menu:
            aa=['STOP' if v['STOP']['probability']>=t or 'CONTINUE1536' not in available(s) else 'CONTINUE1536' for s,v in zip(states,vs)]
            control.append(dict(name=f'NewConfidenceLong{t}',actions=aa,**observed(new,aa)))
    control.append(dict(name='NewAccuracyOnly',**rows[0]));positive=rows[1:]
    ref=next(r for r in control if r['name']=='Fixed_CONTINUE512');cap=ref['mc_full_generated_tokens']
    a=budget_accuracy([r['mc_full_generated_tokens'] for r in positive],[r['mc_accuracy'] for r in positive],cap)
    b=budget_accuracy([r['mc_full_generated_tokens'] for r in control],[r['mc_accuracy'] for r in control],cap);gap=100*(a-b) if np.isfinite([a,b]).all() else None
    eligible=[r for r in positive if r['mc_accuracy']>=ref['mc_accuracy']-1e-12]
    primary=min(eligible or positive,key=lambda r:(0 if eligible else -r['mc_accuracy'],r['mc_full_generated_tokens'],r['price']))
    report=dict(status='complete',old_fitting_questions=896,new_fitting_questions=128,paired_repeats=repeats,
        reused_actual_two_repeat_conditional_questions=384,aggregate_only_questions=512,
        outer_models=4,final_models=1,epochs=4,primary_price=primary['price'],primary_objective='tokens',
        allowed_actions=list(menu),
        same_token_advantage_pp=gap,engineering_gate_passed=bool(gap is not None and gap>=2.),reference=ref,
        operating_points=rows,controls=control,training_manifest_sha256=digest(package/'manifest.json'),
        source_sha256=digest(__file__),encoder_updated=True,acting_solver_modified=False,test_outcomes_read=False,
        wall_seconds=time.perf_counter()-started,
        scope='Fixed-recipe training-only representation update. OOF new questions excluded from encoder/head fitting, but selection and reused upstream training are not a nested estimate of the development procedure. Requires fresh physical-cost calibration and independent evaluation.')
    for name,value in [('PRIMARY_LOCK.json',report),('resource-model.json',cost),('mean-gains.json',menu_means(items,menu))]:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('package','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    r=train(a.package,a.output,a.deadline);print(json.dumps({k:r[k] for k in ('status','paired_repeats','same_token_advantage_pp','engineering_gate_passed','wall_seconds')}))
