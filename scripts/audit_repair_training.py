"""Independent NumPy weight/head and question-fold checks; no GPU re-training."""
from pathlib import Path
import argparse,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import max_numeric_difference
from scripts.audit_lora_study import tensors
from scripts.dense_stop_design import OLD,ENCODER
from scripts.extend_paired_repair_labels import aggregate
from scripts.paired_repair_design import PREVIOUS
from scripts.paired_repair_lora import predict_record,SCHEMA
from scripts.train_restart_risk import cached
from scripts.train_paired_repair_lora import reuse_conditionals
from scripts.train_dense_stop import observed
from scripts.advantage_head import budget_accuracy
from scripts.paired_repair_plan import plan
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


HEAD={'norm_eps':None,'norm_weight':'head.norm.weight','norm_bias':'head.norm.bias',
    'linear1_weight':'head.linear1.weight','linear1_bias':'head.linear1.bias','linear2_weight':'head.linear2.weight','linear2_bias':'head.linear2.bias'}


def weights(folder):
    r=json.loads((folder/'controller.json').read_text());path=folder/'adapter_and_head.safetensors'
    require(r['schema']==SCHEMA and digest(path)==r['adapter_and_head_sha256'] and r['frozen_base_gradients_absent']
        and not r['acting_reasoner_modified'] and not r['old_aggregate_joint_outcomes_imputed'],'Invalid trained repair declaration')
    actual=tensors(path);require(len(actual)==118 and all('.lora_' in k or k.startswith('head.') for k in actual),'Unexpected frozen/full-backbone weights')
    require(sum(a.size for a in actual.values())==r['trainable_parameters'] and all(np.isfinite(a).all() for a in actual.values()),'Invalid trainable parameters')
    require(r['warm_start_weights_sha256']==digest(ENCODER/'adapter_and_head.safetensors'),'Changed640-question warm start')
    difference=0.
    for field,name in HEAD.items():
        if name is None:continue
        a=np.asarray(r['value_head'][field]);require(a.shape==actual[name].shape,'Portable head dimensions changed')
        difference=max(difference,float(np.max(abs(a-actual[name]))))
    require(difference<1e-7,'Portable head differs from saved weights')
    return r,dict(tensor_count=len(actual),trainable_parameters=r['trainable_parameters'],head_weight_maximum_difference=difference)


def audit_round(folder,package):
    folder,package=Path(folder),Path(package);report=json.loads((folder/'PRIMARY_LOCK.json').read_text())
    old=cached()+json.loads((OLD/'training/new-training-items.json').read_text());new=json.loads((package/'new-training-items.json').read_text());items=old+new
    manifest=json.loads((package/'manifest.json').read_text());batches=read_jsonl(package/'resource-batches.jsonl')
    rebuilt=aggregate(new,batches,manifest['uniform_label_repeats'],actions=tuple(report['allowed_actions']))
    require(all(x['observed']==y['observed'] for x,y in zip(new,rebuilt)),'Representation labels differ from actual action records')
    require(len(items)==1024 and len({r['question_key'] for r in items})==1024,'Changed representation fitting lineage')
    require(report['training_manifest_sha256']==digest(package/'manifest.json') and not report['test_outcomes_read'],'Wrong training source')
    conditional=reuse_conditionals(old,new,batches,manifest['uniform_label_repeats'],tuple(report['allowed_actions']))
    oof=json.loads((folder/'OOF_PREDICTIONS.json').read_text());folds=json.loads((folder/'FOLDS.json').read_text());delta=0.;checks=[]
    for fold in range(4):
        fit=list(range(896))+[896+i for i in range(128) if (i//8)%4!=fold];held=[896+i for i in range(128) if (i//8)%4==fold]
        expected=dict(fitting_ids=[items[i]['state']['problem_id'] for i in fit],held_ids=[items[i]['state']['problem_id'] for i in held])
        require(folds[fold]==expected,'Question-held-out membership changed');r,w=weights(folder/f'outer-{fold}')
        require(r['training_question_ids']==expected['fitting_ids'] and r['seed']==542+fold and r['epochs']==4
            and r['allowed_actions']==report['allowed_actions'],'Representation fit/seed/menu changed')
        require(r['actual_conditional_question_ids']==[items[i]['state']['problem_id'] for i in fit if conditional[i]],'Conditional-label provenance changed')
        h=np.load(folder/f'outer-{fold}/held-features.npy',allow_pickle=False);require(h.shape==(32,1024) and h.dtype==np.float32 and np.isfinite(h).all(),'Changed held features')
        actual=predict_record(r,[items[i]['state'] for i in held],h)
        for i,v in zip(held,actual):delta=max(delta,max_numeric_difference(v,oof[items[i]['state']['problem_id']]))
        checks.append(w)
    r,w=weights(folder/'final');require(r['training_question_ids']==[x['state']['problem_id'] for x in items] and r['seed']==542 and r['epochs']==4,'Final representation lineage changed')
    h=np.load(folder/'FINAL_FITTING_FEATURES.npy',allow_pickle=False);require(h.shape==(1024,1024) and h.dtype==np.float32 and np.isfinite(h).all(),'Changed final fitting features')
    saved=json.loads((folder/'FINAL_FITTING_PREDICTIONS.json').read_text());actual=predict_record(r,[x['state'] for x in items],h)
    for x,v in zip(items,actual):delta=max(delta,max_numeric_difference(v,saved[x['state']['problem_id']]))
    require(set(oof)=={x['state']['problem_id'] for x in new} and delta<1e-6,'Portable OOF/final predictions do not reproduce')
    cost=json.loads((folder/'resource-model.json').read_text());states=[State.from_dict(x['state']) for x in new];values=[oof[s.problem_id] for s in states]
    for row in report['operating_points']:
        aa=sum((plan(values[i:i+8],states[i:i+8],cost,row['price'],actions=tuple(report['allowed_actions']))[0] for i in range(0,128,8)),[])
        require(aa==row['actions'] and max_numeric_difference(observed(new,aa),{k:row[k] for k in ('mc_accuracy','mc_full_generated_tokens')})<1e-8,'Training sweep changed')
    for row in report['controls']:
        require(max_numeric_difference(observed(new,row['actions']),{k:row[k] for k in ('mc_accuracy','mc_full_generated_tokens')})<1e-8,'Development control score changed')
    positive=report['operating_points'][1:];controls=report['controls'];cap=report['reference']['mc_full_generated_tokens']
    va=budget_accuracy([x['mc_full_generated_tokens'] for x in positive],[x['mc_accuracy'] for x in positive],cap)
    vb=budget_accuracy([x['mc_full_generated_tokens'] for x in controls],[x['mc_accuracy'] for x in controls],cap);gap=100*(va-vb) if np.isfinite([va,vb]).all() else None
    require((gap is None and report['same_token_advantage_pp'] is None or gap is not None and report['same_token_advantage_pp'] is not None and abs(gap-report['same_token_advantage_pp'])<1e-8)
        and report['engineering_gate_passed']==(gap is not None and gap>=2),'Engineering gate does not reproduce')
    eligible=[x for x in positive if x['mc_accuracy']>=report['reference']['mc_accuracy']-1e-12]
    primary=min(eligible or positive,key=lambda x:(0 if eligible else -x['mc_accuracy'],x['mc_full_generated_tokens'],x['price']))
    require(primary['price']==report['primary_price'],'Primary was not chosen by registered training rule')
    checks.append(w)
    return dict(status='passed',paired_repeats=manifest['uniform_label_repeats'],action_menu=report['allowed_actions'],models=5,
        new_oof_questions=128,final_fitting_questions=1024,maximum_portable_prediction_difference=delta,per_model=checks,
        actual_conditional_questions=sum(bool(x) for x in conditional),training_gate_and_primary_reproduced=True,
        gpu_encoder_rerun=False,full_optimizer_training_rerun=False,
        scope='Saved adapter tensors, portable output heads, exact training membership and all stored OOF/fitting predictions reproduce on saved features. This is not a re-execution of encoder forward or optimizer steps.')


def audit(root,output):
    root,output=Path(root),Path(output);rounds={}
    for name,package in [('round-short',PREVIOUS/'run/training'),('round-long',root/'training-long')]:
        if (root/name/'PRIMARY_LOCK.json').exists():rounds[name]=audit_round(root/name,package)
    require(bool(rounds),'No completed repair training round')
    terminal=root/'completed.json';completed=json.loads(terminal.read_text()) if terminal.exists() else {}
    failed=[]
    if not terminal.exists():
        require((root/'exit_code.txt').exists() and int((root/'exit_code.txt').read_text())!=0,'Missing completion without terminal failure evidence')
        failed=[p.name for p in root.glob('*-phase.json') if json.loads(p.read_text()).get('exit_code') not in (None,0)]
        require(bool(failed) and not (root/'model').exists() and not (root/'test').exists(),
            'Do not validate a missing completion as a selected/tested pipeline')
    if (root/'model/PRIMARY_LOCK.json').exists():
        branch=completed['selected_branch'];chosen=json.loads((root/('round-'+branch)/'PRIMARY_LOCK.json').read_text());selected=json.loads((root/'model/PRIMARY_LOCK.json').read_text())
        selected.pop('primary_configuration');require(chosen==selected and chosen['engineering_gate_passed'],'Selected model differs from training decision')
    r=dict(status='passed',rounds=rounds,models_checked=sum(x['models'] for x in rounds.values()),raw_files_changed=False,source_sha256=digest(__file__),
        pipeline_completion_record_present=terminal.exists(),failed_terminal_phases=failed,
        incomplete_rounds_not_scored=[n for n in ('round-short','round-long') if (root/n).exists() and n not in rounds],
        scope='Completed training rounds only. A passed weight/head audit does not turn a failed or interrupted pipeline into a completed serving evaluation.')
    output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(status='passed',models_checked=r['models_checked'])));return r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();audit(a.root,a.output)
