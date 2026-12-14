"""Frozen-encoder gain training on new four-repeat labels; no test outcomes."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_models import fit,predict
from scripts.advantage_head import budget_accuracy
from scripts.dense_stop_design import OLD,REGISTRY,PRICES,KINDS,ACTIONS
from scripts.dense_stop_policy import mean_values,plan
from scripts.joint_actions_v2 import available,REFERENCE
from scripts.restart_risk_policy import train_resources
from scripts.train_advantage_voc import prior_values
from scripts.train_restart_risk import cached
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def coherent(values):
    for row in values:
        p=row['STOP']['probability']
        for a,v in row.items():
            g=0. if a=='STOP' else float(np.clip(v['gain_over_stop'],-p,1-p))
            v.update(gain_over_stop=g,probability=p+g)
    return values


def gain_means(items):
    result={}
    for a in ACTIONS:
        rows=[r for r in items if a in r['observed']]
        result[a]=float(np.mean([r['observed'][a][0]-r['observed']['STOP'][0] for r in rows]))
    return result


def observed(items,actions):
    require(len(items)==len(actions) and all(a in r['observed'] for r,a in zip(items,actions)), 'Unobserved action in development replay')
    return dict(mc_accuracy=float(np.mean([r['observed'][a][0] for r,a in zip(items,actions)])),
        mc_full_generated_tokens=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(items,actions)])))


def validate_paired(items,batches):
    by_id={r['state']['problem_id']:r for r in items};samples={pid:{} for pid in by_id}
    require(len(by_id)==len(items),'Duplicate fitting question')
    for b in batches:
        if b['kind']!='uniform':continue
        a=b['target_action_id'];repeat=b['repeat']
        require(a in ACTIONS and type(repeat) is int and 0<=repeat<4,'Changed paired action/repeat')
        for q in b['queries']:
            pid=q['state']['problem_id'];r=by_id[pid]
            require(State.from_dict(q['state']).id==State.from_dict(r['state']).id,'Different paired prefix')
            if a not in r['observed']:continue
            require(q['decision']['action_id']==a and q['correct']==q['action_record']['correct'],'Wrong paired intervention')
            row=samples[pid].setdefault(a,{})
            require(repeat not in row,'Duplicate paired outcome')
            row[repeat]=[float(q['correct']),q['action_record']['cost']['generated_tokens']/1024,
                q['action_record']['cost']['input_tokens_submitted']/1024]
    for r in items:
        for a,truth in r['observed'].items():
            require(a in ACTIONS and set(samples[r['state']['problem_id']].get(a,{}))==set(range(4)),'Incomplete four-repeat labels')
            actual=np.mean(list(samples[r['state']['problem_id']][a].values()),axis=0)
            require(np.allclose(actual,truth,rtol=0,atol=1e-10),'Aggregate label differs from actual paired outcomes')


def train(package,output,deadline):
    package,output=Path(package),Path(output);output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    reg=json.loads(REGISTRY.read_text());manifest=json.loads((package/'manifest.json').read_text())
    require(manifest['status']=='complete' and manifest['uniform_label_repeats']==4,'Incomplete four-repeat labels')
    old=cached()+json.loads((OLD/'training/new-training-items.json').read_text())
    new=json.loads((package/'new-training-items.json').read_text());items=old+new;n=len(new);base=len(old)
    require(base==896 and n==128 and len({r['question_key'] for r in items})==len(items),'Changed training lineage')
    new_batches=read_jsonl(package/'resource-batches.jsonl');validate_paired(new,new_batches)
    h_old=np.r_[np.load(OLD/'model/old-features.npy'),np.load(OLD/'training/features.npy')]
    hidden=np.r_[h_old,np.load(package/'features.npy')];require(hidden.shape==(1024,1024),'Changed frozen features')
    prior_old=json.loads((OLD/'model/PRIOR_VALUES.json').read_text());priors=prior_old+prior_values(new,hidden[base:])
    require(len(priors)==len(items),'Prior-feature mismatch')
    states=[State.from_dict(r['state']) for r in new]
    # Use the already measured old resource head during gain selection. The new
    # resource fit below is separate and is not needed by the token objective.
    old_cost=json.loads((OLD/'model/resource-model.json').read_text())
    controls=[]
    for a in ACTIONS:
        controls.append(dict(name='Fixed_'+a,**observed(new,[a if a in available(s) else 'STOP' for s in states])))
    for t in (.7,.8,.9):
        aa=['STOP' if v['STOP']['probability']>=t or REFERENCE not in available(s) else REFERENCE for s,v in zip(states,priors[base:])]
        controls.append(dict(name=f'FrozenConfidence{t}',**observed(new,aa)))
    reference=next(r for r in controls if r['name']=='Fixed_CONTINUE512')
    summaries=[];models={};predictions_by_kind={}
    for kind in KINDS:
        require(time.time()<deadline,'Protected fitting deadline')
        dst=output/kind;dst.mkdir();oof={};mean_oof={};membership=[]
        for fold in range(4):
            held=[base+i for i in range(n) if (i//8)%4==fold]
            ids=list(range(base))+[base+i for i in range(n) if (i//8)%4!=fold]
            head=fit([items[i] for i in ids],[priors[i] for i in ids],kind,old_count=base,hidden=hidden[ids])
            vs=coherent(predict(head,[items[i]['state'] for i in held],[priors[i] for i in held],hidden=hidden[held]))
            avg=gain_means([items[i] for i in ids]);means=mean_values(vs,avg)
            oof.update({items[i]['state']['problem_id']:v for i,v in zip(held,vs)})
            mean_oof.update({items[i]['state']['problem_id']:v for i,v in zip(held,means)})
            (dst/f'fold-{fold}.json').write_text(json.dumps(head)+'\n')
            membership.append(dict(fitting_ids=[items[i]['state']['problem_id'] for i in ids],held_ids=[items[i]['state']['problem_id'] for i in held]))
        values=[oof[s.problem_id] for s in states];rows=[];local_controls=list(controls)
        for p in (0.,*PRICES):
            aa=plan(values,states,old_cost,p)[0] if n<=8 else sum((plan(values[b:b+8],states[b:b+8],old_cost,p)[0] for b in range(0,n,8)),[])
            rows.append(dict(price=p,actions=aa,**observed(new,aa)))
            ma=sum((plan([mean_oof[s.problem_id] for s in states[b:b+8]],states[b:b+8],old_cost,p)[0] for b in range(0,n,8)),[])
            local_controls.append(dict(name=f'MeanGain{p}',**observed(new,ma)))
        for t in (.7,.8,.9):
            aa=['STOP' if v['STOP']['probability']>=t or REFERENCE not in available(s) else REFERENCE for s,v in zip(states,values)]
            local_controls.append(dict(name=f'MatchedConfidence{t}',**observed(new,aa)))
        local_controls.append(dict(name='AccuracyOnly',**{k:rows[0][k] for k in ('mc_accuracy','mc_full_generated_tokens')}))
        positive=rows[1:];x=[r['mc_full_generated_tokens'] for r in positive];y=[r['mc_accuracy'] for r in positive]
        scores=[budget_accuracy(x,y,reference['mc_full_generated_tokens']*q) for q in (.6,.8,1.,1.2)]
        area=float(np.mean([s if np.isfinite(s) else 0. for s in scores]))
        bx=[r['mc_full_generated_tokens'] for r in local_controls];by=[r['mc_accuracy'] for r in local_controls]
        a=budget_accuracy(x,y,reference['mc_full_generated_tokens']);b=budget_accuracy(bx,by,reference['mc_full_generated_tokens'])
        gap=float(100*(a-b)) if np.isfinite([a,b]).all() else None
        summary=dict(kind=kind,oof_token_frontier_score=area,operating_points=rows,controls=local_controls,
            same_token_advantage_pp=gap,engineering_gate_passed=bool(gap is not None and gap>=2.))
        summaries.append(summary)
        final=fit(items,priors,kind,old_count=base,hidden=hidden);models[kind]=final;predictions_by_kind[kind]=oof
        for name,value in [('head.json',final),('OOF_PREDICTIONS.json',oof),('FOLDS.json',membership)]:
            (dst/name).write_text(json.dumps(value,allow_nan=False)+'\n')
        print(json.dumps(dict(fit_complete=kind,score=area,same_token_gap=gap)),flush=True)
    chosen=max(summaries,key=lambda r:(r['oof_token_frontier_score'],-KINDS.index(r['kind'])));head=models[chosen['kind']]
    positive=chosen['operating_points'][1:];eligible=[r for r in positive if r['mc_accuracy']>=reference['mc_accuracy']-1e-12]
    primary=min(eligible or positive,key=lambda r:(0 if eligible else -r['mc_accuracy'],r['mc_full_generated_tokens'],r['price']))
    oof=predictions_by_kind[chosen['kind']]
    # Resource labels include old six-action contexts so legacy controls and
    # tail fields stay defined; new contexts improve the restricted action region.
    old_values=coherent(predict(head,[r['state'] for r in old],priors[:base],hidden=hidden[:base]))
    predictions={r['state']['problem_id']:v for r,v in zip(old,old_values)};predictions.update(oof)
    batches=read_jsonl('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl')
    offset=1+max(b['block_index'] for b in batches)
    batches += [{**b,'block_index':b['block_index']+offset} for b in new_batches]
    cost=train_resources(batches,predictions)
    report=dict(status='complete',head_kind=chosen['kind'],primary_price=primary['price'],primary_objective='tokens',
        primary_configuration='Qwen/Qwen3-0.6B::DenseStop_tokens_price_'+f"{primary['price']:g}"+'_batch_8',
        old_fitting_questions=896,new_fitting_questions=128,paired_repeats=4,all_models=summaries,
        engineering_gate_passed=chosen['engineering_gate_passed'],reference=reference,
        source_sha256=digest(__file__),registry_sha256=digest(REGISTRY),fresh_outcomes_used=False,
        encoder_modified=False,solver_modified=False,wall_seconds=time.perf_counter()-started,
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Training-side question-held-out model/price selection, not a nested estimate of the entire reused pipeline or independent performance. Physical resource calibration is separate.')
    for name,value in [('head.json',head),('resource-model.json',cost),('PRIMARY_LOCK.json',report),('mean-gains.json',gain_means(items))]:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('package','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--deadline',required=True,type=float);a=p.parse_args();train(a.package,a.output,a.deadline)
