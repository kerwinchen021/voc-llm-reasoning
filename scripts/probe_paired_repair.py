"""CPU-only exploratory alternative, isolated from the running frozen study."""
from pathlib import Path
import argparse,json,time
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_head import budget_accuracy
from scripts.dense_stop_design import PRICES
from scripts.dense_stop_policy import plan
from scripts.paired_repair_head import paired_counts,fit,predict
from scripts.train_advantage_voc import prior_values
from scripts.train_dense_stop import validate_paired,observed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

GRID=[dict(features=f,alpha=a,p0_source=p) for f,a in [('pooled',100.),('numeric',10.),('numeric',100.),('semantic8',100.)] for p in ('registered','frozen')]


def probe(root,output):
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    package=root/'training';original=root/'model';items=json.loads((package/'new-training-items.json').read_text())
    batches=read_jsonl(package/'resource-batches.jsonl');validate_paired(items,batches)
    h=np.load(package/'features.npy',allow_pickle=False);counts=paired_counts(items,batches);priors=prior_values(items,h)
    locked=json.loads((original/'PRIMARY_LOCK.json').read_text());oof=json.loads((original/locked['head_kind']/'OOF_PREDICTIONS.json').read_text())
    registered=[oof[r['state']['problem_id']] for r in items];cost=json.loads((original/'resource-model.json').read_text())
    require(len(items)==128 and h.shape==(128,1024),'Changed probe bank')
    registration=dict(grid=GRID,prices=list(PRICES),question_folds='Eight-question blocks modulo4; every conditional head excludes its evaluated questions.',
        registration_before_probe_results=True,training_only=True,fresh_test_files_read=False,
        active_paid_model_modified=False,extra_gpu_used=False,
        source_sha256={s:digest('scripts/'+s) for s in ('probe_paired_repair.py','paired_repair_head.py')},
        input_sha256={str(p):digest(p) for p in [package/'new-training-items.json',package/'resource-batches.jsonl',package/'features.npy',original/'PRIMARY_LOCK.json']},
        scope='Exploratory reused-training development, not a new independent gain claim or a replacement for the locked running study. No raw official-test result is used.')
    (output/'CPU_PROBE_REGISTRATION.json').write_text(json.dumps(registration,indent=2)+'\n')
    controls=sum((m['controls']+m['operating_points'] for m in locked['all_models']),[])
    ref=locked['reference'];bx=[r['mc_full_generated_tokens'] for r in controls];by=[r['mc_accuracy'] for r in controls]
    summaries=[]
    for index,cell in enumerate(GRID):
        folder=output/f'candidate-{index:02d}';folder.mkdir();held_values=[None]*128
        for fold in range(4):
            train=[i for i in range(128) if (i//8)%4!=fold];held=[i for i in range(128) if (i//8)%4==fold]
            model=fit([items[i] for i in train],[priors[i] for i in train],h[train],[counts[i] for i in train],cell['features'],cell['alpha'])
            values=predict(model,[items[i]['state'] for i in held],[priors[i] for i in held],h[held],[registered[i] for i in held],cell['p0_source'])
            for i,v in zip(held,values):held_values[i]=v
            (folder/f'fold-{fold}.json').write_text(json.dumps(model,allow_nan=False)+'\n')
        states=[State.from_dict(r['state']) for r in items];rows=[]
        for price in (0.,*PRICES):
            aa=sum((plan(held_values[b:b+8],states[b:b+8],cost,price)[0] for b in range(0,128,8)),[])
            rows.append(dict(price=price,actions=aa,**observed(items,aa)))
        positive=rows[1:];x=[r['mc_full_generated_tokens'] for r in positive];y=[r['mc_accuracy'] for r in positive]
        a=budget_accuracy(x,y,ref['mc_full_generated_tokens']);b=budget_accuracy(bx,by,ref['mc_full_generated_tokens'])
        scores=[budget_accuracy(x,y,ref['mc_full_generated_tokens']*q) for q in (.6,.8,1.,1.2)]
        scores=[float(z) if np.isfinite(z) else 0. for z in scores]
        gap=100*(a-b) if np.isfinite([a,b]).all() else None
        eligible=[r for r in positive if r['mc_accuracy']>=ref['mc_accuracy']-1e-12]
        primary=min(eligible or positive,key=lambda r:(0 if eligible else -r['mc_accuracy'],r['mc_full_generated_tokens'],r['price']))
        result=dict(candidate_index=index,**cell,oof_frontier_score=float(np.mean(scores)),same_tokens_gap_pp=gap,
            engineering_gate_passed=bool(gap is not None and gap>=2),proposed_training_only_price=primary['price'],operating_points=rows)
        summaries.append(result)
        final=fit(items,priors,h,counts,cell['features'],cell['alpha'])
        (folder/'head.json').write_text(json.dumps(final,allow_nan=False)+'\n')
        (folder/'OOF_PREDICTIONS.json').write_text(json.dumps({r['state']['problem_id']:v for r,v in zip(items,held_values)},allow_nan=False)+'\n')
        print(json.dumps({k:result[k] for k in ('candidate_index','features','alpha','p0_source','same_tokens_gap_pp','engineering_gate_passed')}),flush=True)
    best=max(summaries,key=lambda r:(r['oof_frontier_score'],-r['candidate_index']))
    report=dict(status='cpu_training_probe_complete',questions=128,paired_repeats=4,candidates=summaries,chosen_candidate_index=best['candidate_index'],
        any_engineering_gate_passed=any(r['engineering_gate_passed'] for r in summaries),
        active_paid_model_modified=False,extra_gpu_used=False,test_outcomes_used=False,
        whole_pipeline_nested=False,wall_seconds=time.perf_counter()-started,registration_sha256=digest(output/'CPU_PROBE_REGISTRATION.json'),
        scope='Eight development variants selected on reused training-side OOF observations, with frozen paid-study token forecasts. Not an independent performance estimate. Requires a new preregistered test before any improvement claim.')
    (output/'CPU_PROBE_RESULTS.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=probe(a.root,a.output)
    print(json.dumps({k:r[k] for k in ('status','any_engineering_gate_passed','chosen_candidate_index','wall_seconds')}))
