"""Fit a small mixed-plan resource correction; never read correctness labels."""
from pathlib import Path
import argparse,json
import numpy as np
from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl


def records(batches):
    x=[];actual=[];predicted=[];blocks=[]
    for b in batches:
        actions=[q['decision']['action_id'] for q in b['queries']]
        concentration=max(actions.count(a)/len(actions) for a in set(actions))
        prediction=b['queries'][0]['decision']['predicted_resources']
        x.append([1.,1-concentration]);blocks.append(b['block_index'])
        actual.append([b['wall_seconds'],np.mean([q['latency_seconds'] for q in b['queries']])])
        predicted.append([prediction['batch_seconds'],prediction['mean_latency_seconds']])
    return np.asarray(x),np.asarray(actual),np.asarray(predicted),np.asarray(blocks)


def fit(x,y):
    return np.linalg.solve(x.T@x+np.diag([10.,10.]),x.T@y)


def calibrate(package,model):
    package,model=Path(package),Path(model);m=json.loads((package/'manifest.json').read_text())
    require(m['status']=='complete' and m['role']=='calibration' and len(m['configurations'])==3,'Incomplete registered calibration')
    batches=sum((read_jsonl(package/c['name']/'batches.jsonl') for c in m['configurations']),[])
    x,y,p,blocks=records(batches);require(len(x)==12 and len(set(blocks))==4,'Changed calibration sizes')
    held=np.empty_like(y)
    for block in sorted(set(blocks)):
        mask=blocks==block;coef=fit(x[~mask],(y-p)[~mask]);held[mask]=np.maximum(.001,p[mask]+x[mask]@coef)
    before=np.sqrt(np.mean((p-y)**2,axis=0));after=np.sqrt(np.mean((held-y)**2,axis=0))
    accepted=bool((after<=before).all() and after[0]<=.95*before[0])
    cost=json.loads((model/'resource-model.json').read_text());before_sha=digest(model/'resource-model.json')
    coef=fit(x,y-p)
    if accepted:cost['plan_calibration']=dict(coefficients=coef.tolist(),features=['intercept','one_minus_plan_concentration'],ridge=10.)
    report=dict(status='complete',accepted=accepted,question_blocks=4,measured_batches=12,
        before_rmse=before.tolist(),held_block_rmse=after.tolist(),coefficients=coef.tolist(),
        model_before_sha256=before_sha,source_sha256=digest(__file__),calibration_manifest_sha256=digest(package/'manifest.json'),
        correctness_fields_used=False,gain_or_primary_refit=False,
        scope='Resource-only calibration on disjoint development questions. Small grouped validation, not a future coverage or physical-cost guarantee.')
    (model/'resource-model.json').write_text(json.dumps(cost,indent=2)+'\n')
    (model/'ON_POLICY_CALIBRATION.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('package','model'):p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(calibrate(a.package,a.model)))
