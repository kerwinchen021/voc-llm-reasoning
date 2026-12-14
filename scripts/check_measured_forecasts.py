"""Descriptive selected-action calibration and measured batch-resource bias."""
from pathlib import Path
from collections import Counter
import argparse,json
import numpy as np
from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl


def calibration(probabilities,correct):
    p,y=np.asarray(probabilities,float),np.asarray(correct,float)
    require(p.shape==y.shape and p.ndim==1 and len(p) and np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),'Invalid selected-action forecasts')
    bins=[]
    for i in range(10):
        keep=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if keep.any():bins.append(dict(bin_left=i/10,bin_right=(i+1)/10,n=int(keep.sum()),mean_prediction=float(p[keep].mean()),accuracy=float(y[keep].mean())))
    return dict(requests=len(p),mean_prediction=float(p.mean()),accuracy=float(y.mean()),
        prediction_minus_accuracy_pp=float(100*(p.mean()-y.mean())),brier=float(np.mean((p-y)**2)),
        ece10=float(sum(b['n']/len(p)*abs(b['mean_prediction']-b['accuracy']) for b in bins)),bins=bins)


def paired_error(predicted,actual):
    p,a=np.asarray(predicted,float),np.asarray(actual,float)
    require(p.shape==a.shape and len(p) and np.isfinite([p,a]).all() and (a>0).all(),'Invalid measured resource pairs')
    return dict(observations=len(p),mean_prediction=float(p.mean()),mean_actual=float(a.mean()),
        mean_prediction_minus_actual=float((p-a).mean()),relative_mean_bias_percent=float(100*(p.mean()/a.mean()-1)),
        rmse=float(np.sqrt(np.mean((p-a)**2))),actual_above_point_prediction_fraction=float(np.mean(a>p)))


def check(root,output):
    root,output=Path(root),Path(output);manifest=json.loads((root/'manifest.json').read_text())
    require(manifest['status']=='complete' and not manifest['fixture_only'],'Require complete real serving records')
    result=[];hashes={}
    for cell in manifest['configurations']:
        path=root/cell['name']/'batches.jsonl';batches=read_jsonl(path);hashes[str(path)]=digest(path)
        if all(q['decision']['predictions'] is None for b in batches for q in b['queries']):continue
        probs=[];truth=[];pt=[];at=[];pb=[];ab=[];pl=[];al=[];actions=[]
        for b in batches:
            for q in b['queries']:
                a=q['decision']['action_id'];v=q['decision']['predictions'][a]
                actions.append(a)
                if v.get('unavailable_in_this_controller'):continue
                probs.append(v['probability']);truth.append(q['correct']);pt.append(v['action_tokens']);at.append(q['action_record']['cost']['generated_tokens'])
            forecast=b['queries'][0]['decision']['predicted_resources']
            if forecast is not None:
                pb.append(forecast['batch_seconds']);ab.append(b['wall_seconds'])
                pl.append(forecast['mean_latency_seconds']);al.append(np.mean([q['latency_seconds'] for q in b['queries']]))
        result.append(dict(configuration_id=cell['configuration_id'],selected_success=None if not probs else calibration(probs,truth),
            forecasted_request_fraction=len(probs)/len(actions),action_generated_tokens=None if not pt else paired_error(pt,at),batch_seconds=None if not pb else paired_error(pb,ab),
            mean_response_seconds=None if not pl else paired_error(pl,al),selected_actions=dict(Counter(actions))))
    report=dict(status='complete',configurations=result,source_manifest_sha256=digest(root/'manifest.json'),
        raw_sha256=hashes,source_sha256=digest(__file__),raw_files_changed=False,
        scope='Descriptive point scores on actually selected actions and observed complete batches, not counterfactual calibration for unchosen actions. Configurations reuse questions; no IID pooled significance claim. Predicted-minus-actual positive means overprediction. Point exceedance fractions are not calibrated uncertainty coverage.')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=check(a.root,a.output);print(json.dumps(dict(learned_configurations=len(r['configurations']),raw_files_changed=False)))
