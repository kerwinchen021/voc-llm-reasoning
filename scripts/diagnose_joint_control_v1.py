from pathlib import Path
import json
import numpy as np
from scripts.batch_value import cost_features,resource_prediction
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

root=Path('artifacts/global-gpu-study-20261110/run/test')
primary=read_jsonl(root/'BatchVoC_cost_0.1_latency_0.05_batch_8/batches.jsonl')
baseline=read_jsonl(root/'Fixed_512_batch_8/batches.jsonl')
refs={q['problem_id']:q for b in baseline for q in b['queries']}
queries=[q for b in primary for q in b['queries']]
model=json.loads(Path('artifacts/global-gpu-study-20261110/run/model/controller.json').read_text())
budgets=np.array([0,128,512,1536]);distributions={int(b):0 for b in budgets}
wins=[];losses=[];mismatches=0
for q in queries:
 b=q['decision']['budget'];distributions[b]+=1;r=refs[q['problem_id']]
 same=q['state']['prompt']==r['state']['prompt'] and q['state']['reasoning']==r['state']['reasoning']
 mismatches+=not same
 row={'problem_id':q['problem_id'],'chosen_budget':b,'same_exact_prefix':same,
      'predicted_chosen_probability':q['decision']['predictions'][str(b)]['probability'],
      'predicted_512_probability':q['decision']['predictions']['512']['probability']}
 if q['correct'] and not r['correct']:wins.append(row)
 if not q['correct'] and r['correct']:losses.append(row)
resource={}
for metric,predicted in (('wall_seconds','batch_seconds'),('mean_latency','mean_latency_seconds')):
 actual=np.array([b['wall_seconds'] if metric=='wall_seconds' else np.mean([q['latency_seconds'] for q in b['queries']]) for b in primary])
 estimated=np.array([b['queries'][0]['decision']['predicted_resources'][predicted] for b in primary])
 resource[metric]={'actual_mean':float(actual.mean()),'predicted_mean':float(estimated.mean()),
                  'rmse':float(np.sqrt(np.mean((actual-estimated)**2))),
                  'underprediction_fraction':float(np.mean(estimated<actual))}
search=[]
for batch in primary:
 qs=batch['queries'];states=[State.from_dict(q['state']) for q in qs];n=len(qs)
 values=[{int(k):v for k,v in q['decision']['predictions'].items()} for q in qs]
 indices=np.indices((4,)*n,dtype=np.int8).reshape(n,-1).T
 for i,s in enumerate(states):
  if s.finish_reason!='length':indices=indices[indices[:,i]==0]
 combos=budgets[indices]
 tokens=np.stack([np.array([v[int(b)]['action_tokens'] for b in budgets]) for v in values])
 probs=np.stack([np.array([v[int(b)]['probability'] for b in budgets]) for v in values])
 ts=(tokens[np.arange(n)[None,:],indices]+np.array([len(s.reasoning) for s in states]))/1024
 ps=probs[np.arange(n)[None,:],indices].mean(axis=1)
 x=np.array([np.ones(len(indices)),ts.mean(axis=1),ts.max(axis=1),ts.std(axis=1),
             (combos>0).mean(axis=1),sum((combos==b).any(axis=1) for b in budgets)/4,
             combos.max(axis=1)/1536,np.full(len(indices),np.mean([len(s.prompt+s.reasoning) for s in states])/1024)]).T
 wall=np.maximum(.001,x@np.array(model['resource_heads']['batch_seconds']))
 lat=np.maximum(.001,x@np.array(model['resource_heads']['mean_latency_seconds']))
 score=np.round(ps-.1*(wall*model['gpu_usd_per_hour']/3600/n)/.001-.05*lat/30,12)
 ties=np.flatnonzero(score==score.max());small=combos[ties].sum(axis=1);best=ties[np.argmin(small)]
 chosen=[q['decision']['budget'] for q in qs];pred=resource_prediction(model,states,values,chosen)
 saved_index=np.flatnonzero((combos==chosen).all(axis=1))[0]
 assert np.max(np.abs(x[saved_index]-cost_features(states,values,chosen)))<1e-10
 old=float(np.mean([v[b]['probability'] for v,b in zip(values,chosen)])-.1*pred['gpu_usd_per_query']/.001-.05*pred['mean_latency_seconds']/30)
 search.append({'block':batch['block_index'],'combinations':len(combos),'saved_budgets':chosen,
                'exact_budgets':combos[best].tolist(),'saved_score':old,'exact_score':float(score[best]),
                'predicted_utility_gap':max(0.,float(score[best])-old)})
report={'scope':'Post-evaluation descriptive diagnosis; no refit, future confirmation must use fresh questions.',
        'primary_correct':sum(q['correct'] for q in queries),'baseline_correct':sum(q['correct'] for q in refs.values()),
        'budget_counts':distributions,'wins_vs_fixed512':wins,'losses_vs_fixed512':losses,
        'exact_prefix_mismatches':mismatches,'predicted_mean_success':float(np.mean([q['decision']['predictions'][str(q['decision']['budget'])]['probability'] for q in queries])),
        'observed_accuracy':float(np.mean([q['correct'] for q in queries])),
        'chosen_probability_brier':float(np.mean([(q['decision']['predictions'][str(q['decision']['budget'])]['probability']-q['correct'])**2 for q in queries])),
        'resources':resource,'exact_search':search,'historical_raw_bytes_changed':False}
Path('outputs/joint-controller-diagnosis.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
