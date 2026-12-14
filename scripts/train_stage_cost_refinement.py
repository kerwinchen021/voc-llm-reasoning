"""CPU-only physical-cost refinement from prior training traces, no test labels."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from scripts.advantage_design import PRICES
from scripts.advantage_head import budget_accuracy
from scripts.audit_compare_study import digest,require
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.restart_risk_policy import token_samples,fit_token_tail,inflate
from scripts.stage_fraction_cost import fit_fractions,fractions,fit_cost,physical,arrays
from scripts.stage_fraction_policy import plan
from scripts.train_restart_risk import cached
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

GRID=(('constant',1000.),('summary',100.),('summary',1000.),('full',100.),('full',1000.))

def prepare(root):
 old=cached();new=json.loads((root/'training/new-training-items.json').read_text());items=old+new
 hidden=np.r_[np.load(root/'model/old-features.npy'),np.load(root/'training/features.npy')]
 primary=json.loads((root/'model/PRIMARY_LOCK.json').read_text());require(primary['primary_kind']=='full_ridge1000','Changed frozen gain head')
 values=json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text())
 batches=read_jsonl('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl');offset=1+max(b['block_index'] for b in batches)
 batches += [{**b,'block_index':offset+b['block_index']} for b in read_jsonl(root/'training/resource-batches.jsonl')]
 pairs={};pid_block={}
 for b in batches:
  for q in b['queries']:pid_block[q['state']['problem_id']]=b['block_index']
  if b['kind']!='uniform':continue
  for q in b['queries']:
   a=q['decision']['action_id']
   if a!=b['target_action_id']:continue
   record=q['action_record'];c=len(record['continuation']['token_ids']) if record['continuation'] else 0
   f=len(record['answer']['token_ids']) if record['answer'] else 0
   require(c+f==record['cost']['generated_tokens'],'Stage tokens do not sum to action tokens')
   pairs.setdefault((q['state']['problem_id'],a),[]).append((c,f))
 targets={}
 for (pid,a),rows in pairs.items():
  require(len(rows)==2,'Changed uniform repeat count')
  totals=np.sum(rows,0);targets.setdefault(pid,{})[a]=float(totals[0]/max(1.,totals.sum()))
 return old,new,items,hidden,values,batches,targets,pid_block,primary,offset

def train(root,output):
 root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
 old,new,items,h,values,batches,targets,pid_block,primary,offset=prepare(root)
 old_ids={r['state']['problem_id'] for r in old};blocks=sorted({b['block_index'] for b in batches});token_rows=token_samples(batches,values)
 baseline=json.loads((root/'model/resource-model.json').read_text());actual=np.array([[b['action_wall_seconds'],np.mean([q['latency_seconds'] for q in b['queries']])] for b in batches])
 baseline_rmse=baseline['training_diagnostics']['point_wall_rmse'];summaries=[]
 for index,(kind,alpha) in enumerate(GRID):
  folder=output/('candidate-'+str(index));folder.mkdir();oof={};point=np.empty_like(actual);upper=np.empty_like(actual)
  for fold in range(4):
   held=set(blocks[fold::4]);ids=[i for i,r in enumerate(items) if r['state']['problem_id'] in targets and pid_block[r['state']['problem_id']] not in held]
   f=fit_fractions([items[i] for i in ids],[values[items[i]['state']['problem_id']] for i in ids],h[ids],targets,kind=kind,alpha=alpha,old_ids=old_ids)
   predicted=fractions(f,[r['state'] for r in items],[values[r['state']['problem_id']] for r in items],h)
   mapping={r['state']['problem_id']:v for r,v in zip(items,predicted)}
   fit_batches=[b for b in batches if b['block_index'] not in held];cost=fit_cost(fit_batches,mapping)
   tail=fit_token_tail([r for r in token_rows if r['block'] not in held])
   for i,b in enumerate(batches):
    if b['block_index'] not in held:continue
    vs=[mapping[q['state']['problem_id']] for q in b['queries']];ps=np.array([[ACTION_IDS.index(q['decision']['action_id']) for q in b['queries']]],np.int8)
    point[i]=physical(cost,vs,ps)[0];upper[i]=physical(cost,inflate(vs,tail),ps)[0]
    for q in b['queries']:oof[q['state']['problem_id']]=mapping[q['state']['problem_id']]
   (folder/f'fold-{fold}.json').write_text(json.dumps(f)+'\n')
  require(set(oof)==set(targets),'Missing held-block fraction forecasts')
  fraction=fit_fractions([r for r in items if r['state']['problem_id'] in targets],
   [values[r['state']['problem_id']] for r in items if r['state']['problem_id'] in targets],
   h[[i for i,r in enumerate(items) if r['state']['problem_id'] in targets]],targets,kind=kind,alpha=alpha,old_ids=old_ids)
  margin=np.maximum(0.,np.quantile(actual-upper,.9,axis=0,method='higher'))
  cost=dict(schema='learned_stage_risk_v1',point=fit_cost(batches,oof),token_tail=baseline['token_tail'],residual_margin_seconds=margin.tolist(),tail_quantile=.9,
   training_diagnostics=dict(point_wall_rmse=float(np.sqrt(np.mean((point[:,0]-actual[:,0])**2))),point_mean_latency_rmse=float(np.sqrt(np.mean((point[:,1]-actual[:,1])**2))),
    upper_wall_coverage_before_margin=float(np.mean(actual[:,0]<=upper[:,0])),whole_pipeline_nested=False))
  rows=[]
  for price in PRICES:
   actions=[];resources=[]
   for block in range(len(new)//8):
    group=new[8*block:8*(block+1)];states=[State.from_dict(r['state']) for r in group];evidence=next(b for b in batches if b['block_index']==offset+block)
    aa,rr,_=plan([oof[s.problem_id] for s in states],states,cost,price,prefix_seconds=evidence['prefix_wall_seconds'],feature_seconds=evidence['feature_stage']['wall_seconds'])
    actions+=aa;resources.append([rr['batch_seconds'],rr['mean_latency_seconds']])
   rows.append(dict(price=price,mc_accuracy=float(np.mean([r['observed'][a][0] for r,a in zip(new,actions)])),
    mc_full_generated_tokens=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(new,actions)])),
    predicted_wall_seconds=float(np.mean(resources,0)[0]),predicted_mean_latency_seconds=float(np.mean(resources,0)[1]),actions=actions))
  scores=[budget_accuracy([r['mc_full_generated_tokens'] for r in rows],[r['mc_accuracy'] for r in rows],primary['new_reference_mc_full_tokens']*q) for q in (.6,.8,1.,1.2)]
  area=float(np.mean([v if np.isfinite(v) else 0. for v in scores]));positive=[r for r in rows if r['price']>0];eligible=[r for r in positive if r['mc_accuracy']>=primary['new_reference_mc_accuracy']]
  chosen=min(eligible or positive,key=lambda r:(0 if eligible else -r['mc_accuracy'],r['predicted_wall_seconds']+r['predicted_mean_latency_seconds'],r['price']))
  row=dict(index=index,kind=kind,alpha=alpha,point_wall_rmse=cost['training_diagnostics']['point_wall_rmse'],baseline_point_wall_rmse=baseline_rmse,
   wall_rmse_reduction_percent=100*(1-cost['training_diagnostics']['point_wall_rmse']/baseline_rmse),new_question_token_frontier_score=area,
   operating_points=rows,primary_price=chosen['price'],primary_training_mc_accuracy=chosen['mc_accuracy'],primary_training_mc_full_tokens=chosen['mc_full_generated_tokens'])
  summaries.append(row)
  for name,value in [('fraction.json',fraction),('resource-model.json',cost),('OOF_PREDICTIONS.json',oof)]:
   (folder/name).write_text(json.dumps(value,allow_nan=False)+'\n')
  print(json.dumps({k:v for k,v in row.items() if k!='operating_points'}),flush=True)
 selected=min(summaries,key=lambda r:(r['point_wall_rmse'],r['index']));oldscore=next(x for x in primary['all_models'] if x['kind']==primary['primary_kind'])['new_question_oof_token_frontier_score']
 gate=selected['wall_rmse_reduction_percent']>=5. and selected['new_question_token_frontier_score']>=oldscore-.005 and selected['primary_training_mc_accuracy']>=primary['new_reference_mc_accuracy']
 report=dict(status='complete_training_only',source_sha256=digest(__file__),model_source_sha256=digest('scripts/stage_fraction_cost.py'),policy_source_sha256=digest('scripts/stage_fraction_policy.py'),
  new_training_questions=len(new),old_fraction_questions=len(targets)-len(new),selected_index=selected['index'],primary_price=selected['primary_price'],engineering_gate_passed=bool(gate),
  candidates=summaries,labels_read_from_test=False,new_gpu_started=False,correctness_and_total_token_forecasts_frozen=True,
  fitting_primary_sha256=digest(root/'model/PRIMARY_LOCK.json'),fitting_resource_sha256=digest(root/'training/resource-batches.jsonl'),
  wall_seconds=time.perf_counter()-start,scope='Physical timing held out by whole training blocks; upstream value/token predictions and model selection are conditional frozen inputs, not a fully nested end-to-end performance estimate. No held-out test outcomes enter fitting. A >=5% wall-RMSE reduction, token-frontier loss <=0.005 and training primary accuracy >=Fixed512 motivate separate fresh confirmation.')
 (output/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 r=train(a.root,a.output);print(json.dumps(dict(selected=r['selected_index'],gate=r['engineering_gate_passed'])))
