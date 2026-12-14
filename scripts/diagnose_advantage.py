"""Measured tail-risk/reference-choice diagnostics, without outcome-based tuning."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_design import configurations,ENCODER
from scripts.diagnose_tail_deployment import components
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State
from scripts.joint_actions_v2 import available,REFERENCE
from scripts.batch_tail_cost import predict as physical
from scripts.restart_risk_policy import inflate
from scripts.joint_actions_v2 import ACTION_IDS


def value_diagnostics(root):
 root=Path(root);report=json.loads((root/'model/PRIMARY_LOCK.json').read_text());new=json.loads((root/'training/new-training-items.json').read_text())
 priors=json.loads((root/'model/PRIOR_VALUES.json').read_text())[640:]
 predicted=json.loads((root/'model'/report['primary_kind']/'OOF_PREDICTIONS.json').read_text());rows=[]
 require(len(priors)==len(new),'Wrong OOF diagnostic lineage')
 for action in ACTION_IDS:
  entries=[]
  for item,old in zip(new,priors):
   if action not in item['observed']:continue
   actual=item['observed'][action][0]-item['observed']['STOP'][0]
   v=predicted[item['state']['problem_id']][action]
   entries.append((actual,v['gain_over_stop'],old[action]['probability']-old['STOP']['probability'],item['observed'][action][0],v['probability'],old[action]['probability']))
  if not entries:continue
  x=np.array(entries)
  rows.append(dict(action=action,questions=len(x),gain_mse_new=float(np.mean((x[:,0]-x[:,1])**2)),gain_mse_frozen=float(np.mean((x[:,0]-x[:,2])**2)),
   success_mse_new=float(np.mean((x[:,3]-x[:,4])**2)),success_mse_frozen=float(np.mean((x[:,3]-x[:,5])**2)),mean_observed_gain=float(x[:,0].mean()),mean_predicted_gain=float(x[:,1].mean())))
 return dict(scope='New-fitting-question OOF means from two paired rollouts, not official-test calibration or a population guarantee. Unavailable actions excluded; zero STOP contrast is structural.',questions=len(new),selected_kind=report['primary_kind'],actions=rows)


def diagnose(root,audit_path,training_root=None):
 root=Path(root);a=json.loads(Path(audit_path).read_text());require(a['status']=='passed' and a['test']['questions'] in (64,128,192) and a['test']['configurations']==len(configurations()),'Require audited amended official-test study')
 proof=json.loads((root.parent/'IMPORT_FULL.json').read_text());cost=json.loads((root/'model/resource-model.json').read_text());old_cost=json.loads((ENCODER/'resource-model.json').read_text());n=a['test']['questions'];points={r['configuration_id']:r for r in a['summary']['configurations']};rows=[]
 for cell in configurations():
  path=root/'test'/cell['name']/'batches.jsonl';require(digest(path)==proof['imported_raw_sha256'][path.relative_to(root).as_posix()],'Raw outcomes changed')
  batches=read_jsonl(path);money,latency=components(batches,a['price']['gpu_usd_per_hour']);p=points[cell['configuration_id']]
  require(abs(sum(money.values())-1000*p['gpu_usd_per_query'])<1e-12 and abs(sum(latency.values())-p['request_latency_mean_seconds'])<1e-8,'Components do not conserve measured resources')
  actions={};preds=[];tokens=[];reference_batches=0;reference_requests=0
  for b in batches:
   decisions=[q['decision'] for q in b['queries']];m=decisions[0]['joint_metadata'];r=decisions[0]['predicted_resources']
   references=[REFERENCE if REFERENCE in available(State.from_dict(q['state'])) else 'STOP' for q in b['queries']]
   reference_batches+=int(all(d['action_id']==ref for d,ref in zip(decisions,references)))
   for q in b['queries']:
    d=q['decision'];action=d['action_id'];actions[action]=actions.get(action,0)+1
    ref=REFERENCE if REFERENCE in available(State.from_dict(q['state'])) else 'STOP'
    if action==ref:reference_requests+=1
    if d['predictions'] is not None and cell['family']!='lora_old':
     point=d['predictions'][action]['action_tokens'];t=(old_cost if cell['family'] in ('confidence','risk_previous') else cost)['token_tail'][action];upper=min(5632.,max(point,point*t['ratio'],point+t['additive']));actual=q['action_record']['cost']['generated_tokens']
     tokens.append(dict(problem_id=q['problem_id'],action=action,point_tokens=point,upper_tokens=upper,actual_tokens=actual,covered=actual<=upper))
   if r is not None:
    upper=m.get('predicted_upper_batch_seconds')
    if upper is None and cell['family'] in ('advantage','advantage_accuracy'):
     vs=[d['predictions'] for d in decisions];ps=np.array([[ACTION_IDS.index(d['action_id']) for d in decisions]],np.int8)
     overhead=m['known_prefix_seconds']+m['paid_feature_seconds']+m['controller_reserve_seconds']
     upper=max(r['batch_seconds'],physical(cost['point'],inflate(vs,cost['token_tail']),ps)[0,0]+overhead+cost['residual_margin_seconds'][0])
    preds.append(dict(batch_id=b['batch_id'],point_wall_seconds=r['batch_seconds'],upper_wall_seconds=upper,actual_wall_seconds=b['wall_seconds'],actual_mean_latency_seconds=float(np.mean([q['latency_seconds'] for q in b['queries']]))))
  rows.append(dict(configuration_id=cell['configuration_id'],name=cell['name'],family=cell['family'],accuracy=p['accuracy'],query_count=p['query_count'],gpu_usd_per_1000_components=money,mean_latency_seconds_components=latency,action_counts=actions,all_reference_batches=reference_batches if cell['family']!='fixed' else None,reference_action_fraction=reference_requests/n,mean_encoder_seconds_per_batch=float(np.mean([b['feature_stage']['wall_seconds'] for b in batches])),mean_controller_seconds_per_batch=float(np.mean([b['controller_stage_wall_seconds'] for b in batches])),batch_predictions=preds,selected_action_token_predictions=tokens,selected_action_token_upper_coverage=float(np.mean([t['covered'] for t in tokens])) if tokens else None))
 return dict(scope='Actual same official-test cohort diagnostics, no refitting or test-based policy choice. Coverage is for adaptively selected observed actions, not a population guarantee.',questions=n,audit_sha256=digest(audit_path),source_sha256=digest(__file__),configurations=rows,training_value_diagnostics=value_diagnostics(Path(training_root) if training_root else root))


def plot(report,output):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from scripts.plot_budget_trial import configure,save,INK,MUTED,BLUE
 configure();rows=report['configurations'];y=np.arange(len(rows));colors=('#c9d6e8','#e6b56a','#b681ae','#477bbb');fields=('checkpoint','encoder','controller','action_and_bookkeeping')
 def label(r):
  n=r['name'].removesuffix('_batch_8')
  if n.startswith('AdvantageVoC_price_'):return 'Advantage VoC / price '+n.split('_')[-1]
  if n.startswith('MatchedConfidence'):return 'Matched confidence / '+n.removeprefix('MatchedConfidenceStop')
  if n=='PreviousRisk02':return 'Previous RiskVoC / price0.2'
  if n=='RiskVoC_NoTailSelected':return 'No tail risk / primary price'
  if n.startswith('PriorLoRA'):return 'Prior LoRA / shared encoder'
  if n.startswith('Confidence'):return 'Frozen confidence / '+n.removeprefix('ConfidenceStop')
  return n.replace('_',' ')
 fig,axes=plt.subplots(1,2,figsize=(15.5,4.3+.42*len(rows)));fig.subplots_adjust(left=.25,right=.965,top=.79,bottom=.20,wspace=.30)
 fig.text(.065,.965,'VALUE OF COMPUTATION / MEASURED BATCH8 DIAGNOSTICS',fontsize=8,color=BLUE,weight='bold');fig.text(.065,.91,'What the controller actually costs',fontsize=22,color=INK,weight='bold');fig.text(.065,.85,f"{report['questions']} official-test questions / {report['questions']//8} common blocks / all {len(rows)} strategies / one serving repeat",fontsize=10,color=MUTED)
 for ax,key,title,xlabel in zip(axes,('gpu_usd_per_1000_components','mean_latency_seconds_components'),('A   Allocated GPU cost','B   Per-request response time'),('GPU cost (USD / 1,000 questions)','Mean response time (seconds)')):
  left=np.zeros(len(rows))
  for field,color,name in zip(fields,colors,('Checkpoint','Feature encoder','CPU controller','Action + bookkeeping')):
   values=np.array([r[key][field] for r in rows]);ax.barh(y,values,left=left,color=color,height=.68,edgecolor='white',linewidth=.4,label=name);left+=values
  ax.set_title(title,loc='left',fontsize=11,pad=18);ax.set_xlabel(xlabel);ax.set_yticks(y,[label(r) for r in rows] if ax is axes[0] else []);ax.invert_yaxis();ax.set_xlim(0,max(left)*1.2);ax.grid(axis='x',color='#e9edf3');ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,labelsize=9)
  for i,(total,r) in enumerate(zip(left,rows)):ax.text(total+max(left)*.015,i,f'{100*r["accuracy"]:.1f}%',va='center',fontsize=8,color=MUTED)
 h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.59,.12),ncol=4,frameon=False,fontsize=9)
 fig.text(.065,.08,'Bar-end labels are measured accuracy. Component sums equal audited totals; action + bookkeeping is a measured residual.',fontsize=8.5,color=MUTED)
 fig.text(.065,.045,'GPU allocation is amortized over the batch; shared time is retained in every request latency. Model loading/session idle are separate.',fontsize=8.5,color=MUTED)
 save(fig,Path(output)/'batch8-resource-breakdown')

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for n in ('root','audit','output','figures'):p.add_argument('--'+n,required=True)
 p.add_argument('--training-root')
 a=p.parse_args();r=diagnose(a.root,a.audit,a.training_root);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
 with Path(a.output).with_suffix('.csv').open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['configuration','accuracy','reference_batches','reference_action_fraction','encoder_seconds_per_batch','controller_seconds_per_batch','selected_action_upper_token_coverage'])
  for row in r['configurations']:writer.writerow([row['configuration_id'],row['accuracy'],row['all_reference_batches'],row['reference_action_fraction'],row['mean_encoder_seconds_per_batch'],row['mean_controller_seconds_per_batch'],row['selected_action_token_upper_coverage']])
 plot(r,a.figures)
 print(json.dumps({'configurations':len(r['configurations']),'questions':r['questions']}))
