"""Added token-controlled comparisons requested before opening fresh outcomes."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import interval,fitted_slice
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.analyze_advantage_voc import analysis_configurations
from voc_controller.pipeline import read_jsonl

FIELDS=('accuracy','full_generated_tokens','gpu_usd_per_query','request_latency_mean_seconds')

def analyze(analysis_path,root):
 data=json.loads(Path(analysis_path).read_text());root=Path(root)
 require(data['status']=='complete' and data['questions'] in (64,128,192) and data['registered_advantage_voc'],'Require audited official-test analysis')
 points=data['points'];ids=[p['configuration_id'] for p in points];blocks=data['questions']//8;matrix=np.zeros((blocks,len(points),4));cells=analysis_configurations()
 for cell in cells:
  i=ids.index(cell['configuration_id']);batches=read_jsonl(root/'test'/cell['name']/'batches.jsonl')
  for b in batches:
   qs=b['queries'];block=b['block_index'];matrix[block,i]=[np.mean([q['correct'] for q in qs]),np.mean([q['full_generated_tokens'] for q in qs]),0.,np.mean([q['latency_seconds'] for q in qs])]
   # Price is already fixed by the audited dollars/allocated-seconds summary.
   matrix[block,i,2]=b['wall_seconds']/8*points[i]['gpu_usd_per_query']/points[i]['allocated_gpu_seconds_per_query']
 obs=np.array([[p[k] for k in FIELDS] for p in points]);require(np.max(abs(obs-matrix.mean(0)))<1e-7,'Added token matrix differs from audited means')
 rng=np.random.default_rng(20261111);indexes=rng.integers(blocks,size=(10000,blocks));w=np.array([np.bincount(row,minlength=blocks)/blocks for row in indexes]);draw=np.einsum('sb,bpm->spm',w,matrix)
 ours=[ids.index(x) for x in data['groups']['Advantage VoC']];bases=[ids.index(x) for x in data['groups']['All baselines']]
 anchors=[ids.index(c['configuration_id']) for c in cells if c['family']=='fixed' and 'budget' in c and 'action_id' not in c]
 equal=[];budgets=[]
 targets=[(f'{q:.0%}',np.full(10000,q),q) for q in (.6,.7,.75,.8)]
 targets += [(ids[i],draw[:,i,0],obs[i,0]) for i in anchors]
 for label,boot_target,target in targets:
  for field in (1,2,3):
   a,b=[minimum_cost_at_quality(obs[s,field,None],obs[s,0,None],target)[0] for s in (ours,bases)]
   aa,bb=[minimum_cost_at_quality(draw[:,s,field].T,draw[:,s,0].T,boot_target) for s in (ours,bases)]
   with np.errstate(invalid='ignore',divide='ignore'):effect=100*(1-aa/bb)
   equal.append(dict(target_reference=label,target_accuracy=float(target),metric=FIELDS[field],candidate_resource=float(a) if np.isfinite(a) else None,baseline_resource=float(b) if np.isfinite(b) else None,saving_percent=float(100*(1-a/b)) if np.isfinite([a,b]).all() else None,saving_percent_interval=interval(effect)))
 for i in anchors:
  cap=obs[i,1];a,b=[fixed_mixture_envelope(obs[s,1,None],obs[s,0,None],np.array([cap]))[0] for s in (ours,bases)]
  aa,bb=[fixed_mixture_envelope(draw[:,s,1].T,draw[:,s,0].T,draw[:,i,1]) for s in (ours,bases)]
  budgets.append(dict(cap_reference=ids[i],generated_tokens_cap=float(cap),candidate_accuracy=float(a) if np.isfinite(a) else None,baseline_accuracy=float(b) if np.isfinite(b) else None,advantage_pp=float(100*(a-b)) if np.isfinite([a,b]).all() else None,advantage_pp_interval=interval(100*(aa-bb))))
 measured=[]
 for i in ours:
  for j in bases:
   if abs(obs[i,0]-obs[j,0])>1e-12:continue
   r=dict(candidate=ids[i],baseline=ids[j],accuracy=float(obs[i,0]),correct_count=int(round(data['questions']*obs[i,0])))
   for field in (1,2,3):
    with np.errstate(invalid='ignore',divide='ignore'):effect=100*(1-draw[:,i,field]/draw[:,j,field])
    r[FIELDS[field]+'_saving_percent']=float(100*(1-obs[i,field]/obs[j,field]));r[FIELDS[field]+'_interval']=interval(effect)
   r['accuracy_difference_interval_pp']=interval(100*(draw[:,i,0]-draw[:,j,0]));measured.append(r)
 fits={}
 for name,s in (('Fixed budget sweep',anchors),('Stop-relative advantage price sweep',ours)):
  if len(s)>=5:fits[name]=fitted_slice(points,s,draw,'full_generated_tokens')
 return dict(status='complete',source_analysis_sha256=digest(analysis_path),source_sha256=digest(__file__),questions=data['questions'],backbones=1,backbone='Qwen3-0.6B',configurations=len(points),candidate_ids=[ids[i] for i in ours],baseline_ids=[ids[i] for i in bases],equal_accuracy=equal,equal_token_budget=budgets,all_measured_equal_accuracy_pairs=measured,token_accuracy_fits=fits,scope='Full generated tokens = checkpoint + action continuation + final answer. Input/tool/controller costs remain in measured GPU dollars and latency. Common eight-question blocks,10000 paired draws. Empirical mixtures and descriptive fits, not a universal scaling law or population equivalence. Named-baseline targets/caps move together within every draw; no fresh outcomes selected policy parameters.')


def export(report,output):
 output=Path(output);output.mkdir(parents=True,exist_ok=False)
 for name,rows in (('equal-accuracy',report['equal_accuracy']),('equal-token-budget',report['equal_token_budget']),('measured-equal-accuracy-pairs',report['all_measured_equal_accuracy_pairs'])):
  if not rows:continue
  converted=[{k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()} for r in rows]
  with (output/(name+'.csv')).open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(converted[0]));writer.writeheader();writer.writerows(converted)
 (output/'TOKEN_PROVENANCE.json').write_text(json.dumps(dict(source_sha256=digest(__file__),source_analysis_sha256=report['source_analysis_sha256'],raw_observations_added=False,files={p.name:digest(p) for p in output.iterdir()}),indent=2)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for n in ('analysis','root','output','tables'):p.add_argument('--'+n,required=True)
 a=p.parse_args();r=analyze(a.analysis,a.root);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');export(r,a.tables);print(json.dumps({'questions':r['questions'],'matched_accuracy_rows':len(r['equal_accuracy']),'matched_token_rows':len(r['equal_token_budget'])}))
