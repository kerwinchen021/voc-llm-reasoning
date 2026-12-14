"""Exploratory measured operating points and moving-target frontier comparisons."""
import json,argparse
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import direct_contrast,interval
from scripts.analyze_token_tradeoff import FIELDS
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.analyze_restart_risk import analysis_configurations
from voc_controller.pipeline import read_jsonl


def compare(analysis_path,root):
 a=json.loads(Path(analysis_path).read_text());root=Path(root);points=a['points'];ids=[p['configuration_id'] for p in points];obs=np.array([[p[k] for k in FIELDS] for p in points]);matrix=np.zeros((8,len(points),4))
 for cell in analysis_configurations():
  i=ids.index(cell['configuration_id']);price_per_second=points[i]['gpu_usd_per_query']/points[i]['allocated_gpu_seconds_per_query']
  for b in read_jsonl(root/'test64'/cell['name']/'batches.jsonl'):
   q=b['queries'];matrix[b['block_index'],i]=[np.mean([v['correct'] for v in q]),np.mean([v['full_generated_tokens'] for v in q]),b['wall_seconds']/8*price_per_second,np.mean([v['latency_seconds'] for v in q])]
 require(np.max(abs(matrix.mean(0)-obs))<1e-7,'Operating-point matrix differs')
 rng=np.random.default_rng(20261111);indexes=rng.integers(8,size=(10000,8));weights=np.array([np.bincount(row,minlength=8)/8 for row in indexes]);draw=np.einsum('sb,bpm->spm',weights,matrix)
 ours=[ids.index(x) for x in a['groups']['Risk-aware VoC']];bases=[ids.index(x) for x in a['groups']['All baselines']];ref=ids.index(a['primary_direct_contrast']['baseline'])
 pairs=[(i,ref) for i in ours]+[(ids.index('Qwen/Qwen3-0.6B::ConfidenceStop80_batch_8'),ref),(ids.index(a['primary_direct_contrast']['candidate']),ids.index('Qwen/Qwen3-0.6B::RiskVoC_NoTailSelected_batch_8'))]
 direct=[direct_contrast(ids,obs,draw,i,j) for i,j in pairs];matched=[];budget=[]
 for i in ours:
  for field in (1,2,3):
   av,bv=[minimum_cost_at_quality(obs[s,field,None],obs[s,0,None],obs[i,0])[0] for s in (ours,bases)]
   aa,bb=[minimum_cost_at_quality(draw[:,s,field].T,draw[:,s,0].T,draw[:,i,0]) for s in (ours,bases)]
   with np.errstate(invalid='ignore',divide='ignore'):effects=100*(1-aa/bb)
   matched.append(dict(accuracy_reference=ids[i],target_accuracy=float(obs[i,0]),metric=FIELDS[field],candidate_resource=float(av) if np.isfinite(av) else None,baseline_resource=float(bv) if np.isfinite(bv) else None,saving_percent=float(100*(1-av/bv)) if np.isfinite([av,bv]).all() else None,saving_percent_interval=interval(effects)))
   av,bv=[fixed_mixture_envelope(obs[s,field,None],obs[s,0,None],np.array([obs[i,field]]))[0] for s in (ours,bases)]
   aa,bb=[fixed_mixture_envelope(draw[:,s,field].T,draw[:,s,0].T,draw[:,i,field]) for s in (ours,bases)]
   budget.append(dict(cap_reference=ids[i],metric=FIELDS[field],resource_cap=float(obs[i,field]),candidate_accuracy=float(av) if np.isfinite(av) else None,baseline_accuracy=float(bv) if np.isfinite(bv) else None,advantage_pp=float(100*(av-bv)) if np.isfinite([av,bv]).all() else None,advantage_pp_interval=interval(100*(aa-bb))))
 return dict(source_analysis_sha256=digest(analysis_path),source_sha256=digest(__file__),scope='Exploratory operating-point comparisons added after the fixed primary analysis. Every positive-price candidate is included, with all ten controls in frontier comparisons; no refitting or outcome-based policy change. Eight-block uncertainty does not establish population equality.',direct_contrasts=direct,matched_candidate_accuracy=matched,candidate_resource_caps=budget)

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for n in ('analysis','root','output'):p.add_argument('--'+n,required=True)
 a=p.parse_args();r=compare(a.analysis,a.root);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({'direct_contrasts':len(r['direct_contrasts']),'matched_resource_rows':len(r['matched_candidate_accuracy'])}))
