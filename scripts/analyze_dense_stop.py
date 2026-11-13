"""Raw-mean and paired-block resource frontiers for all35 registered settings."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import METRICS,direct_contrast,interval,joint_optimum
from scripts.dense_stop_design import configurations
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from voc_controller.pipeline import read_jsonl


def index_groups(points,definitions=None,previous_label='Previous Advantage'):
    cells={c['configuration_id']:c for c in (definitions if definitions is not None else configurations())}
    require(set(cells)=={p['configuration_id'] for p in points},'Retain exactly the complete registered grid')
    out={k:[] for k in ('Fixed budgets','Matched confidence','Mean gain control',previous_label,'Accuracy only','Token VoC','Joint VoC')}
    for i,p in enumerate(points):
        c=cells[p['configuration_id']];family=c['family']
        key={'fixed':'Fixed budgets','confidence':'Matched confidence','mean_control':'Mean gain control',
            'previous':previous_label,'accuracy_control':'Accuracy only'}.get(family)
        if key is None:key='Token VoC' if c['objective']=='tokens' else 'Joint VoC'
        out[key].append(i)
    ours=out['Token VoC']+out['Joint VoC'];bases=[i for i in range(len(points)) if i not in ours]
    require(len(ours)>0 and len(bases)>0 and len(ours)+len(bases)==len(points),'Keep every registered candidate and control')
    return out,ours,bases


def analyze(audit_path,root,output,samples=10000):
    audit_path,root,output=Path(audit_path),Path(root),Path(output);output.mkdir(parents=True,exist_ok=False)
    audit=json.loads(audit_path.read_text());require(audit['status']=='passed' and not audit['raw_files_rewritten'],'Require audited real measurements')
    points=audit['summary']['configurations'];ids=[r['configuration_id'] for r in points];n=audit['test']['questions'];blocks=n//8
    definitions=audit.get('configuration_definitions',configurations())
    require(len(points)==len(definitions) and blocks in (4,8) and samples>=1000,'Changed complete study size')
    groups,ours,bases=index_groups(points,definitions,audit.get('previous_controller_label','Previous Advantage'));matrix=np.empty((blocks,len(points),4))
    for c in definitions:
        i=ids.index(c['configuration_id']);records=read_jsonl(root/'test'/c['name']/'batches.jsonl')
        for b in records:
            qs=b['queries'];require(len(qs)==8,'Incomplete block')
            matrix[b['block_index'],i]=[np.mean([q['correct'] for q in qs]),np.mean([q['full_generated_tokens'] for q in qs]),
                b['wall_seconds']/8*audit['price']['gpu_usd_per_hour']/3600,np.mean([q['latency_seconds'] for q in qs])]
    observed=np.array([[p[k] for k in METRICS] for p in points]);require(np.allclose(matrix.mean(0),observed,atol=1e-9,rtol=0),'Raw and block means differ')
    np.save(output/'block-means.npy',matrix,allow_pickle=False)
    rng=np.random.default_rng(20261113);indices=rng.integers(blocks,size=(samples,blocks))
    weights=np.array([np.bincount(r,minlength=blocks)/blocks for r in indices]);draws=np.einsum('sb,bpm->spm',weights,matrix)
    primary=ids.index(audit['primary_configuration']);baseline=ids.index(audit['primary_baseline'])
    direct=direct_contrast(ids,observed,draws,primary,baseline)
    secondary=[direct_contrast(ids,observed,draws,primary,ids.index(s)) for s in audit['secondary_baselines']]
    equal_accuracy=[];equal_budget=[]
    for field in (1,2,3):
        for target in (.6,.7,.75,.8):
            a,b=[minimum_cost_at_quality(observed[s,field,None],observed[s,0,None],target)[0] for s in (ours,bases)]
            aa,bb=[minimum_cost_at_quality(draws[:,s,field].T,draws[:,s,0].T,target) for s in (ours,bases)]
            equal_accuracy.append(dict(metric=METRICS[field],target_accuracy=target,
                voc_resource=float(a) if np.isfinite(a) else None,baseline_resource=float(b) if np.isfinite(b) else None,
                saving_percent=float(100*(1-a/b)) if np.isfinite([a,b]).all() else None,
                saving_percent_interval=interval(100*(1-aa/bb))))
        for endpoint in (primary,baseline):
            cap=observed[endpoint,field]
            a,b=[fixed_mixture_envelope(observed[s,field,None],observed[s,0,None],np.array([cap]))[0] for s in (ours,bases)]
            aa,bb=[fixed_mixture_envelope(draws[:,s,field].T,draws[:,s,0].T,draws[:,endpoint,field]) for s in (ours,bases)]
            equal_budget.append(dict(metric=METRICS[field],cap_reference=ids[endpoint],resource_cap=float(cap),
                voc_accuracy=float(a) if np.isfinite(a) else None,baseline_accuracy=float(b) if np.isfinite(b) else None,
                advantage_pp=float(100*(a-b)) if np.isfinite([a,b]).all() else None,advantage_pp_interval=interval(100*(aa-bb))))
    joint=[]
    for fields in ((2,3),(1,3)):
        for endpoint in (primary,baseline):
            caps=observed[endpoint,list(fields)]
            def value(sample,s):return joint_optimum(sample[s,fields[0]],sample[s,fields[1]],sample[s,0],*sample[endpoint,list(fields)])
            a,b=[value(observed,s) for s in (ours,bases)]
            differences=[100*(value(sample,ours)-value(sample,bases)) for sample in draws]
            joint.append(dict(metrics=[METRICS[j] for j in fields],cap_reference=ids[endpoint],resource_caps=caps.tolist(),
                voc_accuracy=float(a) if np.isfinite(a) else None,baseline_accuracy=float(b) if np.isfinite(b) else None,
                advantage_pp=float(100*(a-b)) if np.isfinite([a,b]).all() else None,advantage_pp_interval=interval(differences)))
            print(json.dumps(dict(joint_bootstrap_complete=ids[endpoint],fields=fields,samples=samples)),flush=True)
    strict=[];token=groups['Token VoC'];others=[i for i in range(len(points)) if i not in token]
    for field in (1,2,3):
        cap=observed[baseline,field]
        a,b=[fixed_mixture_envelope(observed[s,field,None],observed[s,0,None],np.array([cap]))[0] for s in (token,others)]
        strict.append(dict(metric=METRICS[field],cap_reference=ids[baseline],token_only_policy_count=len(token),other_policy_count=len(others),
            advantage_pp=float(100*(a-b)) if np.isfinite([a,b]).all() else None))
    group_ids={k:[ids[i] for i in v] for k,v in groups.items()};group_ids['All baselines']=[ids[i] for i in bases]
    report=dict(status='complete',source_audit_sha256=digest(audit_path),source_sha256=digest(__file__),
        points=points,groups=group_ids,primary_direct_contrast=direct,secondary_direct_contrasts=secondary,
        equal_accuracy=equal_accuracy,equal_budget=equal_budget,joint_budget=joint,
        strict_token_objective_isolation=strict,questions=n,blocks=blocks,bootstrap_draws=samples,
        raw_means_used_for_gains=True,fitted_values_used_for_advantage_metrics=False,
        infeasible_resamples_dropped=False,observations_added=False,official_test_cohort=True,
        scope=f'Registered primary is direct. Complete{len(ours)}-vs{len(bases)} mixture frontiers are exploratory sample estimates;32/64 questions and one serving repeat do not prove population equality or universal dominance. All timing includes measured controller overhead.')
    (output/'ANALYSIS.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,rows in [('equal-accuracy',equal_accuracy),('equal-budget',equal_budget),('joint-budget',joint)]:
        with (output/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
    with (output/'measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('audit','root','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--samples',type=int,default=10000);a=p.parse_args();r=analyze(a.audit,a.root,a.output,a.samples)
    print(json.dumps(r['primary_direct_contrast']))
