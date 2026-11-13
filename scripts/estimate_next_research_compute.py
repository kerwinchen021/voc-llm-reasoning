"""Offline paired-power scenarios and measured-throughput planning estimates.

No allocation, new controller or result claim is made by this script. Assumed
effect/discordance are explicit scenarios rather than inferred population facts.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import binom,norm
from scripts.audit_compare_study import digest,require
from scripts.frozen_dense_confirmation import configurations
from voc_controller.pipeline import read_jsonl


FIRST=Path('artifacts/dense-stop-20261113')
LONG=Path('artifacts/repair-long-rescue-20261113')
CONFIRM=Path('artifacts/frozen-dense-confirm-20261113')


def mcnemar_power(n,discordance=.125,accuracy_gain=.05,alpha=.05):
    require(n>0 and 0<accuracy_gain<=discordance<1 and 0<alpha<1,'Invalid paired planning scenario')
    result=0.;p=(discordance+accuracy_gain)/(2*discordance)
    for d,weight in enumerate(binom.pmf(np.arange(n+1),n,discordance)):
        ks=np.arange(d//2+1);eligible=ks[2*binom.cdf(ks,d,.5)<=alpha+1e-14]
        critical=int(eligible[-1]) if len(eligible) else -1
        rejection=binom.cdf(critical,d,p)+binom.sf(d-critical-1,d,p)
        result+=weight*rejection
    return float(result)


def estimate(output):
    output=Path(output);require(not output.exists(),'Never overwrite an estimate snapshot')
    paths=[FIRST/'run/training/manifest.json',LONG/'run/training-long/resource-batches.jsonl',
        LONG/'run/round-long/PRIMARY_LOCK.json',FIRST/'analysis/EXPLORATORY_CONTRASTS.json']
    labels=read_jsonl(paths[1]);require(len(labels)==320,'Require all2560 paired-bank requests')
    action_sum=sum(b['action_wall_seconds'] for b in labels)
    original=json.loads(paths[0].read_text());old_actions=sum(b['action_wall_seconds'] for b in labels[:224])
    prefix_io_overhead=original['wall_s']-old_actions
    require(prefix_io_overhead>=0,'Label collection overhead does not reconcile')
    # Double the128-question four-action bank to plan256 new questions;
    # include its original mixed-resource contexts and a1.25 runtime factor.
    label_seconds=2*(action_sum+prefix_io_overhead)*1.25
    training=json.loads(paths[2].read_text());fit_seconds=training['wall_seconds']*(1280/1024)*1.25
    # Always retain all19 configurations in this resource-envelope estimate.
    serving_sources=[]
    for folder in (FIRST,CONFIRM):
        if not (folder/'AUDIT.json').exists():continue
        audit=json.loads((folder/'AUDIT.json').read_text());require(audit['status']=='passed','Use only audited completed serving')
        total=0.
        for c in configurations():
            path=folder/'run/test'/c['name']/'batches.jsonl';paths.append(path)
            total+=sum(b['wall_seconds'] for b in read_jsonl(path))
        serving_sources.append(dict(public=str(folder),questions=audit['test']['questions'],all19_batch_seconds=total,
            seconds_per_question_across19=total/audit['test']['questions']))
    rate=max(r['seconds_per_question_across19'] for r in serving_sources)*1.25
    calibration_seconds=32*36*1.25 #32 physical batches; development-only workload planning.
    setup_export_seconds=900.;hourly_guard=1.1;reserve=.5
    components=dict(new256_question_paired_labels_seconds=label_seconds,
        five_controller_models_seconds=fit_seconds,development_resource_measurement_seconds=calibration_seconds,
        setup_export_seconds=setup_export_seconds)
    scenarios=[]
    for n,name in [(64,'prototype_and_small_confirmation'),(512,'larger_full19_configuration_confirmation')]:
        total=sum(components.values())+rate*n
        scenarios.append(dict(name=name,new_fitting_questions=256,paired_label_requests=5120,
            test_questions=n,test_configurations=19,test_requests=n*19,components_seconds=components,
            serving_seconds=rate*n,total_gpu_hours=total/3600,
            runtime_guard_usd_per_hour=hourly_guard,storage_network_reserve_usd=reserve,
            conservative_planning_usd=total/3600*hourly_guard+reserve))
    contrast=json.loads(paths[3].read_text())['contrasts'];pilot=next(r for r in contrast if r['candidate'].endswith('::DenseStop_joint_price_0.12_batch_8'))
    discordance=(pilot['question_paired_corrections']+pilot['question_paired_harms'])/pilot['questions']
    powers=[dict(questions=n,exact_two_sided_mcnemar_power=mcnemar_power(n,discordance,.05)) for n in (64,128,256,384,512,768,1024)]
    approximate_noninferiority_n=(norm.ppf(.95)+norm.ppf(.8))**2*discordance/.03**2
    report=dict(status='offline_planning_only',assumed_accuracy_gain_pp=5.,discordance_scenario=discordance,
        discordance_source='Exploratorily selected oldDense64 joint0.12 versusFixed512; scenario input, not a known population rate.',
        power_assumptions='IID binary question pairs, fixed discordance and effect, one prespecified primary, exact two-sided McNemar alpha0.05. Actual8-question batching/dependence can require more questions. No power claim for selecting the best frontier or multiple comparisons.',
        paired_power_scenarios=powers,normal_approximation_noninferiority=dict(margin_pp=3.,one_sided_alpha=.05,power=.8,assumed_true_accuracy_difference_pp=0.,
            required_iid_pairs_approx=float(approximate_noninferiority_n),note='Optimistic normal approximation under the same scenario; not a validated sample-size guarantee.'),
        serving_sources=serving_sources,runtime_safety_factor=1.25,compute_scenarios=scenarios,
        resource_assumptions='SingleSingaporeL4/g2-standard-4, same frozen0.6B actor, batch8. Four paired repeats and four mixed resource contexts per new8-question block. Reuse old1024 fitting questions and add256. Runtime only; no performance guarantee, no actual invoice and no newly authorized budget.',
        new_gpu_requests=0,new_models_selected=False,current_study_budget_unchanged_usd=80.,
        input_sha256={str(p):digest(p) for p in sorted(set(paths))},source_sha256=digest(__file__))
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();r=estimate(a.output)
    print(json.dumps({k:r[k] for k in ('status','paired_power_scenarios','normal_approximation_noninferiority','compute_scenarios')}))
