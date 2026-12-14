"""Protect a single frozen confirmation inside the residual USD80 allowance."""
from pathlib import Path
import argparse,json
from scripts.audit_compare_study import digest,require
from scripts.frozen_dense_confirmation import ART,PARENT,REGISTRY,guard,source_paths
from scripts.global_gpu_profiles import verify
from scripts.global_gpu_search import write,utcnow
from scripts.run_repair_long_rescue_cloud import run as protected_run,close as protected_close


def register():
    require(not (ART/'REGISTRATION.json').exists(),'Never replace frozen confirmation registration')
    closed=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text());reg=json.loads(REGISTRY.read_text());snapshot=json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    require(closed['status']=='closed_gpu_stopped' and json.loads((PARENT/'run/completed.json').read_text())['fresh_questions']==0
        and not (PARENT/'run/test').exists(),'Close the non-evaluated parent before using its untouched bank')
    require(json.loads((PARENT/'MODEL_BACKUP_VERIFIED.json').read_text())['adapter_files']==10,'Back up all trained parent models first')
    price=verify(snapshot,'asia-southeast1','g2-standard-4','nvidia-l4','asia-southeast1-c');budget=guard(closed['closed_cumulative_conservative_planning_usd'],price['conservative_hourly_guard_usd'])
    estimate=reg['prior_subset_timing_seconds'];require(1.25*estimate*4+estimate+900<budget['guest_seconds_limit'],'No complete32-question controlled confirmation fits')
    write(ART/'AUTHORIZATION.json',dict(authorized_cumulative_planning_ceiling_usd=80.,allowance_reset=False,
        prior_closed_conservative_planning_usd=closed['closed_cumulative_conservative_planning_usd'],at_most_one_active_study_gpu=True,
        basis='Continue the authorized tradeoff study within the residual cumulativeUSD80 allowance. Confirm the previously selected frozen policy on unused questions; no new controller training.'))
    pp=[]
    for value in source_paths():
        path=Path(value)
        if path==ART/'REGISTRATION.json':continue
        if path.is_dir():pp += [p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not any(k.startswith('.') for k in p.parts)]
        else:pp.append(path)
    require(all(p.is_file() for p in pp),'Missing frozen confirmation input')
    r=dict(registered_at_utc=utcnow(),runtime_input_sha256={str(p):digest(p) for p in sorted(set(pp))},
        budget=budget,price=price,reuse_vm=closed['vm'],reuse_zone=closed['zone'],primary_configuration=reg['primary_configuration'],
        configuration_count=19,original_controls=15,candidate_count=4,new_training=False,new_calibration=False,new_test_outcomes_used=False,
        prospective_bank_fixed_before_original_pilot_unblinding=True,prior_timing_estimate_seconds=estimate,
        scope='Single protected frozen-policy confirmation; original Dense64 and this cohort remain separate. No parallel VM, budget reset, test-based price or sample-size selection.')
    write(ART/'REGISTRATION.json',r);return r


def run(config):
    return protected_run(config,public=ART,parent=PARENT,budget_fn=guard,paths_fn=source_paths,
        remote_path='/opt/voc-pilot/frozen-dense-confirm-61113',unit='voc-frozen-confirm',
        entry='scripts/gcp_frozen_dense_confirm_vm.sh',archive_stem='voc-frozen-confirm-results',
        output_prefix='outputs/frozen-dense-confirm',study_label='FROZEN_CONFIRM')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--close');p.add_argument('--config');a=p.parse_args()
    if a.register:print(json.dumps(register()['budget']))
    elif a.close:print(json.dumps(protected_close(a.close,public=ART,parent=PARENT)))
    else:run(json.loads(Path(a.config).read_text()))
