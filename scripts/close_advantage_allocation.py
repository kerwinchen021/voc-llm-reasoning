"""Close the cumulative account only after provider STOP and opaque archive proof."""
import argparse,json,math
from pathlib import Path
from scripts.audit_compare_study import digest,require
from scripts.advantage_design import ART,PREVIOUS
from scripts.global_gpu_search import Cloud,utcnow,write
from scripts.global_gpu_profiles import verify
from scripts.verify_resource_prices import utc


def close(config):
    private=Path(config['output']);done=json.loads((private/'completed.json').read_text())
    account=json.loads((private/'search_accounting.json').read_text());execution=json.loads((private/'execution-plan.json').read_text())
    allocation=json.loads((ART/'ALLOCATED_PROFILE.json').read_text());before_paths=list(private.glob('attempt-*/instance_before.json'))
    require(len(before_paths)==1,'Reconcile every actual allocation before closure')
    bpath=before_paths[0];apath=bpath.with_name('instance_after.json');before=json.loads(bpath.read_text());after=json.loads(apath.read_text())
    require(account['error'] is None and account['archive_present'] and done['fresh_test_outcomes_inspected'] is False
        and digest(private/'results.tar.gz')==done['archive_sha256']
        and digest(bpath)==account['instance_before_sha256'] and digest(apath)==account['instance_after_sha256'],'Incomplete archive/provider proof')
    require(before['name']==after['name']==allocation['vm'] and before['id']==after['id'] and after['status']=='TERMINATED'
        and after['machineType'].endswith('/g2-standard-4') and after['zone'].endswith('/'+allocation['zone']), 'Wrong stopped allocation')
    start=before.get('lastStartTimestamp',before['creationTimestamp']);stop=after['lastStopTimestamp'];seconds=math.ceil((utc(stop)-utc(start)).total_seconds())
    require(seconds==account['allocated_seconds'] and 0<seconds<=execution['provider_seconds_limit']+120
        and abs(utc(start).timestamp()-execution['provider_start_epoch'])<1e-6,'Duration does not reconcile')
    prior=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
    require(account['prior_planning_usd']==execution['prior_closed_planning_usd']==prior
        and execution['project_total_limit_usd']==70. and execution['new_stage_allowance_usd']==70-prior
        and account['storage_network_shutdown_reserve_usd']==.8 and not execution['allowance_reset']
        and not execution['further_stage_authorized'] and done['source_commit']==execution['source_commit'],'Changed cap/carried authorization')
    total=prior+.8+account['failed_request_reserve_usd']+seconds*account['hourly_guard_usd']/3600
    require(abs(total-account['current_planning_usd'])<1e-9 and total<=70.,'Cumulative cap exceeded')
    cloud=Cloud(config);fleet=cloud.read(['compute','instances','list']);current=[v for v in fleet if v['id']==before['id']]
    require(len(current)==1 and current[0]['status']=='TERMINATED' and current[0]['lastStopTimestamp']==stop
        and all(v['status']=='TERMINATED' for v in fleet),'Provider fleet not stopped')
    for old in json.loads((private/'fleet_before.json').read_text()):
        match=[v for v in fleet if v['id']==old['id']]
        require(len(match)==1 and old['status']==match[0]['status']=='TERMINATED'
            and old.get('lastStartTimestamp')==match[0].get('lastStartTimestamp')
            and [d['source'] for d in old['disks']]==[d['source'] for d in match[0]['disks']],'An original resource changed')
    write(private/'fleet_closed.json',fleet)
    price=json.loads((ART/'ACTIVE_PRICE.json').read_text());snap=json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    require(verify(snap,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,'Catalog rate changed')
    result=dict(status='closed_gpu_stopped_archive_verified',verified_at_utc=utcnow(),vm=before['name'],zone=allocation['zone'],
        source_commit=done['source_commit'],archive_sha256=done['archive_sha256'],provider_start_utc=start,provider_stop_utc=stop,
        rounded_allocated_seconds=seconds,prior_closed_planning_usd=prior,storage_network_shutdown_reserve_usd=.8,
        failed_request_reserve_usd=account['failed_request_reserve_usd'],hourly_guard_usd=account['hourly_guard_usd'],
        closed_incremental_conservative_planning_usd=total-prior,closed_cumulative_conservative_planning_usd=total,
        allocated_gpu_only_catalog_usd=seconds*price['gpu_usd_per_hour']/3600,
        allocated_gpu_cpu_memory_catalog_usd=seconds*price['gpu_cpu_memory_usd_per_hour']/3600,
        invoice_claim=False,coupon_balance_claim=False,further_stage_started=False,
        cost_scope='Full allocation, including collection, feature extraction, CPU fits, evaluation and idle. Serving cost is separately measured.',
        reserve_scope='Single USD0.80 storage/network/shutdown reserve; old stopped disks remain preserved and may have storage charges.',
        private_evidence_sha256={p.name:digest(p) for p in (bpath,apath,private/'search_accounting.json',private/'fleet_closed.json')})
    write(ART/'FINAL_ALLOCATION.json',result)
    write(ART/'FLEET_STOP_VERIFIED.json',dict(verified_at_utc=result['verified_at_utc'],instances=[dict(name=v['name'],zone=v['zone'].split('/')[-1],status=v['status']) for v in fleet],original_instances_restarted=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    r=close(json.loads(Path(a.config).read_text()));print(json.dumps({k:r[k] for k in ('status','closed_incremental_conservative_planning_usd','closed_cumulative_conservative_planning_usd')}))
