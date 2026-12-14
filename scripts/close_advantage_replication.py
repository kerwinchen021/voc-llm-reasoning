"""Close B64 only after opaque archive verification and provider STOP."""
import argparse,json,math
from pathlib import Path
from scripts.advantage_replication_design import ART,PARENT
from scripts.audit_compare_study import digest,require
from scripts.global_gpu_search import Cloud,write,utcnow
from scripts.global_gpu_profiles import verify
from scripts.verify_resource_prices import utc

def close(config):
 root=Path(config['output']);done=json.loads((root/'completed.json').read_text());account=json.loads((root/'search_accounting.json').read_text());execution=json.loads((root/'execution-plan.json').read_text())
 paths=list(root.glob('attempt-*/instance_before.json'));require(len(paths)==1,'Reconcile every replication allocation')
 before=json.loads(paths[0].read_text());after=json.loads(paths[0].with_name('instance_after.json').read_text());profile=json.loads((ART/'ALLOCATED_PROFILE.json').read_text())
 require(account['error'] is None and account['archive_present'] and not done['fresh_test_outcomes_inspected']
  and digest(root/'results.tar.gz')==done['archive_sha256'] and digest(paths[0])==account['instance_before_sha256']
  and digest(paths[0].with_name('instance_after.json'))==account['instance_after_sha256'],'Incomplete opaque archive/provider proof')
 require(before['id']==after['id'] and before['name']==after['name']==profile['vm'] and after['status']=='TERMINATED','Wrong stopped replication allocation')
 start=before.get('lastStartTimestamp',before['creationTimestamp']);stop=after['lastStopTimestamp'];seconds=math.ceil((utc(stop)-utc(start)).total_seconds())
 prior=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
 total=prior+.3+account['failed_request_reserve_usd']+seconds*account['hourly_guard_usd']/3600
 require(seconds==account['allocated_seconds'] and 0<seconds<=execution['provider_seconds_limit']+120
  and prior==account['prior_planning_usd']==execution['prior_closed_planning_usd'] and execution['project_total_limit_usd']==70.
  and not execution['allowance_reset'] and abs(total-account['current_planning_usd'])<1e-9 and total<=70.,'Replication duration/carried cap differs')
 cloud=Cloud(config);fleet=cloud.read(['compute','instances','list']);require(all(v['status']=='TERMINATED' for v in fleet),'A GPU remains running')
 for old in json.loads((root/'fleet_before.json').read_text()):
  match=[v for v in fleet if v['id']==old['id']];require(len(match)==1 and match[0]['status']==old['status']=='TERMINATED'
   and old.get('lastStartTimestamp')==match[0].get('lastStartTimestamp') and [d['source'] for d in old['disks']]==[d['source'] for d in match[0]['disks']],'An existing stopped resource changed')
 write(root/'fleet_closed.json',fleet);price=json.loads((ART/'ACTIVE_PRICE.json').read_text());snap=json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
 require(verify(snap,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,'Price failed reproduction')
 result=dict(status='closed_gpu_stopped_archive_verified',verified_at_utc=utcnow(),vm=before['name'],zone=profile['zone'],source_commit=done['source_commit'],archive_sha256=done['archive_sha256'],
  provider_start_utc=start,provider_stop_utc=stop,rounded_allocated_seconds=seconds,prior_closed_planning_usd=prior,storage_network_shutdown_reserve_usd=.3,
  failed_request_reserve_usd=account['failed_request_reserve_usd'],hourly_guard_usd=account['hourly_guard_usd'],closed_incremental_conservative_planning_usd=total-prior,
  closed_cumulative_conservative_planning_usd=total,allocated_gpu_only_catalog_usd=seconds*price['gpu_usd_per_hour']/3600,
  allocated_gpu_cpu_memory_catalog_usd=seconds*price['gpu_cpu_memory_usd_per_hour']/3600,invoice_claim=False,coupon_balance_claim=False,further_stage_started=False,
  scope='Full B64 allocation including setup, measurements and idle; carried A64/prior expenses are never reset.',
  private_evidence_sha256={p.name:digest(p) for p in (paths[0],paths[0].with_name('instance_after.json'),root/'search_accounting.json',root/'fleet_closed.json')})
 write(ART/'FINAL_ALLOCATION.json',result);write(ART/'FLEET_STOP_VERIFIED.json',dict(verified_at_utc=result['verified_at_utc'],instances=[dict(name=v['name'],zone=v['zone'].split('/')[-1],status=v['status']) for v in fleet],original_instances_restarted=False));return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();r=close(json.loads(Path(a.config).read_text()));print(json.dumps({k:r[k] for k in ('status','closed_incremental_conservative_planning_usd','closed_cumulative_conservative_planning_usd')}))
