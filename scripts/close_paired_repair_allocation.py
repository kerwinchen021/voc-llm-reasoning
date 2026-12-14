"""Close the resumed interval independently of whether the scientific gate passed."""
from pathlib import Path
import argparse,json
from scripts.audit_compare_study import digest,require
from scripts.paired_repair_design import ART,PREVIOUS
from scripts.run_paired_repair_cloud import resumed_seconds


def close(private):
    private=Path(private);account=json.loads((private/'allocation_accounting.json').read_text());after=json.loads((private/'instance_after.json').read_text())
    previous=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text());seconds=resumed_seconds(after,previous['stop_at_utc'])
    require(digest(private/'instance_after.json')==account['instance_after_sha256'] and seconds==account['allocated_seconds'],'Resumed provider interval changed')
    total=previous['closed_cumulative_conservative_planning_usd']+account['storage_network_shutdown_reserve_usd']+seconds*account['hourly_guard_usd']/3600
    require(abs(total-account['current_closed_planning_usd'])<1e-9 and account['prior_closed_planning_usd']==previous['closed_cumulative_conservative_planning_usd'] and total<=80,'Resumed carried ledger does not reconcile')
    if account['archive_present']:
        done=json.loads((private/'completed.json').read_text());require(done['provider_gpu_stopped'] and done['raw_answers_not_inspected'] and digest(private/'results.tar.gz')==done['archive_sha256'],'Resumed archive is unresolved')
        archive=done['archive_sha256']
    else:archive=None
    profile=json.loads((ART/'REGISTRATION.json').read_text())
    r=dict(status='closed_gpu_stopped',vm=profile['reuse_vm'],zone=profile['reuse_zone'],
        start_at_utc=after.get('lastStartTimestamp') if seconds else None,stop_at_utc=after['lastStopTimestamp'],rounded_allocated_seconds=seconds,
        prior_closed_conservative_planning_usd=previous['closed_cumulative_conservative_planning_usd'],
        current_stage_conservative_planning_usd=total-previous['closed_cumulative_conservative_planning_usd'],closed_cumulative_conservative_planning_usd=total,
        storage_network_reserve_usd=account['storage_network_shutdown_reserve_usd'],hourly_guard_usd=account['hourly_guard_usd'],project_total_limit_usd=80.,
        archive_sha256=archive,run_error=account['error'],invoice_claim=False,allowance_reset=False,private_accounting_sha256=digest(private/'allocation_accounting.json'),
        instance_after_sha256=account['instance_after_sha256'],temporary_resources_deleted=False)
    p=ART/'FINAL_ALLOCATION.json'
    if p.exists():require(json.loads(p.read_text())==r,'Do not replace a closed resumed allocation')
    else:p.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('status','rounded_allocated_seconds','closed_cumulative_conservative_planning_usd')}));return r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--private',required=True);a=p.parse_args();close(a.private)
