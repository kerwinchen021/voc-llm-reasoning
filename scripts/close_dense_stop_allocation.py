"""Publish the reconciled original allocation without opening any test answer."""
from pathlib import Path
import argparse,json,math
from datetime import datetime
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import ART


def close(private):
    private=Path(private);done=json.loads((private/'completed.json').read_text());account=json.loads((private/'search_accounting.json').read_text())
    profile=json.loads((ART/'ALLOCATED_PROFILE.json').read_text());before=json.loads((private/'attempt-000/instance_before.json').read_text());after=json.loads((private/'attempt-000/instance_after.json').read_text())
    require(done['provider_gpu_stopped'] and done['raw_answers_not_inspected'] and account['error'] is None
        and account['archive_present'] and after['status']=='TERMINATED','Original paid allocation is unresolved')
    require(digest(private/'results.tar.gz')==done['archive_sha256'] and account['instance_before_sha256']==digest(private/'attempt-000/instance_before.json')
        and account['instance_after_sha256']==digest(private/'attempt-000/instance_after.json'),'Original allocation evidence changed')
    started=before.get('lastStartTimestamp',before['creationTimestamp'])
    seconds=math.ceil((datetime.fromisoformat(after['lastStopTimestamp'])-datetime.fromisoformat(started)).total_seconds())
    total=account['prior_planning_usd']+account['storage_network_reserve_usd']+account['failed_request_reserve_usd']+seconds*account['hourly_guard_usd']/3600
    require(seconds==account['allocated_seconds'] and abs(total-account['current_planning_usd'])<1e-9 and abs(total-done['closed_planning_usd'])<1e-9 and total<=80,'Original ledger does not reconcile')
    r=dict(status='closed_gpu_stopped',vm=profile['vm'],zone=profile['zone'],start_at_utc=started,stop_at_utc=after['lastStopTimestamp'],
        rounded_allocated_seconds=seconds,prior_closed_conservative_planning_usd=account['prior_planning_usd'],
        current_stage_conservative_planning_usd=total-account['prior_planning_usd'],closed_cumulative_conservative_planning_usd=total,
        hourly_guard_usd=account['hourly_guard_usd'],storage_network_reserve_usd=account['storage_network_reserve_usd'],
        project_total_limit_usd=80.,archive_sha256=done['archive_sha256'],invoice_claim=False,source_commit=done['source_commit'],
        private_accounting_sha256=digest(private/'search_accounting.json'),instance_before_sha256=account['instance_before_sha256'],instance_after_sha256=account['instance_after_sha256'],
        raw_test_outcomes_opened=False,temporary_resources_deleted=False)
    destination=ART/'FINAL_ALLOCATION.json'
    if destination.exists():require(json.loads(destination.read_text())==r,'Do not replace a closed allocation')
    else:destination.write_text(json.dumps(r,indent=2)+'\n')
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--private',required=True);a=p.parse_args();r=close(a.private)
    print(json.dumps({k:r[k] for k in ('status','rounded_allocated_seconds','closed_cumulative_conservative_planning_usd')}))
