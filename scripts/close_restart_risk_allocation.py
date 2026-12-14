"""Close the one authorized pilot account from verified stopped-provider evidence.

This command never starts, stops or deletes a resource. It does not open smoke
outcomes and does not treat a catalog estimate as an invoice or credit balance.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.audit_compare_study import digest, require
from scripts.global_gpu_search import Cloud, utcnow, write
from scripts.global_gpu_profiles import verify
from scripts.restart_risk_design import ART
from scripts.verify_resource_prices import utc


def close(config):
    private = Path(config['output'])
    complete = json.loads((private/'completed.json').read_text())
    account = json.loads((private/'search_accounting.json').read_text())
    execution = json.loads((private/'execution-plan.json').read_text())
    allocation = json.loads((ART/'ALLOCATED_PROFILE.json').read_text())
    attempts = list(private.glob('attempt-*/instance_before.json'))
    require(len(attempts) == 1, 'Require exactly one allocated pilot instance')
    before_path = attempts[0]; after_path = before_path.with_name('instance_after.json')
    before = json.loads(before_path.read_text()); after = json.loads(after_path.read_text())
    ordinary = account['error'] is None and account['archive_present']
    recovered = False
    if complete.get('transport_recovered'):
        recovery = json.loads((private/'RECONNECT_RECOVERY.json').read_text())
        recovered = (recovery['status'] == 'opaque_archive_recovered_hash_verified'
            and recovery['fresh_outcomes_inspected'] is False
            and recovery['remote_experiment_exit_code'] == 0
            and recovery['archive_sha256'] == complete['archive_sha256']
            and complete['original_accounting_sha256'] == digest(private/'search_accounting.json')
            and isinstance(account['error'], str) and account['error'].startswith('Archive/source transfer failed'))
    require((ordinary or recovered)
        and complete['fresh_test_outcomes_inspected'] is False
        and digest(private/'results.tar.gz') == complete['archive_sha256']
        and digest(before_path) == account['instance_before_sha256']
        and digest(after_path) == account['instance_after_sha256'], 'Incomplete archive/provider closeout')
    require(before['name'] == after['name'] == allocation['vm']
        and before['id'] == after['id'] and after['status'] == 'TERMINATED'
        and after['zone'].split('/')[-1] == allocation['zone'], 'Changed allocation identity/state')
    start = before.get('lastStartTimestamp', before['creationTimestamp']); stop = after['lastStopTimestamp']
    seconds = math.ceil((utc(stop)-utc(start)).total_seconds())
    require(seconds == account['allocated_seconds'] and 0 < seconds <= execution['provider_seconds_limit']+120
        and abs(utc(start).timestamp()-execution['provider_start_epoch']) < 1e-6,
        'Allocated duration does not reconcile')
    require(execution['source_commit'] == complete['source_commit']
        and execution['further_stage_authorized'] is False and execution['allowance_reset'] is False
        and execution['project_total_limit_usd'] == account['prior_planning_usd']+4 and execution['new_stage_allowance_usd'] == 4
        and account['storage_network_shutdown_reserve_usd'] == .6,
        'Wrong authorization or duplicated storage/network reserve')
    total = account['prior_planning_usd']+.6+account['failed_request_reserve_usd']+seconds*account['hourly_guard_usd']/3600
    require(abs(total-account['current_planning_usd']) < 1e-9
        and total <= account['prior_planning_usd']+4 and total-account['prior_planning_usd'] <= 4+1e-6,
        'Closed account exceeds its incremental or cumulative allowance')
    cloud = Cloud(config)
    fleet = cloud.read(['compute', 'instances', 'list'])
    current = [v for v in fleet if v['name'] == before['name']]
    require(len(current) == 1 and current[0]['id'] == before['id']
        and current[0]['status'] == 'TERMINATED' and current[0]['lastStopTimestamp'] == stop,
        'Live provider has not confirmed the same stopped instance')
    original = json.loads((private/'fleet_before.json').read_text())
    for old in original:
        match = [v for v in fleet if v['id'] == old['id']]
        require(len(match) == 1 and old['status'] == match[0]['status'] == 'TERMINATED'
            and match[0].get('lastStartTimestamp') == old.get('lastStartTimestamp')
            and [d['source'] for d in match[0]['disks']] == [d['source'] for d in old['disks']],
            'A preserved instance was restarted or its disks changed')
    require(all(v['status'] == 'TERMINATED' for v in fleet), 'Another instance is active')
    write(private/'fleet_closed.json', fleet)
    price = json.loads((ART/'ACTIVE_PRICE.json').read_text())
    snapshot = json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    require(verify(snapshot, price['region'], price['machine_type'], price['gpu_type'], price['zone']) == price,
        'Published catalog rate does not reproduce')
    public = {
        'status': 'closed_gpu_stopped_archive_verified', 'verified_at_utc': utcnow(),
        'vm': before['name'], 'zone': allocation['zone'], 'source_commit': complete['source_commit'],
        'archive_sha256': complete['archive_sha256'], 'provider_start_utc': start,
        'provider_stop_utc': stop, 'rounded_allocated_seconds': seconds,
        'prior_closed_planning_usd': account['prior_planning_usd'],
        'storage_network_shutdown_reserve_usd': .6,
        'failed_request_reserve_usd': account['failed_request_reserve_usd'],
        'hourly_guard_usd': account['hourly_guard_usd'],
        'closed_incremental_conservative_planning_usd': total-account['prior_planning_usd'],
        'closed_cumulative_conservative_planning_usd': total,
        'allocated_gpu_only_catalog_usd': seconds*price['gpu_usd_per_hour']/3600,
        'allocated_gpu_cpu_memory_catalog_usd': seconds*price['gpu_cpu_memory_usd_per_hour']/3600,
        'invoice_claim': False, 'coupon_balance_claim': False, 'further_stage_started': False,
        'archive_transport_recovered': recovered,
        'cost_scope': 'Allocation estimates include collection, fitting, evaluation and idle time. '
            'Per-query deployment GPU costs in the experiment are a separate measurement.',
        'reserve_scope': 'Single USD0.60 planning reserve for this stage storage/network/shutdown; '
            'preserved old disks still have storage charges. This is not a billing export.',
        'private_evidence_sha256': {p.name: digest(p) for p in
            (before_path, after_path, private/'search_accounting.json', private/'fleet_closed.json')},
    }
    write(ART/'FINAL_ALLOCATION.json', public)
    write(ART/'FLEET_STOP_VERIFIED.json', {'verified_at_utc': public['verified_at_utc'],
        'instances': [{'name': v['name'], 'zone': v['zone'].split('/')[-1], 'status': v['status'],
            'gpu_count': sum(a['acceleratorCount'] for a in v.get('guestAccelerators', []))} for v in fleet],
        'original_instances_restarted': False, 'private_fleet_sha256': digest(private/'fleet_closed.json')})
    return public


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True)
    result = close(json.loads(Path(p.parse_args().config).read_text()))
    print(json.dumps({k: result[k] for k in ('status', 'rounded_allocated_seconds',
        'closed_incremental_conservative_planning_usd', 'closed_cumulative_conservative_planning_usd')}))
