"""Carry the closed expense chain into one guarded restart of the same study VM.

Never creates another VM, image, router or overlapping allocation. Ordinary
credentials remain in the private CLI configuration. The original study must
already have an archived successful closeout before this program can proceed.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time
from scripts.audit_compare_study import digest, require
from scripts.build_study_bundle import build
from scripts.capture_gcp_prices import capture
from scripts.global_gpu_profiles import verify
from scripts.global_gpu_search import Cloud, write, utcnow
from scripts.lora_study_design import runtime_guard


def source_paths():
    # Exact fitting inputs and quotes; original independent outcome batches
    # have no place in the controller's source bundle.
    return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        'artifacts/joint-voc-20261111/previous-action-training-items.json',
        'artifacts/joint-voc-20261111/run/training',
        'artifacts/joint-voc-20261111/run/model/controller.json','artifacts/lora-voc-20261111']


def closed_account(directory):
    directory = Path(directory); account = json.loads((directory/'search_accounting.json').read_text())
    require(account['allocations'] and account['invoice_claim'] is False, 'Require the complete previous planning ledger')
    total = account['prior_planning_usd']
    for row in account['allocations']:
        folder = directory/row['attempt_tag']; before = folder/'instance_before.json'; after = folder/'instance_after.json'
        require(digest(before) == row['private_before_sha256'] and digest(after) == row['private_after_sha256'],
                'Previous provider snapshots changed')
        b, a = (json.loads(p.read_text()) for p in (before, after))
        require(a['status'] == 'TERMINATED', 'Previous allocation not closed')
        seconds = math.ceil((datetime.fromisoformat(a['lastStopTimestamp']) -
                             datetime.fromisoformat(b.get('lastStartTimestamp', b['creationTimestamp']))).total_seconds())
        require(seconds == row['rounded_allocated_seconds'] and row['hourly_guard_usd'] >= 1., 'Previous duration or guard changed')
        total += seconds*row['hourly_guard_usd']/3600
    for row in account['failed_requests']:
        require(row['request_wall_planning_reserve_usd'] >= 0, 'Negative capacity-request expense')
        total += row['request_wall_planning_reserve_usd']
    require(abs(total-account['current_planning_usd']) < 1e-8 and 41.910252621349656 <= total < 55,
            'Cumulative cost does not reconcile')
    return account, total


def run(config):
    cloud = Cloud(config); previous = Path(config['previous_root']); root = Path(config['output'])
    require(not root.exists(), 'Never replay an existing follow-up request'); root.mkdir(parents=True)
    complete = json.loads((previous/'completed.json').read_text()); account, prior = closed_account(previous)
    original = Path(complete['attempt']); require(digest(original/'results.tar.gz') == complete['archive_sha256'], 'Original archive missing or changed')
    require(complete['test_outcomes_inspected'] is False and all(not r['error'] for r in account['allocations']), 'Original study did not close successfully')
    vm, zone = account['allocations'][-1]['vm'], account['allocations'][-1]['zone']
    fleet = cloud.read(['compute', 'instances', 'list']); require(all(v['status'] == 'TERMINATED' for v in fleet), 'Another allocation is active')
    old = json.loads((original/'instance_after.json').read_text()); current = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
    require(current['status'] == 'TERMINATED' and current['lastStopTimestamp'] == old['lastStopTimestamp'], 'Original VM was restarted outside this ledger')
    pending = cloud.read(['compute', 'operations', 'list', '--filter=status!=DONE'])
    require(not pending, 'Unresolved provider operations remain')
    write(root/'fleet_before.json', fleet); write(root/'prior_account.json', account)
    public = Path('artifacts/lora-voc-20261111'); public.mkdir(exist_ok=True)
    os.environ['CLOUDSDK_PYTHON'] = config['sdk_python']
    snapshot = capture(config['gcloud'], config['config_dir'], config['project'], public/'PRICE_BEFORE.json',
        root/'raw-prices', profile='global-gpu')
    price = verify(snapshot, zone.rsplit('-', 1)[0], current['machineType'].split('/')[-1], 'nvidia-l4', zone)
    v2 = json.loads(Path('artifacts/joint-voc-20261111/run/model/controller.json').read_text())
    require(price['gpu_usd_per_hour'] == v2['gpu_usd_per_hour'], 'Regional rate changed; revise the registered adaptation before spending')
    guard = runtime_guard(prior, price['conservative_hourly_guard_usd'])
    write(public/'ACTIVE_PRICE.json', price); write(public/'BUDGET_GUARD.json', guard)
    write(public/'PRIOR_SESSION_CLOSEOUT.json', {'previous_account_sha256': digest(previous/'search_accounting.json'),
        'previous_archive_sha256': complete['archive_sha256'], 'closed_planning_usd': prior, 'invoice_claim': False,
        'new_gpu_started': False, 'previous_expenses_reset': False})
    subprocess.run(['git', 'add', str(public/'PRICE_BEFORE.json'), str(public/'ACTIVE_PRICE.json'),
        str(public/'BUDGET_GUARD.json'), str(public/'PRIOR_SESSION_CLOSEOUT.json')], check=True)
    subprocess.run(['git', 'commit', '-m', 'Carry the closed cumulative ledger and fresh regional rates into a bounded LoRA confirmation'], check=True)
    subprocess.run(['git', 'push', 'origin', 'panfeng-jiang'], check=True)
    result = cloud.command(['compute', 'instances', 'set-scheduling', vm, '--zone='+zone,
        '--max-run-duration='+str(guard['provider_seconds_limit'])+'s', '--instance-termination-action=STOP',
        '--no-restart-on-failure'], root/'scheduling')
    require(result.returncode == 0, 'Cannot set the independent provider deadline')
    scheduled = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
    require(scheduled['status'] == 'TERMINATED' and int(scheduled['scheduling']['maxRunDuration']['seconds']) == guard['provider_seconds_limit'] and
        scheduled['scheduling']['instanceTerminationAction'] == 'STOP', 'Provider safeguards did not persist')
    write(root/'scheduling_before_start.json', scheduled); write(root/'request_started.json', {'utc': utcnow(), 'vm': vm, 'zone': zone})
    request_started = time.monotonic(); before = None; archive_ok = False; error = None; source = None
    try:
        result = cloud.command(['compute', 'instances', 'start', vm, '--zone='+zone], root/'start')
        observed = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
        write(root/'start_observation.json', observed)
        fresh_start = observed.get('lastStartTimestamp') and datetime.fromisoformat(observed['lastStartTimestamp']) > datetime.fromisoformat(old['lastStopTimestamp'])
        if observed['status'] != 'TERMINATED' and fresh_start:
            before = observed; write(root/'instance_before.json', before)
        require(result.returncode == 0 and before and before['status'] == 'RUNNING', 'Original L4 restart unavailable; preserve the single request')
        require(before['scheduling']['provisioningModel'] == 'STANDARD' and not before['scheduling']['automaticRestart'] and
            int(before['scheduling']['maxRunDuration']['seconds']) == guard['provider_seconds_limit'] and
            len(before['guestAccelerators']) == 1 and before['guestAccelerators'][0]['acceleratorCount'] == 1 and
            before['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4'), 'Restarted allocation differs from guard')
        started = datetime.fromisoformat(before['lastStartTimestamp']).timestamp()
        provider_deadline = int(started)+guard['provider_seconds_limit']; guest_deadline = provider_deadline-600
        write(public/'ALLOCATED_PROFILE.json', {'vm': vm, 'zone': zone, 'restart_of_same_study_vm': True,
            'start_utc': datetime.fromtimestamp(started, timezone.utc).isoformat(), 'budget_guard_sha256': digest(public/'BUDGET_GUARD.json'),
            'provider_deadline_epoch': provider_deadline, 'guest_deadline_epoch': guest_deadline, 'independent_outcomes_opened': False})
        subprocess.run(['git', 'add', str(public/'ALLOCATED_PROFILE.json')], check=True)
        subprocess.run(['git', 'commit', '-m', 'Freeze the single restarted L4 allocation before fitting any LoRA parameters'], check=True)
        subprocess.run(['git', 'push', 'origin', 'panfeng-jiang'], check=True)
        source = build(root/'source.tar.gz', public/'SOURCE_BUNDLE.json',paths=source_paths())
        remote = '/opt/voc-pilot/lora-study-'+root.name
        write(Path(config['control']), {'parent': str(root.resolve()), 'supervisor_pid': os.getpid(), 'vm': vm, 'zone': zone,
            'remote': remote, 'planning_before_usd': guard['prior_planning_with_reserve_usd'], 'provider_deadline_epoch': provider_deadline})
        execution = {**guard, 'provider_start_epoch': started, 'provider_deadline_epoch': provider_deadline,
            'guest_deadline_epoch': guest_deadline, 'source_commit': source['source_commit'],
            'source_archive_sha256': source['archive_sha256'], 'price_sha256': digest(public/'ACTIVE_PRICE.json'),
            'prior_closed_ledger_sha256': digest(previous/'search_accounting.json')}
        write(root/'execution-plan.json', execution)
        for retry in range(12):
            try: cloud.ssh(vm, zone, 'true', root/'connect'); break
            except RuntimeError:
                if retry == 11: raise
                time.sleep(5)
        cloud.scp(str((root/'source.tar.gz').resolve()), vm+':~/voc-lora-source.tar.gz', zone, root/'source-copy')
        cloud.scp(str((root/'execution-plan.json').resolve()), vm+':~/voc-lora-plan.json', zone, root/'plan-copy')
        command = ('sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/voc-lora-source.tar.gz -C '+shlex.quote(remote)+
            ' && sudo cp ~/voc-lora-plan.json '+shlex.quote(remote+'/EXECUTION_PLAN.json')+
            ' && sudo env VOC_BATCH_WORKSPACE='+shlex.quote(remote)+" VOC_DEADLINE_EPOCH='"+str(guest_deadline)+"' bash "+shlex.quote(remote+'/scripts/gcp_lora_vm.sh'))
        result = cloud.command(['compute', 'ssh', vm, '--zone='+zone, '--tunnel-through-iap',
            '--ssh-key-file='+config['ssh_key'], '--command='+command], root/'run', adapter=True)
        (root/'ssh_exit_code.txt').write_text(str(result.returncode)+'\n')
        cloud.ssh(vm, zone, 'sudo tar -czf /tmp/voc-lora-results.tar.gz -C '+shlex.quote(remote)+
            ' outputs/lora-voc-study && sudo chmod 644 /tmp/voc-lora-results.tar.gz', root/'archive')
        cloud.scp(vm+':/tmp/voc-lora-results.tar.gz', str((root/'results.tar.gz').resolve()), zone, root/'download'); archive_ok = True
        require(result.returncode == 0, 'LoRA phase failed; partial archive preserved')
    except BaseException as exc:
        error = str(exc); write(root/'failure.json', {'error': error, 'at_utc': utcnow(), 'heldout_outcomes_inspected': False})
    finally:
        after = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
        if after['status'] != 'TERMINATED':
            cloud.command(['compute', 'instances', 'stop', vm, '--zone='+zone], root/'stop')
            after = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
        write(root/'instance_after.json', after); require(after['status'] == 'TERMINATED', 'Restarted GPU not confirmed stopped')
        if before:
            seconds = math.ceil((datetime.fromisoformat(after['lastStopTimestamp']) - datetime.fromisoformat(before['lastStartTimestamp'])).total_seconds())
            charge = seconds*guard['hourly_guard_usd']/3600
        else:
            seconds = 0; charge = (time.monotonic()-request_started)*guard['hourly_guard_usd']/3600
        total = guard['prior_planning_with_reserve_usd']+charge
        require(total <= 55, 'Cumulative project budget exceeded')
        write(root/'search_accounting.json', {'prior_closed_planning_usd': prior, 'prior_planning_usd': guard['prior_planning_with_reserve_usd'],
            'current_planning_usd': total, 'rounded_allocated_seconds': seconds, 'guard_charge_usd': charge,
            'hourly_guard_usd': guard['hourly_guard_usd'], 'archive_present': archive_ok, 'vm': vm, 'zone': zone,
            'duration_basis': 'provider_start_stop' if before else 'full_request_wall_reserve_without_a_fresh_provider_start',
            'error': error, 'invoice_claim': False, 'private_after_sha256': digest(root/'instance_after.json'),
            'private_before_sha256': digest(root/'instance_before.json') if before else None})
    if archive_ok and error is None:
        write(root/'completed.json', {'source_commit': source['source_commit'], 'archive_sha256': digest(root/'results.tar.gz'),
            'planning_usd': total, 'test_outcomes_inspected': False})
        print('LORA_ARCHIVE_READY_GPU_STOPPED', flush=True); return
    raise RuntimeError('Follow-up stopped with preserved failure; reconcile the same request, never replay it')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--config', required=True)
    run(json.loads(Path(parser.parse_args().config).read_text()))
