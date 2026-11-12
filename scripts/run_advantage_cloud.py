"""One cumulative-USD70 advantage study on one temporary L4, carrying every closed prior expense.

No original VM is restarted, deleted or modified. The provider deadline is
independent of SSH and the guest. Failed allocations are reconciled, not replayed.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from scripts.audit_compare_study import digest, require
from scripts.build_study_bundle import build
from scripts.global_gpu_search import Cloud, write, utcnow
from scripts.global_gpu_profiles import verify
from scripts.restart_lora_study import closed_account
from scripts.advantage_design import ART, ENCODER, guard, PREVIOUS


def source_paths():
    return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        str(ART/'AUTHORIZATION.json'),str(ART/'ACTIVE_PRICE.json'),str(ART/'BUDGET_GUARD.json'),
        'artifacts/batch-tail-stage-a-20261111/old512-training-items.json',
        'artifacts/batch-tail-stage-a-20261111/run/training/new-training-items.json',
        'artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl',
        str(ENCODER/'controller.json'),str(ENCODER/'adapter_and_head.safetensors'),str(ENCODER/'resource-model.json')]


def reconcile(config):
    from scripts.run_restart_risk_cloud import reconcile as previous_base
    previous=previous_base(config);root=Path(config['risk_previous_root'])
    account=json.loads((root/'search_accounting.json').read_text());done=json.loads((root/'completed.json').read_text())
    closed=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text());cleanup=json.loads((PREVIOUS/'CLEANUP_VERIFIED.json').read_text())
    before=root/'attempt-000/instance_before.json';after=root/'attempt-000/instance_after.json'
    require(account['prior_planning_usd']==previous and digest(root/'results.tar.gz')==done['archive_sha256']==closed['archive_sha256']
        and digest(before)==account['instance_before_sha256'] and digest(after)==account['instance_after_sha256'], 'Prior risk allocation/archive changed')
    recovered=json.loads((root/'RECONNECT_RECOVERY.json').read_text())
    require(done.get('transport_recovered') and recovered['remote_experiment_exit_code']==0
        and recovered['archive_sha256']==done['archive_sha256']
        and done['original_accounting_sha256']==digest(root/'search_accounting.json'), 'Prior transport recovery changed')
    b=json.loads(before.read_text());a=json.loads(after.read_text());require(a['status']=='TERMINATED','Prior GPU not stopped')
    seconds=math.ceil((datetime.fromisoformat(a['lastStopTimestamp'])-datetime.fromisoformat(b['lastStartTimestamp'])).total_seconds())
    total=previous+.6+account['failed_request_reserve_usd']+seconds*account['hourly_guard_usd']/3600
    require(seconds==account['allocated_seconds'] and abs(total-account['current_planning_usd'])<1e-9
        and abs(total-closed['closed_cumulative_conservative_planning_usd'])<1e-9
        and cleanup['status']=='temporary_resources_deleted_originals_preserved' and cleanup['running_instances']==0, 'Prior expense/cleanup chain differs')
    return total


def commit(paths, message):
    subprocess.run(['git', 'add', *map(str, paths)], check=True)
    changed = subprocess.run(['git', 'diff', '--cached', '--quiet', '--', *map(str, paths)])
    if changed.returncode == 0: return
    require(changed.returncode == 1, 'Cannot inspect staged pilot changes')
    subprocess.run(['git', 'commit', '-m', message], check=True)
    subprocess.run(['git', 'push', 'origin', 'panfeng-jiang'], check=True)


def run(config):
    cloud = Cloud(config); root = Path(config['output']); resume = False
    require(not root.exists(), 'Never replay an existing study'); root.mkdir(parents=True)
    prior = reconcile(config); failures = 0.; allocated = None
    auth = json.loads((ART/'AUTHORIZATION.json').read_text())
    require(auth['authorized_cumulative_planning_ceiling_usd'] == 70 and abs(auth['remaining_planning_allowance_usd']-(70-prior))<1e-9
        and auth['further_stage_authorized'] is False, 'Wrong user authorization')
    fleet = cloud.read(['compute', 'instances', 'list']); require(all(v['status'] == 'TERMINATED' for v in fleet), 'Another GPU is active')
    require(not cloud.read(['compute', 'operations', 'list', '--filter=status!=DONE']), 'Pending provider operation')
    write(root/'fleet_before.json', fleet)
    marker = ART/'REQUEST_STARTED.json'
    if not resume:
        require(not marker.exists(), 'This stage authorization already has a request; reconcile it, never reset its ledger')
        write(marker, {'run_tag': config['run_tag'], 'authorization_sha256': digest(ART/'AUTHORIZATION.json'),
            'prior_planning_usd': prior, 'started_at_utc': utcnow(), 'replay_allowed': False})
        commit([marker], 'Bind the single USD70-cap pilot authorization to one reconciled allocation search')
    image = 'voc-adv-env-20261112'
    if not resume:
        require(not cloud.read(['compute', 'images', 'list', '--filter=name='+image]), 'Temporary image already exists; reconcile instead of replaying')
    source_disk = cloud.read(['compute', 'disks', 'describe', 'voc-pilot-search-001', '--zone=us-east4-a'])
    require(source_disk['sizeGb'] == '100' and len(source_disk['users']) == 1, 'Unexpected preserved source disk')
    write(root/'source_disk_before.json', source_disk)
    if not resume:
        result = cloud.command(['compute', 'images', 'create', image, '--source-disk=voc-pilot-search-001',
            '--source-disk-zone=us-east4-a', '--storage-location=us'], root/'image-create')
        require(result.returncode == 0, 'Environment image preparation failed; no GPU requested')
    for check in range(90):
        prepared = cloud.read(['compute', 'images', 'describe', image])
        require(prepared['sourceDisk'] == source_disk['selfLink'], 'Copied environment belongs to a different disk')
        if prepared['status'] == 'READY': break
        require(prepared['status'] == 'PENDING', 'Environment image copy failed')
        if check % 3 == 0: print(json.dumps({'phase': 'waiting_for_environment_image', 'gpu_allocated': False}), flush=True)
        time.sleep(10)
    require(prepared['status'] == 'READY', 'Environment image not ready; no GPU requested')
    snap = json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    require(0 <= time.time()-datetime.fromisoformat(snap['retrieved_at_utc']).timestamp() <= 7200,
        'Price snapshot is stale; recapture before any GPU request')
    profiles = [('asia-southeast1', 'g2-standard-4'), ('europe-west4', 'g2-standard-4'),
        ('europe-west1', 'g2-standard-4'), ('asia-east1', 'g2-standard-4')]
    error = None; archive = False; source = None; after = None; current_guard = None
    try:
        for number, (region, machine) in enumerate(profiles):
            price = verify(snap, region, machine, 'nvidia-l4')
            if price['conservative_hourly_guard_usd'] > 1.1: continue
            current_guard = guard(prior, price['conservative_hourly_guard_usd'], failures)
            attempt = root/f'attempt-{number:03d}'; attempt.mkdir(exist_ok=resume and number == 0)
            vm = 'voc-adv-'+config['run_tag']+f'-{number:03d}'
            write(ART/'ACTIVE_PRICE.json', price); write(ART/'BUDGET_GUARD.json', current_guard)
            commit([ART/'ACTIVE_PRICE.json', ART/'BUDGET_GUARD.json'],
                'Carry the complete closed expense chain into the authorized USD70-cap pilot GPU request')
            write(attempt/'request_started.json', {'utc': utcnow(), 'vm': vm, 'region': region})
            begin = time.monotonic(); print(json.dumps({'phase': 'capacity_request', 'region': region, 'vm': vm}), flush=True)
            result = cloud.command(['compute', 'instances', 'bulk', 'create', '--predefined-names='+vm,
                '--region='+region, '--count=1', '--min-count=1', '--machine-type='+machine,
                '--image='+image, '--image-project='+cloud.project, '--boot-disk-size=100GB',
                '--boot-disk-type=pd-balanced', '--no-address', '--network=default', '--no-service-account',
                '--no-scopes', '--tags=voc-pilot', '--labels=voc-study=advantage-voc-20261112',
                '--maintenance-policy=TERMINATE', '--no-restart-on-failure', '--provisioning-model=STANDARD',
                '--max-run-duration='+str(current_guard['provider_seconds_limit'])+'s',
                '--instance-termination-action=STOP', '--format=json'], attempt/'create')
            matches = [v for v in cloud.read(['compute', 'instances', 'list']) if v['name'] == vm]
            if not matches:
                failures += (time.monotonic()-begin)*current_guard['hourly_guard_usd']/3600
                write(root/'failed_requests.json', {'planning_reserve_usd': failures, 'last_region': region})
                for d in cloud.read(['compute', 'disks', 'list', '--filter=name='+vm]):
                    require(not d.get('users') and d.get('sourceImage', '').endswith('/'+image), 'Unknown failed-request disk')
                    cloud.command(['compute', 'disks', 'delete', vm, '--zone='+d['zone'].split('/')[-1]], attempt/'failed-disk-delete')
                print(json.dumps({'capacity_unavailable': region, 'failure_reserve_usd': failures}), flush=True); continue
            require(len(matches) == 1, 'Unexpected multiple pilot instances')
            before = matches[0]; zone = before['zone'].split('/')[-1]
            allocated = (vm, zone, attempt, before); write(attempt/'instance_before.json', before)
            require(result.returncode == 0 and before['status'] == 'RUNNING', 'GPU request allocated but did not finish cleanly')
            require(int(before['scheduling']['maxRunDuration']['seconds']) == current_guard['provider_seconds_limit']
                and before['scheduling']['instanceTerminationAction'] == 'STOP'
                and before['scheduling']['provisioningModel'] == 'STANDARD'
                and len(before['guestAccelerators']) == 1 and before['guestAccelerators'][0]['acceleratorCount'] == 1
                and before['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4'), 'Incorrect provider protection')
            start = datetime.fromisoformat(before.get('lastStartTimestamp', before['creationTimestamp'])).timestamp()
            execution = {**current_guard, 'provider_start_epoch': start,
                'provider_deadline_epoch': int(start)+current_guard['provider_seconds_limit'],
                'guest_deadline_epoch': int(start)+current_guard['guest_seconds_limit']}
            write(ART/'ALLOCATED_PROFILE.json', {'vm': vm, 'zone': zone, 'price_sha256': digest(ART/'ACTIVE_PRICE.json'), **execution})
            commit([ART/'ALLOCATED_PROFILE.json'], 'Freeze one temporary L4 and independent shutdown deadlines before pilot collection')
            source = build(root/'source.tar.gz', ART/'SOURCE_BUNDLE.json', paths=source_paths())
            execution.update(source_commit=source['source_commit'], source_archive_sha256=source['archive_sha256'])
            write(root/'execution-plan.json', execution); remote = '/opt/voc-pilot/advantage-' +config['run_tag']
            write(config['control'], {'vm': vm, 'zone': zone, 'remote': remote, 'parent': str(root.absolute()),
                'supervisor_pid': os.getpid(), 'provider_deadline_epoch': execution['provider_deadline_epoch'],
                'prior_planning_usd': prior, 'stage_allowance_usd': 70-prior})
            for retry in range(12):
                try: cloud.ssh(vm, zone, 'true', attempt/'connect'); break
                except RuntimeError:
                    if retry == 11: raise
                    time.sleep(5)
            cloud.scp(str((root/'source.tar.gz').absolute()), vm+':~/voc-tail-source.tar.gz', zone, attempt/'source-copy')
            cloud.scp(str((root/'execution-plan.json').absolute()), vm+':~/voc-tail-plan.json', zone, attempt/'plan-copy')
            command = ('sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/voc-tail-source.tar.gz -C '+shlex.quote(remote)+
                ' && sudo cp ~/voc-tail-plan.json '+shlex.quote(remote+'/EXECUTION_PLAN.json')+
                ' && sudo env VOC_BATCH_WORKSPACE='+shlex.quote(remote)+' VOC_DEADLINE_EPOCH='+
                str(execution['guest_deadline_epoch'])+' bash '+shlex.quote(remote+'/scripts/gcp_advantage_vm.sh'))
            print(json.dumps({'phase': 'remote_pilot', 'vm': vm, 'zone': zone, 'provider_deadline_epoch': execution['provider_deadline_epoch']}), flush=True)
            result = cloud.command(['compute', 'ssh', vm, '--zone='+zone, '--tunnel-through-iap',
                '--ssh-key-file='+config['ssh_key'], '--command='+command], attempt/'run', adapter=True)
            (attempt/'ssh_exit_code.txt').write_text(str(result.returncode)+'\n')
            # Archive even a failed/interrupted run, then stop in the finally block.
            sha = cloud.ssh(vm, zone, 'test -f /var/tmp/voc-advantage-results.tar.gz && sha256sum /var/tmp/voc-advantage-results.tar.gz', attempt/'archive').decode().split()[0]
            cloud.scp(vm+':/var/tmp/voc-advantage-results.tar.gz', str((root/'results.tar.gz').absolute()), zone, attempt/'download')
            require(digest(root/'results.tar.gz') == sha, 'Downloaded archive differs from remote bytes'); archive = True
            require(result.returncode == 0, 'Pilot phase failed; partial archive preserved')
            break
        require(allocated, 'No L4 available within the pilot guard')
    except BaseException as exc:
        error = str(exc); write(root/'failure.json', {'error': error, 'utc': utcnow()})
    finally:
        seconds = 0; charge = 0.
        if allocated:
            vm, zone, attempt, before = allocated
            after = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
            if after['status'] != 'TERMINATED':
                cloud.command(['compute', 'instances', 'stop', vm, '--zone='+zone], attempt/'stop')
                after = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
            write(attempt/'instance_after.json', after); require(after['status'] == 'TERMINATED', 'Pilot GPU not confirmed stopped')
            seconds = math.ceil((datetime.fromisoformat(after['lastStopTimestamp'])-
                datetime.fromisoformat(before.get('lastStartTimestamp', before['creationTimestamp']))).total_seconds())
            charge = seconds*current_guard['hourly_guard_usd']/3600
        total = prior+.8+failures+charge
        require(total <= 70.+1e-9 and total-prior <= 70.-prior+1e-6, 'Pilot/cumulative planning limit exceeded')
        write(root/'search_accounting.json', {'prior_planning_usd': prior, 'storage_network_shutdown_reserve_usd': .8,
            'failed_request_reserve_usd': failures, 'current_planning_usd': total, 'allocated_seconds': seconds,
            'hourly_guard_usd': current_guard['hourly_guard_usd'] if allocated else None, 'guard_charge_usd': charge,
            'archive_present': archive, 'error': error, 'invoice_claim': False,
            'instance_before_sha256': digest(allocated[2]/'instance_before.json') if allocated else None,
            'instance_after_sha256': digest(allocated[2]/'instance_after.json') if allocated else None})
    if error is None and archive:
        write(root/'completed.json', {'source_commit': source['source_commit'], 'archive_sha256': digest(root/'results.tar.gz'),
            'planning_usd': total, 'fresh_test_outcomes_inspected': False})
        print('ADVANTAGE_ARCHIVE_READY_GPU_STOPPED', flush=True)
    else: raise RuntimeError('Pilot stopped with preserved failure; reconcile before another request')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--config', required=True)
    run(json.loads(Path(parser.parse_args().config).read_text()))
