"""Remove this optimization's disposable copies after pushed, audited backups."""
import argparse
import json
from pathlib import Path
import subprocess

from scripts.audit_compare_study import digest, require
from scripts.global_gpu_search import Cloud, utcnow, write
from scripts.run_stop_gain_cloud import IMAGE
from scripts.stop_gain_lora import ART


def clean(config):
    private = Path(config['output']); cloud = Cloud(config)
    require(not (ART/'CLEANUP_VERIFIED.json').exists(), 'Cleanup already verified; never replay deletion')
    closed = json.loads((ART/'FINAL_ALLOCATION.json').read_text())
    imported = json.loads((ART/'IMPORT.json').read_text())
    authorization = json.loads((ART/'CLEANUP_AUTHORIZATION.json').read_text())
    require(authorization.get('user_approved') is True and authorization.get('vm') == closed['vm']
        and authorization.get('zone') == closed['zone'] and authorization.get('boot_disk') == closed['vm']
        and authorization.get('image') == IMAGE, 'Specific user approval for these three resource names is required')
    require(closed['archive_sha256'] == imported['archive_sha256'] == digest(private/'results.tar.gz')
        and json.loads((ART/'TRAINING_AUDIT.json').read_text())['status'] == 'passed'
        and json.loads((ART/'DEVELOPMENT_VALIDATION.json').read_text())['status'] == 'passed', 'Complete verified backups required')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    remote = subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/panfeng-jiang'], text=True).split()[0]
    require(head == remote, 'Push all results before deleting disposable copies')
    for path in [ART/'FINAL_ALLOCATION.json', ART/'TRAINING_AUDIT.json', ART/'DEVELOPMENT_VALIDATION.json',
            *sorted((ART/'run/model').glob('*/adapter_and_head.safetensors'))]:
        saved = subprocess.check_output(['git', 'show', head+':'+str(path)])
        require(saved == path.read_bytes(), 'Backup not pushed: '+str(path))
    vm = closed['vm']; zone = closed['zone']
    require(vm == 'voc-stop-gain-61112-000' and zone == 'asia-southeast1-c', 'Only the actual single disposable allocation is in cleanup scope')
    before = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
    disk = cloud.read(['compute', 'disks', 'describe', vm, '--zone='+zone])
    image = cloud.read(['compute', 'images', 'describe', IMAGE])
    original = json.loads((private/'source_disk_before.json').read_text())
    require(before['status'] == 'TERMINATED' and len(before['disks']) == 1
        and before['disks'][0]['boot'] and before['disks'][0]['autoDelete']
        and before['disks'][0]['source'] == disk['selfLink']
        and disk['sizeGb'] == '100' and disk['sourceImage'] == image['selfLink']
        and disk['users'] == [before['selfLink']] and image['sourceDisk'] == original['selfLink'],
        'Refuse unknown, original or active resources')
    for name, value in (('cleanup_vm_before', before), ('cleanup_disk_before', disk), ('cleanup_image_before', image)):
        write(private/(name+'.json'), value)
    preserved = {}
    for name, original_zone in (('voc-pilot-001', 'us-central1-a'), ('voc-pilot-search-001', 'us-east4-a')):
        instance = cloud.read(['compute', 'instances', 'describe', name, '--zone='+original_zone])
        original_disk = cloud.read(['compute', 'disks', 'describe', name, '--zone='+original_zone])
        require(instance['status'] == 'TERMINATED', 'An original VM is active')
        preserved[name] = (instance['id'], original_disk['id'])
    result = cloud.command(['compute', 'instances', 'delete', vm, '--zone='+zone, '--delete-disks=all'], private/'cleanup-vm-delete')
    require(result.returncode == 0, 'Disposable VM deletion failed; reconcile provider state')
    require(not cloud.read(['compute', 'instances', 'list', '--filter=name='+vm])
        and not cloud.read(['compute', 'disks', 'list', '--filter=name='+vm]), 'Disposable boot disk remains')
    result = cloud.command(['compute', 'images', 'delete', IMAGE], private/'cleanup-image-delete')
    require(result.returncode == 0 and not cloud.read(['compute', 'images', 'list', '--filter=name='+IMAGE]), 'Disposable image remains')
    fleet = cloud.read(['compute', 'instances', 'list']); disks = cloud.read(['compute', 'disks', 'list'])
    images = cloud.read(['compute', 'images', 'list'])
    write(private/'cleanup_fleet_after.json', fleet); write(private/'cleanup_disks_after.json', disks)
    write(private/'cleanup_images_after.json', images)
    require(not any(value['name'] == IMAGE for value in images), 'Temporary image still exists')
    require(all(v['status'] == 'TERMINATED' for v in fleet) and len(fleet) == len(disks) == 2,
        'Unexpected remaining resources')
    require({v['name']: (v['id'], next(d['id'] for d in disks if d['name'] == v['name'])) for v in fleet} == preserved,
        'Original resource identities differ')
    result = dict(status='temporary_resources_deleted_originals_preserved', verified_at_utc=utcnow(),
        authorization_sha256=digest(ART/'CLEANUP_AUTHORIZATION.json'),
        results_pushed_commit=head, deleted_temporary_vm=vm, auto_deleted_boot_disk=vm,
        deleted_temporary_image=IMAGE, preserved_original_names=sorted(preserved), original_disks_preserved=True,
        running_instances=0, retained_original_disks_have_storage_charges=True,
        closed_cumulative_conservative_planning_usd=closed['closed_cumulative_conservative_planning_usd'],
        invoice_claim=False, new_paid_stage_started=False,
        private_provider_evidence_sha256={path.name: digest(path) for pattern in ('cleanup_*before.json', 'cleanup_*after.json')
            for path in private.glob(pattern)})
    (ART/'CLEANUP_VERIFIED.json').write_text(json.dumps(result, indent=2)+'\n')
    closed['temporary_vm_disk_image_cleanup_pending'] = False
    (ART/'FINAL_ALLOCATION.json').write_text(json.dumps(closed, indent=2)+'\n')
    complete = json.loads((ART/'STAGE_COMPLETE.json').read_text())
    complete.update(temporary_storage_cleanup_pending=False, cleanup_blocked_by_auto_review=False,
        cleanup_authorized=True, cleanup_blocker=None,
        cleanup_completed_at_utc=result['verified_at_utc'],
        cleanup_verification_sha256=digest(ART/'CLEANUP_VERIFIED.json'))
    complete['report_sha256']['FINAL_ALLOCATION.json'] = digest(ART/'FINAL_ALLOCATION.json')
    (ART/'STAGE_COMPLETE.json').write_text(json.dumps(complete, indent=2)+'\n')
    pending_path = ART/'CLEANUP_PENDING_APPROVAL.json'
    if pending_path.exists():
        pending = json.loads(pending_path.read_text())
        pending.update(previous_blocker_reason=pending.get('reason'),
            reason='Verified deletion of exactly the three resources after explicit user approval.',
            status='resolved_user_authorized_cleanup_completed',
            resolved_at_utc=result['verified_at_utc'], last_attempt_at_utc=result['verified_at_utc'],
            deletion_executed=True, disposable_storage_has_ongoing_charges=False,
            cloud_reauthentication_resolved=True)
        pending_path.write_text(json.dumps(pending, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--config', required=True); args = parser.parse_args()
    result = clean(json.loads(Path(args.config).read_text()))
    print(json.dumps({key: result[key] for key in ('status', 'running_instances')}))
