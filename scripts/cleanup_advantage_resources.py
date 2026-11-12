"""Remove only this study's stopped temporary resources after results are pushed."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from scripts.advantage_design import ART
from scripts.audit_compare_study import digest, require
from scripts.global_gpu_search import Cloud, utcnow, write


def pushed_bytes(commit, path):
    data = subprocess.check_output(['git', 'show', commit+':'+path.as_posix()])
    require(hashlib.sha256(data).hexdigest() == digest(path),
            'Save these exact results on the pushed branch before cleanup')


def cleanup(config, results_commit):
    require(subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip()
        == 'panfeng-jiang', 'Cleanup belongs to the user branch')
    remote = subprocess.check_output(['git', 'ls-remote', 'origin',
        'refs/heads/panfeng-jiang'], text=True).split()[0]
    require(remote == results_commit, 'Results commit must be the pushed branch head')
    validated = json.loads((ART/'RESULTS_VALIDATION.json').read_text())
    imported = json.loads((ART/'IMPORT_FULL.json').read_text())
    allocation = json.loads((ART/'FINAL_ALLOCATION.json').read_text())
    require(validated['status'] == 'passed' and validated['png_visual_qa_confirmed']
        and allocation['status'] == 'closed_gpu_stopped_archive_verified'
        and allocation['closed_cumulative_conservative_planning_usd'] <= 70.,
        'Complete validation and stop the allocation before cleanup')
    for name, sha in imported['imported_raw_sha256'].items():
        path = ART/'run'/name
        require(digest(path) == sha, 'Saved raw archive changed')
        pushed_bytes(results_commit, path)
    for name, sha in validated['files'].items():
        path = ART/name
        require(digest(path) == sha, 'Validated export changed')
        pushed_bytes(results_commit, path)
    for path in (ART/'RESULTS_VALIDATION.json', Path('README.md')):
        pushed_bytes(results_commit, path)

    private = Path(config['output'])
    require(digest(private/'results.tar.gz') == allocation['archive_sha256'],
            'Preserve the complete local archive before removing resources')
    profile = json.loads((ART/'ALLOCATED_PROFILE.json').read_text())
    vm, zone = profile['vm'], profile['zone']
    image_name = 'voc-adv-env-20261112'
    require(vm.startswith('voc-adv-') and vm == allocation['vm']
        and zone == allocation['zone'], 'Not this study allocation')
    cloud = Cloud(config)
    before = cloud.read(['compute', 'instances', 'describe', vm, '--zone='+zone])
    original = json.loads((private/'fleet_before.json').read_text())
    disk_before = cloud.read(['compute', 'disks', 'describe', vm, '--zone='+zone])
    image = cloud.read(['compute', 'images', 'describe', image_name])
    source = json.loads((private/'source_disk_before.json').read_text())
    evidence = {}

    def record(name, value):
        path = private/('cleanup_'+name+'.json')
        write(path, value)
        evidence[path.name] = digest(path)

    record('vm_before', before)
    record('disk_before', disk_before)
    record('image_before', image)
    require(before['status'] == 'TERMINATED'
        and before['lastStopTimestamp'] == allocation['provider_stop_utc']
        and before['labels'].get('voc-study') == 'advantage-voc-20261112'
        and len(before['disks']) == 1 and before['disks'][0]['boot']
        and before['disks'][0]['autoDelete']
        and before['disks'][0]['source'] == disk_before['selfLink']
        and disk_before['sourceImage'] == image['selfLink']
        and image['sourceDisk'] == source['selfLink']
        and all(before['id'] != r['id'] for r in original),
        'Temporary resource provenance failed; preserve everything')

    def original_resources(fleet, disks):
        for old in original:
            matches = [v for v in fleet if v['id'] == old['id']]
            require(len(matches) == 1, 'An original VM disappeared')
            now = matches[0]
            require(old['status'] == now['status'] == 'TERMINATED'
                and old.get('lastStartTimestamp') == now.get('lastStartTimestamp')
                and [d['source'] for d in old['disks']] == [d['source'] for d in now['disks']],
                'An original VM was restarted or changed')
            for disk in old['disks']:
                matches = [d for d in disks if d['selfLink'] == disk['source']]
                require(len(matches) == 1 and matches[0]['sizeGb'] == '100'
                    and matches[0].get('users') == [old['selfLink']],
                    'An original disk changed')
                if matches[0]['selfLink'] == source['selfLink']:
                    require(matches[0]['id'] == source['id'], 'Original source disk identity changed')

    fleet = cloud.read(['compute', 'instances', 'list'])
    disks = cloud.read(['compute', 'disks', 'list'])
    original_resources(fleet, disks)
    require(all(v['status'] == 'TERMINATED' for v in fleet), 'A paid instance is still running')
    require(not cloud.read(['compute', 'operations', 'list', '--filter=status!=DONE']),
            'Wait for provider operations before cleanup')
    result = cloud.command(['compute', 'instances', 'delete', vm, '--zone='+zone],
                           private/'cleanup-delete-vm')
    require(result.returncode == 0, 'Temporary VM deletion failed')
    fleet = cloud.read(['compute', 'instances', 'list'])
    require(not any(v['id'] == before['id'] or v['name'] == vm for v in fleet),
            'Temporary VM remains')
    disks = cloud.read(['compute', 'disks', 'list'])
    require(not any(d['id'] == disk_before['id'] or d['selfLink'] == disk_before['selfLink']
        for d in disks), 'Auto-deleted temporary boot disk remains; reconcile before continuing')
    result = cloud.command(['compute', 'images', 'delete', image_name],
                           private/'cleanup-delete-image')
    require(result.returncode == 0, 'Temporary image deletion failed')
    images = cloud.read(['compute', 'images', 'list'])
    require(not any(v['id'] == image['id'] or v['name'] == image_name for v in images),
            'Temporary image remains')
    pending = cloud.read(['compute', 'operations', 'list', '--filter=status!=DONE'])
    addresses = cloud.read(['compute', 'addresses', 'list'])
    routers = cloud.read(['compute', 'routers', 'list'])
    original_resources(fleet, disks)
    require(not pending and all(v['status'] == 'TERMINATED' for v in fleet)
        and not any('voc-adv' in v['name'] for v in addresses+routers),
        'Reconcile remaining provider resources')
    for name, value in [('fleet_after', fleet), ('disks_after', disks), ('images_after', images),
        ('pending_after', pending), ('addresses_after', addresses), ('routers_after', routers)]:
        record(name, value)
    report = dict(status='temporary_resources_deleted_originals_preserved',
        verified_at_utc=utcnow(), results_pushed_commit=results_commit,
        deleted_vm=vm, deleted_zone=zone, auto_deleted_boot_disk=vm,
        deleted_environment_image=image_name,
        remaining_instances=[dict(name=v['name'], zone=v['zone'].split('/')[-1], status=v['status']) for v in fleet],
        remaining_disks=[dict(name=v['name'], zone=v['zone'].split('/')[-1], size_gb=int(v['sizeGb'])) for v in disks],
        original_instances_restarted=False, original_disks_preserved=True,
        retained_disks_have_storage_charges=True, running_instances=0,
        pending_operations=0, pilot_network_residue=False, new_stage_started=False,
        closed_cumulative_conservative_planning_usd=allocation['closed_cumulative_conservative_planning_usd'],
        invoice_claim=False, archive_sha256=allocation['archive_sha256'],
        private_provider_evidence_sha256=evidence)
    write(ART/'CLEANUP_VERIFIED.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--results-commit', required=True)
    args = parser.parse_args()
    report = cleanup(json.loads(Path(args.config).read_text()), args.results_commit)
    print(json.dumps({k: report[k] for k in ('status', 'running_instances',
        'closed_cumulative_conservative_planning_usd')}))
