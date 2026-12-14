"""Remove this run's stopped temporary L4 resources after immutable backups."""
from pathlib import Path
import argparse,hashlib,json,subprocess
from scripts.audit_compare_study import digest,require
from scripts.global_gpu_search import Cloud,utcnow,write

FIRST=Path('artifacts/dense-stop-20261113')
SECOND=Path('artifacts/paired-repair-20261113')
RECOVERY=Path('artifacts/repair-long-rescue-20261113')
FROZEN=Path('artifacts/frozen-dense-confirm-20261113')
VM='voc-dense-stop-61113-000';ZONE='asia-southeast1-c';IMAGE='voc-dense-stop-env-20261113'


def cleanup(config,results_commit):
    require(subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='panfeng-jiang','Wrong user branch')
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
    require(remote==results_commit,'Results must be pushed before cleanup')
    require(subprocess.check_output(['git','rev-parse','--show-object-format'],text=True).strip()=='sha1','Unsupported Git object hash')
    tree={}
    for row in subprocess.check_output(['git','ls-tree','-r',results_commit],text=True).splitlines():
        meta,path=row.split('\t',1);tree[path]=meta.split()[2]
    def saved(path):
        data=path.read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        require(tree.get(path.as_posix())==blob,'Exact artifact not backed up on pushed branch: '+str(path))
    stages=[FIRST,SECOND]
    if (RECOVERY/'RESUME_REQUESTED.json').exists():
        require((RECOVERY/'FINAL_ALLOCATION.json').exists(),'The recovery allocation is still unresolved')
        stages.append(RECOVERY)
    if (FROZEN/'RESUME_REQUESTED.json').exists():
        require(RECOVERY in stages and (FROZEN/'FINAL_ALLOCATION.json').exists(),
            'The frozen confirmation allocation is still unresolved')
        stages.append(FROZEN)
    for folder in stages:
        imported=json.loads((folder/'IMPORT_FULL.json').read_text())
        for name,sha in imported['imported_raw_sha256'].items():
            p=folder/'run'/name;require(digest(p)==sha,'Raw evidence changed');saved(p)
        for p in folder.rglob('*'):
            if p.is_file():saved(p)
        integrity=json.loads((folder/'SOURCE_INTEGRITY.json').read_text());require(integrity['status']=='passed','Executed source archive not verified')
        source=(folder/'EXECUTED_SOURCE_COMMIT').read_text().strip()
        require(subprocess.run(['git','merge-base','--is-ancestor',source,results_commit],capture_output=True).returncode==0,
            'The pushed branch must preserve every executed source commit')
    saved(Path('README.md'))
    allocations=[json.loads((p/'FINAL_ALLOCATION.json').read_text()) for p in stages];last=allocations[-1]
    require(all(a['status']=='closed_gpu_stopped' and a['closed_cumulative_conservative_planning_usd']<=80. for a in allocations),'Allocation still unresolved')
    for previous,current in zip(allocations,allocations[1:]):
        require(current['prior_closed_conservative_planning_usd']==previous['closed_cumulative_conservative_planning_usd'],
            'Carried allocation ledger has a gap or reset')
    require(json.loads((FIRST/'AUDIT.json').read_text())['status']=='passed'
        and json.loads((FIRST/'EXPORT_VALIDATION.json').read_text())['png_visual_qa_confirmed'],'First result validation missing')
    for folder in stages[1:]:
        if folder==FROZEN:
            complete=json.loads((folder/'run/completed.json').read_text())
            require(complete['status']=='complete' and complete['no_new_training'] and complete['no_new_calibration'],
                'Frozen serving confirmation is incomplete')
            require(json.loads((folder/'AUDIT.json').read_text())['status']=='passed'
                and json.loads((folder/'EXPORT_VALIDATION.json').read_text())['png_visual_qa_confirmed'],
                'Frozen policy replay, grading or figure audit is missing')
            require(json.loads((folder/'MODEL_BACKUP_VERIFIED.json').read_text())['status']=='passed',
                'Frozen models and choices are not backed up')
            continue
        require(json.loads((folder/'TRAINING_AUDIT.json').read_text())['status']=='passed','Training weights not verified')
        labels=json.loads((folder/'LONG_LABEL_AUDIT.json').read_text());require(labels['status']=='passed','Long-action outcomes not re-graded')
        terminal=folder/'run/completed.json'
        if terminal.exists():
            completed=json.loads(terminal.read_text())
            if completed.get('fresh_questions',0):
                require(json.loads((folder/'AUDIT.json').read_text())['status']=='passed'
                    and json.loads((folder/'EXPORT_VALIDATION.json').read_text())['png_visual_qa_confirmed'],'New serving measurements/figures not audited')
        else:
            require(int((folder/'run/exit_code.txt').read_text())!=0 and not (folder/'run/test').exists()
                and json.loads((folder/'run/augment-long-phase.json').read_text())['exit_code']==124,
                'Unreconciled failed or partial serving pipeline')
    if RECOVERY in stages:
        require(json.loads((RECOVERY/'LONG_LABEL_AUDIT.json').read_text())['collection_complete'],'Recovered bank is incomplete')
    original_root=Path('outputs/dense-stop-cloud/run-20261113');private=Path(config['output'])
    private_roots={FIRST:original_root,SECOND:Path('outputs/paired-repair-cloud/run-20261113'),
        RECOVERY:Path('outputs/repair-long-rescue-cloud/run-20261113'),
        FROZEN:Path('outputs/frozen-dense-confirm-cloud/run-20261113')}
    require(private.resolve()==private_roots[stages[-1]].resolve(),'Use the final interval configuration for cleanup')
    for folder,allocation in zip(stages,allocations):
        root=private_roots[folder]
        require(digest(root/'results.tar.gz')==allocation['archive_sha256'],'Local full archive missing or changed')
    fleet_before=json.loads((original_root/'fleet_before.json').read_text());source=json.loads((original_root/'source_disk_before.json').read_text())
    expected_image=json.loads((original_root/'source_image.json').read_text())
    require({v['name'] for v in fleet_before}=={'voc-pilot-001','voc-pilot-search-001'},'Unexpected originals; preserve all resources')
    cloud=Cloud(config);evidence={}
    def record(name,value):
        p=private/('cleanup_'+name+'.json');write(p,value);evidence[p.name]=digest(p)
    before=cloud.read(['compute','instances','describe',VM,'--zone='+ZONE])
    disk=cloud.read(['compute','disks','describe',VM,'--zone='+ZONE])
    image=cloud.read(['compute','images','describe',IMAGE])
    record('vm_before',before);record('disk_before',disk);record('image_before',image)
    require(before['status']=='TERMINATED' and before['lastStopTimestamp']==last['stop_at_utc']
        and before['labels'].get('voc-study')=='dense-stop-20261113'
        and len(before['disks'])==1 and before['disks'][0]['boot'] and before['disks'][0]['autoDelete']
        and before['disks'][0]['source']==disk['selfLink'] and disk['sizeGb']=='100'
        and disk['sourceImage']==image['selfLink'] and image['id']==expected_image['id']
        and image['sourceDisk']==source['selfLink'] and all(v['id']!=before['id'] for v in fleet_before),
        'Only the new temporary VM/disk/image may be removed')
    def originals(fleet,disks):
        for old in fleet_before:
            found=[v for v in fleet if v['id']==old['id']];require(len(found)==1,'An original VM disappeared')
            now=found[0]
            require(old['status']==now['status']=='TERMINATED' and old.get('lastStartTimestamp')==now.get('lastStartTimestamp')
                and [d['source'] for d in old['disks']]==[d['source'] for d in now['disks']],'Original VM restarted or changed')
            for attached in old['disks']:
                matches=[d for d in disks if d['selfLink']==attached['source']]
                require(len(matches)==1 and matches[0]['sizeGb']=='100' and matches[0].get('users')==[old['selfLink']],'An original disk changed')
                if attached['source']==source['selfLink']:require(matches[0]['id']==source['id'],'Original source disk identity changed')
    fleet=cloud.read(['compute','instances','list']);disks=cloud.read(['compute','disks','list']);originals(fleet,disks)
    require(all(v['status']=='TERMINATED' for v in fleet),'A paid VM is still running')
    require(not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Provider operation still pending')
    r=cloud.command(['compute','instances','delete',VM,'--zone='+ZONE],private/'cleanup-delete-vm')
    require(r.returncode==0,'Temporary VM deletion failed')
    fleet=cloud.read(['compute','instances','list']);disks=cloud.read(['compute','disks','list'])
    require(not any(v['id']==before['id'] or v['name']==VM for v in fleet),'Temporary VM remains')
    require(not any(d['id']==disk['id'] or d['selfLink']==disk['selfLink'] for d in disks),'Temporary auto-delete disk remains')
    r=cloud.command(['compute','images','delete',IMAGE],private/'cleanup-delete-image')
    require(r.returncode==0,'Temporary image deletion failed')
    images=cloud.read(['compute','images','list']);require(not any(v['id']==image['id'] or v['name']==IMAGE for v in images),'Temporary image remains')
    pending=cloud.read(['compute','operations','list','--filter=status!=DONE']);originals(fleet,disks)
    require(not pending and all(v['status']=='TERMINATED' for v in fleet),'Provider state unresolved')
    for name,value in [('fleet_after',fleet),('disks_after',disks),('images_after',images),('pending_after',pending)]:record(name,value)
    report=dict(status='temporary_resources_deleted_originals_preserved',verified_at_utc=utcnow(),
        results_pushed_commit=results_commit,deleted_vm=VM,deleted_zone=ZONE,auto_deleted_boot_disk=VM,deleted_environment_image=IMAGE,
        remaining_instances=[dict(name=v['name'],zone=v['zone'].split('/')[-1],status=v['status']) for v in fleet],
        remaining_disks=[dict(name=d['name'],zone=d['zone'].split('/')[-1],size_gb=int(d['sizeGb'])) for d in disks],
        original_instances_restarted=False,original_disks_preserved=True,retained_disks_have_storage_charges=True,
        running_instances=0,pending_operations=0,new_stage_started=False,
        closed_cumulative_conservative_planning_usd=last['closed_cumulative_conservative_planning_usd'],invoice_claim=False,
        allocation_intervals=len(stages),archives_sha256=[a['archive_sha256'] for a in allocations],private_provider_evidence_sha256=evidence)
    write(stages[-1]/'CLEANUP_VERIFIED.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--results-commit',required=True);a=p.parse_args()
    r=cleanup(json.loads(Path(a.config).read_text()),a.results_commit);print(json.dumps({k:r[k] for k in ('status','running_instances','closed_cumulative_conservative_planning_usd')}))
