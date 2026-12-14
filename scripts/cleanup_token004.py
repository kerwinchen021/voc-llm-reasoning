"""Retire only the verified stopped allocations from the registered token-0.04 run."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from scripts.audit_compare_study import digest, require
from scripts.global_gpu_search import Cloud, utcnow, write
from scripts.run_token004_cloud import IMAGE, NAMES, PRIVATE, STUDY, data


def originals(fleet, disks, previous):
    for old in previous:
        matches=[v for v in fleet if v['id']==old['id'] and v['selfLink']==old['selfLink']]
        require(len(matches)==1,'Original instance identity missing')
        current=matches[0]
        require(current['status']==old['status']=='TERMINATED' and current.get('lastStartTimestamp')==old.get('lastStartTimestamp')
                and [d['source'] for d in current['disks']]==[d['source'] for d in old['disks']],
                'Original instance or attached disks changed')
        for d in old['disks']:
            found=[x for x in disks if x['selfLink']==d['source'] and x['sizeGb']=='100' and x.get('users')==[old['selfLink']]]
            require(len(found)==1,'Original disk is missing or detached')


def cleanup(config, commit, study_kind='token004'):
    branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
    require(branch=='panfeng-jiang' and remote==commit,'Results must be on the user branch')
    if study_kind=='flip':
        from scripts.paired_flip_stopping import PRIVATE as private_base, STUDY as study
        first='flip';stages=[first];names={first:'voc-paired-flip-61113'}
        image_name='voc-paired-flip-env-20261113';tag='paired-flip-20261113'
    elif study_kind=='sequential':
        from scripts.sequential_stopping import PRIVATE as private_base, STUDY as study
        first='sequential';stages=[first];names={first:'voc-seq-stop-61113'}
        image_name='voc-seq-stop-env-20261113';tag='seq-stop-20261113'
    elif study_kind=='quality-speed':
        from scripts.quality_speed_design import PRIVATE as private_base, STUDY as study
        stages=['quality-speed'];names={'quality-speed':'voc-quality-speed-61113'}
        first='quality-speed';image_name='voc-quality-speed-env-20261113';tag='quality-speed-20261113'
        if (private_base/'stable-speed/request.json').exists():
            stages.append('stable-speed');names['stable-speed']='voc-quality-stable-61113'
    elif study_kind=='token004':
        private_base,study,first,names,image_name,tag=PRIVATE,STUDY,'development',NAMES,IMAGE,'token004-20261113'
        stages=['development']
        if data(study/'GATE.json')['passed']:
            stages.append('confirmation')
        else:
            require(not (private_base/'confirmation/request.json').exists(),'Unresolved formal request')
    else:
        raise ValueError('Unregistered resource set')
    previous=data(private_base/first/'fleet-before.json')
    require({v['name'] for v in previous}=={'voc-pilot-001','voc-pilot-search-001'},'Original instance set changed')
    allocations={}
    def saved(p):
        raw=subprocess.check_output(['git','show',commit+':'+p.as_posix()])
        require(hashlib.sha256(raw).hexdigest()==digest(p),'Pushed backup differs from '+p.name)
    for p in [*sorted(study.rglob('*')),Path('README.md')]:
        if p.is_file() and p.name!='CLEANUP.json':
            saved(p)
    for stage in stages:
        a=data(study/(stage+'-allocation.json'))
        audit=data(study/stage/'AUDIT.json')
        require(audit['status']=='passed' and a['status']=='stopped' and a['archive_verified']
                and a['archive_sha256']==audit['archive_sha256']==digest(study/stage/'results.tar.gz')
                and a['vm']==names[stage] and a['zone'].startswith('asia-southeast1-'),'Allocation or backup mismatch')
        require(subprocess.run(['git','merge-base','--is-ancestor',a['source_commit'],commit],capture_output=True).returncode==0,
                'Executed source commit not in backup')
        allocations[stage]=a
    cloud=Cloud(config)
    private=private_base/'cleanup'
    private.mkdir(exist_ok=True)
    image_record=data(private_base/first/'image.json')
    image=cloud.read(['compute','images','list','--filter=name='+image_name])
    source_disk=cloud.read(['compute','disks','describe','voc-pilot-search-001','--zone=us-east4-a'])
    if image:
        require(len(image)==1 and image[0]['id']==image_record['id'] and image[0]['labels'].get('voc-study')==tag
                and image[0]['sourceDiskId']==source_disk['id'] and image[0]['sourceDisk']==source_disk['selfLink'],
                'Image is not the registered temporary copy')
    fleet=cloud.read(['compute','instances','list'])
    disks=cloud.read(['compute','disks','list'])
    originals(fleet,disks,previous)
    require(all(v['status']=='TERMINATED' for v in fleet) and not cloud.read(['compute','operations','list','--filter=status!=DONE']),
            'Live instance or pending provider operation')
    deleted=[]
    for stage,a in allocations.items():
        before=data(private_base/stage/'before.json')
        vm=a['vm']
        target=[v for v in fleet if v['name']==vm]
        d=[x for x in disks if x['name']==vm]
        if target:
            require(len(target)==len(d)==1 and target[0]['id']==before['id'] and target[0]['zone']==before['zone']
                    and target[0]['lastStopTimestamp']==a['stopped'] and target[0]['labels'].get('voc-study')==tag
                    and len(target[0]['disks'])==1 and target[0]['disks'][0]['autoDelete'] and target[0]['disks'][0]['boot']
                    and target[0]['disks'][0]['source']==d[0]['selfLink'] and d[0]['sizeGb']=='100' and d[0]['users']==[target[0]['selfLink']]
                    and d[0]['sourceImageId']==image_record['id'] and d[0]['sourceImage']==image_record['selfLink'],
                    'Unexpected VM, disk or attachment')
            write(private/(stage+'-verified.json'),dict(vm_id=before['id'],disk_id=d[0]['id'],disk_link=d[0]['selfLink']))
            result=cloud.command(['compute','instances','delete',vm,'--zone='+a['zone']],private/(stage+'-delete'))
            require(result.returncode==0,'Deletion not confirmed; verify the same named resource before retry')
        else:
            require((private/(stage+'-verified.json')).is_file() and not d,'Unverified missing VM or remaining disk')
        deleted.append(vm)
    fleet=cloud.read(['compute','instances','list'])
    disks=cloud.read(['compute','disks','list'])
    require(not any(v['name'] in deleted for v in fleet+disks),'A temporary VM or boot disk remains')
    originals(fleet,disks,previous)
    if image:
        write(private/'image-verified.json',dict(id=image_record['id'],name=image_name))
        removal=cloud.command(['compute','images','delete',image_name],private/'image-delete')
        require(removal.returncode==0,'Temporary image deletion not confirmed')
    else:
        require((private/'image-verified.json').is_file(),'Unverified missing image')
    require(not cloud.read(['compute','images','list','--filter=name='+image_name])
            and not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Temporary image or operation remains')
    report=dict(status='temporary_resources_removed',verified_at_utc=utcnow(),results_commit=commit,
                deleted_instances_and_boot_disks=deleted,deleted_image=image_name,originals_preserved=True,
                remaining_instances=[dict(name=v['name'],status=v['status']) for v in fleet],
                remaining_disks=[dict(name=d['name'],size_gb=int(d['sizeGb'])) for d in disks],
                running_instances=sum(v['status']!='TERMINATED' for v in fleet),
                cumulative_planning_usd=allocations[stages[-1]]['cumulative_planning_usd'],invoice_claim=False)
    write(study/'CLEANUP.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--results-commit',required=True)
    parser.add_argument('--study',choices=('token004','quality-speed','sequential','flip'),default='token004')
    a=parser.parse_args()
    print(json.dumps(cleanup(data(a.config),a.results_commit,a.study),indent=2))
