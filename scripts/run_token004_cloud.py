"""Provision one temporary Singapore L4, collect its archive and close its ledger."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import subprocess
import time

from scripts.audit_compare_study import digest
from scripts.build_study_bundle import build
from scripts.dense_stop_design import ENCODER
from scripts.global_gpu_search import Cloud, write, utcnow
from scripts.token004_design import COHORT, STUDY


PRIVATE = Path('outputs/token004-tail-cloud')
LAST = Path('artifacts/frozen-dense-confirm-20261113')
IMAGE = 'voc-tail004-env-20261113'
REGION = 'asia-southeast1'
NAMES = {'development':'voc-tail004-dev-61113','confirmation':'voc-tail004-test-61113'}
RATE = 1.10
PRIOR = 79.53672484357186
LIMIT = PRIOR + 12


def data(path): return json.loads(Path(path).read_text())


def source_paths(phase):
    parent=Path('artifacts/dense-stop-20261113/run/model')
    paths=['pyproject.toml','voc_controller','voc_baseline','scripts',str(COHORT/'manifest.json'),
           str(STUDY/'tail-model.json'),str(STUDY/'PRICE.json'),str(STUDY/'PROTOCOL.md'),
           *[str(parent/name) for name in ('head.json','resource-model.json','mean-gains.json')],
           *[str(ENCODER/name) for name in ('controller.json','adapter_and_head.safetensors','resource-model.json')]]
    for name in (('cal64','dev64') if phase=='development' else ('test512','repeat128')):
        paths.extend([str(COHORT/(name+'.jsonl')),f'configs/token004_{name}.json',f'configs/token004_{name}_data.json'])
    if phase=='confirmation':paths.extend([str(STUDY/'calibration.json'),str(STUDY/'GATE.json')])
    return paths


def budgets(phase):
    if data(LAST/'FINAL_ALLOCATION.json')['closed_cumulative_conservative_planning_usd']!=PRIOR:
        raise ValueError('Previous cumulative cost differs')
    if phase=='development':return PRIOR,PRIOR+3
    if not data(STUDY/'GATE.json')['passed']:raise ValueError('Development phase did not qualify')
    prior=data(STUDY/'development-allocation.json')['cumulative_planning_usd']
    return prior,LIMIT


def run(config,phase):
    cloud=Cloud(config)
    if phase=='flip':
        from scripts.paired_flip_stopping import BANK, PREVIOUS, PRIVATE as private, STUDY as study
        reg=data(BANK/'manifest.json')
        previous=data(PREVIOUS/'CLEANUP.json')
        prior=reg['prior_planning_usd'];stage_cap=prior+reg['incremental_cap_usd']
        if previous['running_instances'] or prior!=previous['cumulative_planning_usd'] or stage_cap>reg['cumulative_authorized_usd']:
            raise ValueError('Paired-flip budget does not reconcile')
        vm,image_name,tag='voc-paired-flip-61113','voc-paired-flip-env-20261113','paired-flip-20261113'
        paths=['pyproject.toml','scripts','voc_baseline','voc_controller',str(BANK),str(study/'PROTOCOL.md'),
               str(study/'heads.json'),str(PREVIOUS/'heads.json'),'examples/cohorts/frozen-dense-confirm-20261113/timing8.jsonl']
    elif phase=='sequential':
        from scripts.sequential_stopping import BANK, STUDY as study, PRIVATE as private
        reg=data(BANK/'manifest.json')
        previous=data(Path('artifacts/quality-speed-20261113/CLEANUP.json'))
        prior=reg['prior_planning_usd'];stage_cap=prior+reg['incremental_cap_usd']
        if previous['running_instances'] or prior!=previous['cumulative_planning_usd'] or stage_cap>reg['cumulative_authorized_usd']:
            raise ValueError('Sequential stopping budget does not reconcile')
        vm,image_name,tag='voc-seq-stop-61113','voc-seq-stop-env-20261113','seq-stop-20261113'
        paths=['pyproject.toml','scripts','voc_baseline','voc_controller',str(BANK),str(study/'PROTOCOL.md'),
               'examples/cohorts/frozen-dense-confirm-20261113/timing8.jsonl']
    elif phase in ('quality-speed','stable-speed'):
        from scripts.quality_speed_design import BANK, MODEL, PRIVATE as speed_dir, STUDY as speed_study
        reg=data(BANK/'manifest.json');prior=reg['budget_start'];stage_cap=prior+reg['budget_incremental_cap']
        previous=data(STUDY/'CLEANUP.json')
        if previous['running_instances'] or previous['cumulative_planning_usd']!=prior or stage_cap>reg['cumulative_cap']:
            raise ValueError('Changed remaining budget or prior cloud cleanup')
        study,private=speed_study,speed_dir
        vm,image_name,tag='voc-quality-speed-61113','voc-quality-speed-env-20261113','quality-speed-20261113'
        paths=['pyproject.toml','scripts','voc_baseline','voc_controller',str(BANK),str(MODEL),str(study/'PROTOCOL.md'),
               'examples/cohorts/frozen-dense-confirm-20261113/timing8.jsonl']
        if phase=='stable-speed':
            parent=data(study/'quality-speed-allocation.json')
            if not parent['archive_verified'] or parent['status']!='stopped' or parent['prior_planning_usd']!=prior:
                raise ValueError('First allocation must be reconciled')
            prior=parent['cumulative_planning_usd'];vm='voc-quality-stable-61113'
            paths.append(str(study/'STABLE_PROTOCOL.md'))
    else:
        prior,stage_cap=budgets(phase);study,private=STUDY,PRIVATE
        vm,image_name,tag=NAMES[phase],IMAGE,'token004-20261113'
        paths=source_paths(phase)
    root=private/phase;pub=study/(phase+'-allocation.json')
    if (root/'request.json').exists():raise ValueError('An allocation request was already recorded; reconcile before retrying')
    root.mkdir(parents=True,exist_ok=True)
    price=data(STUDY/'PRICE.json')
    if (price['region']!=REGION or price['machine_type']!='g2-standard-4' or price['gpu_cpu_memory_usd_per_hour']>RATE
            or price['gpu_count']!=1 or price['gpu_type']!='nvidia-l4'):
        raise ValueError('Unrecognized or unbudgeted machine rate')
    if not data(LAST/'CLEANUP_VERIFIED.json')['original_disks_preserved']:raise ValueError('Missing prior resource inventory')
    fleet=cloud.read(['compute','instances','list']); write(root/'fleet-before.json',fleet)
    if any(v['status']!='TERMINATED' for v in fleet) or cloud.read(['compute','operations','list','--filter=status!=DONE']):
        raise ValueError('Active resource or unresolved provider operation')
    before=None; archive_ok=False; error=None
    if any(v['name']==vm for v in fleet):raise ValueError('Name already present; reconcile existing VM')
    source=build(root/'source.tar.gz',root/'source.json',paths)
    images=cloud.read(['compute','images','list','--filter=name='+image_name]); disk=cloud.read(['compute','disks','describe','voc-pilot-search-001','--zone=us-east4-a'])
    if not images:
        result=cloud.command(['compute','images','create',image_name,'--source-disk=voc-pilot-search-001','--source-disk-zone=us-east4-a',
                             '--storage-location=us','--labels=voc-study='+tag],root/'image-create')
        if result.returncode:raise RuntimeError('Image creation failed; inspect private provider log')
    image=cloud.read(['compute','images','describe',image_name]);write(root/'image.json',image)
    if image['status']!='READY' or image['sourceDisk']!=disk['selfLink'] or image['labels'].get('voc-study')!=tag:
        raise ValueError('Wrong or incomplete environment image')
    # Reserve disk, transfer and termination time even if the host disconnects.
    seconds=math.floor((stage_cap-prior-.50)/RATE*3600)-180
    # The diagnostic has 24 measured batches; the earlier studies require at least 88.
    minimum_seconds=1800 if phase=='stable-speed' else 5000
    if seconds<minimum_seconds:raise ValueError('Insufficient allocated time for this phase')
    write(root/'request.json',dict(vm=vm,phase=phase,utc=utcnow(),duration_s=seconds,cap_usd=stage_cap,source=source['source_commit']))
    try:
        result=cloud.command(['compute','instances','bulk','create','--predefined-names='+vm,'--region='+REGION,'--count=1','--min-count=1',
            '--machine-type=g2-standard-4','--image='+image_name,'--image-project='+cloud.project,'--boot-disk-size=100GB','--boot-disk-type=pd-balanced',
            '--no-address','--network=default','--no-service-account','--no-scopes','--tags=voc-pilot','--labels=voc-study='+tag,
            '--maintenance-policy=TERMINATE','--no-restart-on-failure','--provisioning-model=STANDARD','--max-run-duration='+str(seconds)+'s',
            '--instance-termination-action=STOP','--format=json'],root/'create')
        found=[v for v in cloud.read(['compute','instances','list']) if v['name']==vm]
        if len(found)!=1: raise RuntimeError('No verified L4 allocation; check provider status')
        before=found[0];write(root/'before.json',before);zone=before['zone'].split('/')[-1]
        sched=before['scheduling']; accel=before['guestAccelerators']
        if (result.returncode or before['status']!='RUNNING' or before['labels'].get('voc-study')!=tag
            or not before['machineType'].endswith('/g2-standard-4') or len(accel)!=1 or accel[0]['acceleratorCount']!=1
            or not accel[0]['acceleratorType'].endswith('/nvidia-l4') or sched['instanceTerminationAction']!='STOP'
            or int(sched['maxRunDuration']['seconds'])!=seconds):raise RuntimeError('Protected L4 allocation differs')
        start=datetime.fromisoformat(before['lastStartTimestamp']).timestamp(); deadline=int(start)+seconds
        remote='/opt/voc-pilot/token004-'+phase
        write(root/'allocation.json',dict(vm=vm,zone=zone,source_commit=source['source_commit'],provider_deadline_epoch=deadline,
             price=price,phase=phase,prior_planning_usd=prior,stage_cap_usd=stage_cap,incremental_total_limit_usd=12))
        for attempt in range(20):
            try:cloud.ssh(vm,zone,'true',root/'connect');break
            except RuntimeError:
                if attempt==19:raise
                time.sleep(5)
        cloud.scp(str((root/'source.tar.gz').resolve()),vm+':~/token004-source.tar.gz',zone,root/'transfer')
        cmd=('sudo mkdir '+remote+' && sudo tar -xzf ~/token004-source.tar.gz -C '+remote+
             ' && sudo systemd-run --unit=voc-token004-main --collect --setenv=VOC_BATCH_WORKSPACE='+remote+
             ' --setenv=VOC_PHASE='+phase+' --setenv=VOC_DEADLINE_EPOCH='+str(deadline-420)+' /bin/bash '+remote+'/scripts/gcp_token004_vm.sh')
        cloud.ssh(vm,zone,cmd,root/'launch');write(root/'launched.json',dict(utc=utcnow(),vm=vm,zone=zone))
        archive_path='/var/tmp/voc-token004-results.tar.gz'
        while time.time()<deadline-80:
            check='if test -f /var/tmp/voc-token004-results.sha256; then cat /var/tmp/voc-token004-results.sha256; else sudo cat '+remote+'/outputs/token004-study/progress.json 2>/dev/null || true; fi'
            try: status=cloud.ssh(vm,zone,check,root/'status').decode().strip()
            except RuntimeError:
                # Never launch again on loss of transport.
                time.sleep(15);continue
            if status.endswith(archive_path):
                cloud.scp(vm+':'+archive_path,str((root/'results.tar.gz').resolve()),zone,root/'fetch')
                if digest(root/'results.tar.gz')!=status.split()[0]:raise RuntimeError('Transferred archive checksum differs')
                archive_ok=True;break
            if status: print(status,flush=True)
            time.sleep(20)
        if not archive_ok:raise RuntimeError('Archive not recovered before provider deadline')
    except BaseException as exc:
        error=str(exc) or type(exc).__name__
    finally:
        # A named request may have succeeded even when its transport failed.
        fleet=cloud.read(['compute','instances','list']); matches=[v for v in fleet if v['name']==vm]
        if len(matches)>1:raise ValueError('Ambiguous allocation identity')
        if matches:
            current=matches[0];zone=current['zone'].split('/')[-1]
            if current['labels'].get('voc-study')!=tag:raise ValueError('Unrelated allocation identity')
            if before is None:before=current;write(root/'before.json',before)
            if current['status']!='TERMINATED':
                stopped=cloud.command(['compute','instances','stop',vm,'--zone='+zone],root/'stop')
                if stopped.returncode: raise RuntimeError('Stop unconfirmed; reconcile the provider deadline')
            after=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(root/'after.json',after)
            if after['status']!='TERMINATED' or after['id']!=before['id']:raise RuntimeError('Unconfirmed shutdown')
            elapsed=math.ceil((datetime.fromisoformat(after['lastStopTimestamp'])-datetime.fromisoformat(before['lastStartTimestamp'])).total_seconds())
            total=prior+.50+elapsed*RATE/3600
            write(pub,dict(phase=phase,status='stopped',archive_verified=archive_ok,vm=vm,zone=zone,allocated_seconds=elapsed,
                 source_commit=source['source_commit'],bundle_sha256=source['archive_sha256'],archive_sha256=digest(root/'results.tar.gz') if archive_ok else None,
                 started=before['lastStartTimestamp'],stopped=after['lastStopTimestamp'],before_sha256=digest(root/'before.json'),after_sha256=digest(root/'after.json'),
                 prior_planning_usd=prior,incremental_usd=total-prior,cumulative_planning_usd=total,phase_ceiling_usd=stage_cap,
                 new_allowance_usd=12,within_cap=total<=stage_cap,error=error))
            if total>stage_cap:raise RuntimeError('Provider duration exceeded the planning cap')
        elif cloud.read(['compute','operations','list','--filter=status!=DONE']):
            raise RuntimeError('Provider request is unresolved; do not replay it')
    if error:raise RuntimeError(error)
    return data(pub)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=(*NAMES,'quality-speed','stable-speed','sequential','flip'));parser.add_argument('--config',required=True)
    args=parser.parse_args();print(json.dumps(run(data(args.config),args.phase)),flush=True)
