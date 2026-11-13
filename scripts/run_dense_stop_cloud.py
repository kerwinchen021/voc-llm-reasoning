"""One new L4 allocation under USD80; no original instance is modified."""
from datetime import datetime
from pathlib import Path
import argparse,json,math,os,shlex,time
from scripts.audit_compare_study import digest,require
from scripts.build_study_bundle import build
from scripts.dense_stop_design import ART,REGISTRY,PREVIOUS,guard,input_paths
from scripts.global_gpu_profiles import verify
from scripts.global_gpu_search import Cloud,write,utcnow

IMAGE='voc-dense-stop-env-20261113'


def source_paths():
    return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        'docs/DENSE_STOP_STUDY_PROTOCOL.md','tests/test_dense_stop.py',
        str(ART/'AUTHORIZATION.json'),str(ART/'PRICE_SNAPSHOT.json'),str(ART/'REGISTRATION.json'),
        *map(str,input_paths())]


def run(config):
    cloud=Cloud(config);root=Path(config['output'])
    require(not root.exists() and not (ART/'REQUEST_STARTED.json').exists(),'Reconcile existing request; never replay')
    root.mkdir(parents=True)
    closed=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text());cleanup=json.loads((PREVIOUS/'CLEANUP_VERIFIED.json').read_text())
    prior=closed['closed_cumulative_conservative_planning_usd'];budget=guard(prior)
    require(cleanup['status']=='temporary_resources_deleted_originals_preserved' and cleanup['running_instances']==0,'Prior cleanup is unresolved')
    auth=json.loads((ART/'AUTHORIZATION.json').read_text())
    registration=json.loads((ART/'REGISTRATION.json').read_text())
    for path,checksum in registration['file_sha256'].items():
        require(digest(path)==checksum,'Registered runtime, input or prior ledger changed')
    require(auth['authorized_cumulative_planning_ceiling_usd']==80. and abs(auth['prior_closed_conservative_planning_usd']-prior)<1e-9 and not auth['allowance_reset'],'Wrong user authorization')
    snapshot=json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    require(0<=time.time()-datetime.fromisoformat(snapshot['retrieved_at_utc']).timestamp()<=7200,'Recapture stale prices')
    fleet=cloud.read(['compute','instances','list']);write(root/'fleet_before.json',fleet)
    require(all(v['status']=='TERMINATED' for v in fleet),'Another instance is active')
    require(not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Pending provider operation')
    require(not cloud.read(['compute','images','list','--filter=name='+IMAGE]),'Reconcile existing temporary image')
    source=build(root/'source.tar.gz',ART/'SOURCE_BUNDLE.json',paths=source_paths())
    write(ART/'REQUEST_STARTED.json',dict(utc=utcnow(),source_commit=source['source_commit'],prior_planning_usd=prior,allowance_reset=False,replay_allowed=False))
    disk=cloud.read(['compute','disks','describe','voc-pilot-search-001','--zone=us-east4-a']);write(root/'source_disk_before.json',disk)
    require(disk['sizeGb']=='100' and len(disk.get('users',[]))==1,'Unexpected preserved source disk')
    result=cloud.command(['compute','images','create',IMAGE,'--source-disk=voc-pilot-search-001','--source-disk-zone=us-east4-a','--storage-location=us'],root/'image-create')
    require(result.returncode==0,'Environment image preparation failed; no GPU request')
    prepared=cloud.read(['compute','images','describe',IMAGE]);write(root/'source_image.json',prepared)
    require(prepared['status']=='READY' and prepared['sourceDisk']==disk['selfLink'],'Wrong environment image')
    requests=[];allocated=None;failures=0.;error=None;archived=False;price=None
    try:
        for number,region in enumerate(('asia-southeast1','europe-west4')):
            require(all(v['status']=='TERMINATED' for v in cloud.read(['compute','instances','list'])),
                'Another instance appeared; do not make a second allocation')
            require(not cloud.read(['compute','operations','list','--filter=status!=DONE']),
                'Pending provider operation before capacity request')
            price=verify(snapshot,region,'g2-standard-4','nvidia-l4')
            budget=guard(prior,price['conservative_hourly_guard_usd'],failures)
            attempt=root/f'attempt-{number:03d}';attempt.mkdir();vm=f'voc-dense-stop-61113-{number:03d}';requests.append(vm)
            write(attempt/'request_started.json',dict(vm=vm,region=region,utc=utcnow(),budget=budget))
            print(json.dumps(dict(phase='capacity_request',vm=vm,region=region,worst_cumulative_planning_usd=budget['worst_cumulative_planning_usd'])),flush=True)
            began=time.monotonic()
            result=cloud.command(['compute','instances','bulk','create','--predefined-names='+vm,'--region='+region,
                '--count=1','--min-count=1','--machine-type=g2-standard-4','--image='+IMAGE,'--image-project='+cloud.project,
                '--boot-disk-size=100GB','--boot-disk-type=pd-balanced','--no-address','--network=default','--no-service-account','--no-scopes',
                '--tags=voc-pilot','--labels=voc-study=dense-stop-20261113','--maintenance-policy=TERMINATE','--no-restart-on-failure',
                '--provisioning-model=STANDARD','--max-run-duration='+str(budget['provider_seconds_limit'])+'s',
                '--instance-termination-action=STOP','--format=json'],attempt/'create')
            matches=[v for v in cloud.read(['compute','instances','list']) if v['name']==vm]
            if not matches:
                require(not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Reconcile an unresolved request')
                failures+=(time.monotonic()-began)*budget['hourly_guard_usd']/3600
                write(root/'failed_requests.json',dict(planning_reserve_usd=failures));continue
            require(len(matches)==1,'Unexpected multiple allocations');before=matches[0];zone=before['zone'].split('/')[-1]
            allocated=(vm,zone,attempt,before);write(attempt/'instance_before.json',before)
            require(result.returncode==0 and before['status']=='RUNNING'
                and before['machineType'].endswith('/g2-standard-4')
                and before['scheduling']['instanceTerminationAction']=='STOP'
                and before['scheduling']['provisioningModel']=='STANDARD'
                and int(before['scheduling']['maxRunDuration']['seconds'])==budget['provider_seconds_limit']
                and len(before['guestAccelerators'])==1 and before['guestAccelerators'][0]['acceleratorCount']==1
                and before['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4'),'Wrong protected GPU profile')
            start=datetime.fromisoformat(before.get('lastStartTimestamp',before['creationTimestamp'])).timestamp()
            execution=dict(**budget,provider_start_epoch=start,provider_deadline_epoch=int(start)+budget['provider_seconds_limit'],
                guest_deadline_epoch=int(start)+budget['guest_seconds_limit'],source_commit=source['source_commit'],source_archive_sha256=source['archive_sha256'],price=price)
            write(root/'execution-plan.json',execution);write(ART/'ALLOCATED_PROFILE.json',dict(vm=vm,zone=zone,**execution))
            remote='/opt/voc-pilot/dense-stop-61113'
            write(config['control'],dict(vm=vm,zone=zone,remote=remote,parent=str(root.absolute()),supervisor_pid=os.getpid(),
                provider_deadline_epoch=execution['provider_deadline_epoch'],prior_closed_planning_usd=prior,cumulative_ceiling_usd=80.))
            for retry in range(12):
                try:cloud.ssh(vm,zone,'true',attempt/'connect');break
                except RuntimeError:
                    if retry==11:raise
                    time.sleep(5)
            cloud.scp(str((root/'source.tar.gz').absolute()),vm+':~/voc-dense-stop-source.tar.gz',zone,attempt/'source-copy')
            cloud.scp(str((root/'execution-plan.json').absolute()),vm+':~/voc-dense-stop-plan.json',zone,attempt/'plan-copy')
            command=('sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/voc-dense-stop-source.tar.gz -C '+shlex.quote(remote)
                +' && sudo cp ~/voc-dense-stop-plan.json '+shlex.quote(remote+'/EXECUTION_PLAN.json')
                +' && sudo systemd-run --unit=voc-dense-stop-main --collect --setenv=VOC_BATCH_WORKSPACE='+shlex.quote(remote)
                +' --setenv=VOC_DEADLINE_EPOCH='+str(execution['guest_deadline_epoch'])+' /bin/bash '+shlex.quote(remote+'/scripts/gcp_dense_stop_vm.sh'))
            cloud.ssh(vm,zone,command,attempt/'launch');write(attempt/'detached_launch.json',dict(utc=utcnow(),replay_allowed=False))
            transport_errors=0
            while time.time()<execution['provider_deadline_epoch']-120:
                try:
                    status=cloud.ssh(vm,zone,'if test -f /var/tmp/voc-dense-stop-results.sha256; then cat /var/tmp/voc-dense-stop-results.sha256; '
                        'else sudo cat '+shlex.quote(remote+'/outputs/dense-stop/current_phase.json')+' 2>/dev/null || true; '
                        'sudo tail -n 2 '+shlex.quote(remote+'/outputs/dense-stop/collect.log')+' 2>/dev/null || true; fi',attempt/'progress').decode().strip()
                    transport_errors=0
                except RuntimeError:
                    transport_errors+=1
                    print(json.dumps(dict(phase='transport_retry_only',consecutive_errors=transport_errors,job_relaunched=False,deadlines_reset=False)),flush=True)
                    if transport_errors>=3:raise
                    time.sleep(10);continue
                if '/var/tmp/voc-dense-stop-results.tar.gz' in status:checksum=status.split()[0];break
                print(json.dumps(dict(phase='remote_progress',utc=utcnow(),log=status)),flush=True);time.sleep(25)
            else:raise RuntimeError('No archive before protected export window')
            cloud.scp(vm+':/var/tmp/voc-dense-stop-results.tar.gz',str((root/'results.tar.gz').absolute()),zone,attempt/'download')
            require(digest(root/'results.tar.gz')==checksum,'Remote/download archive mismatch');archived=True;break
        require(allocated is not None and archived,'No complete archive; reconcile before any new paid request')
    except BaseException as exc:
        error=str(exc);write(root/'failure.json',dict(error=error,utc=utcnow(),requested_names=requests))
    finally:
        try:
            outstanding=[v for v in cloud.read(['compute','instances','list']) if v['name'] in requests]
            require(len(outstanding)<=1,'Unexpected multiple study instances')
            if allocated is None and outstanding:
                before=outstanding[0];vm=before['name'];zone=before['zone'].split('/')[-1]
                attempt=next(p for p in root.glob('attempt-*') if json.loads((p/'request_started.json').read_text())['vm']==vm)
                allocated=(vm,zone,attempt,before);write(attempt/'instance_before.json',before)
            seconds=0
            if allocated:
                vm,zone,attempt,before=allocated;after=cloud.read(['compute','instances','describe',vm,'--zone='+zone])
                if after['status']!='TERMINATED':
                    cloud.command(['compute','instances','stop',vm,'--zone='+zone],attempt/'stop');after=cloud.read(['compute','instances','describe',vm,'--zone='+zone])
                require(after['status']=='TERMINATED','Study GPU is not confirmed stopped');write(attempt/'instance_after.json',after)
                seconds=math.ceil((datetime.fromisoformat(after['lastStopTimestamp'])-datetime.fromisoformat(before.get('lastStartTimestamp',before['creationTimestamp']))).total_seconds())
            total=prior+.8+failures+seconds*budget['hourly_guard_usd']/3600
            require(total<=80.+1e-9,'Cumulative USD80 ceiling exceeded')
            write(root/'search_accounting.json',dict(prior_planning_usd=prior,current_planning_usd=total,
                storage_network_reserve_usd=.8,failed_request_reserve_usd=failures,allocated_seconds=seconds,
                hourly_guard_usd=budget['hourly_guard_usd'],archive_present=archived,error=error,invoice_claim=False,
                instance_before_sha256=digest(allocated[2]/'instance_before.json') if allocated else None,
                instance_after_sha256=digest(allocated[2]/'instance_after.json') if allocated else None))
        except BaseException as exc:
            write(root/'UNRESOLVED_ALLOCATION.json',dict(error=str(exc),requested_names=requests,utc=utcnow(),provider_deadlines_remain_active=True));raise
    if error:raise RuntimeError(error)
    write(root/'completed.json',dict(source_commit=source['source_commit'],archive_sha256=digest(root/'results.tar.gz'),
        closed_planning_usd=total,provider_gpu_stopped=True,raw_answers_not_inspected=True))
    print('DENSE_STOP_ARCHIVE_READY_GPU_STOPPED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);run(json.loads(Path(p.parse_args().config).read_text()))
