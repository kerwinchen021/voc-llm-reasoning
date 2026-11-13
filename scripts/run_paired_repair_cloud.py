"""Resume at most the original temporary L4 after closing its prior allocation."""
from datetime import datetime
from pathlib import Path
import argparse,json,math,os,shlex,time
from scripts.audit_compare_study import digest,require
from scripts.build_study_bundle import build
from scripts.dense_stop_design import input_paths
from scripts.global_gpu_profiles import verify
from scripts.global_gpu_search import Cloud,write,utcnow
from scripts.paired_repair_design import ART,REGISTRY,PREVIOUS,guard


def resumed_seconds(after,previous_stop):
    require(after['status']=='TERMINATED','Reconcile final stop before accounting')
    start=after.get('lastStartTimestamp')
    if start is None or datetime.fromisoformat(start)<=datetime.fromisoformat(previous_stop):return 0
    elapsed=(datetime.fromisoformat(after['lastStopTimestamp'])-datetime.fromisoformat(start)).total_seconds()
    require(elapsed>=0,'Provider interval ends before it starts');return math.ceil(elapsed)


def source_paths():
    return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        'docs/PAIRED_REPAIR_PREPARATION.md',str(ART/'AUTHORIZATION.json'),str(ART/'PRICE_SNAPSHOT.json'),str(ART/'REGISTRATION.json'),
        str(PREVIOUS/'FINAL_ALLOCATION.json'),str(PREVIOUS/'run/training'),str(PREVIOUS/'run/model'),
        'artifacts/advantage-voc-20261112/run/training/resource-batches.jsonl',*map(str,input_paths())]


def register():
    require(not (ART/'REGISTRATION.json').exists(),'Never overwrite paid registration')
    closed=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text());price=json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    verified=verify(price,closed['zone'].rsplit('-',1)[0],'g2-standard-4','nvidia-l4',closed['zone'])
    budget=guard(closed['closed_cumulative_conservative_planning_usd'],verified['conservative_hourly_guard_usd'])
    write(ART/'AUTHORIZATION.json',dict(authorized_cumulative_planning_ceiling_usd=80.,
        prior_closed_conservative_planning_usd=budget['prior_closed_planning_usd'],allowance_reset=False,
        basis='User requested continued overnight VoC optimization and explicitly raised the cumulative budget toUSD80 on2026-11-13. This further bounded attempt stays within that same cap.',
        original_stage_closed=True,at_most_one_active_study_gpu=True))
    pp=[]
    for root in ('scripts','voc_controller','voc_baseline'):pp+=list(Path(root).rglob('*.py'))
    pp += [Path('docs/PAIRED_REPAIR_PREPARATION.md'),REGISTRY,ART/'AUTHORIZATION.json',ART/'PRICE_SNAPSHOT.json',PREVIOUS/'FINAL_ALLOCATION.json',
        Path('artifacts/advantage-voc-20261112/run/training/resource-batches.jsonl'),*input_paths()]
    pp += [p for folder in (PREVIOUS/'run/training',PREVIOUS/'run/model') for p in folder.rglob('*') if p.is_file()]
    reg=json.loads(REGISTRY.read_text());pp += [Path(p) for p in reg['config_sha256']]+[REGISTRY.parent/p for p in reg['cohort_sha256']]
    r=dict(registered_at_utc=utcnow(),runtime_input_sha256={str(p):digest(p) for p in sorted(set(pp))},budget=budget,
        price=verified,reuse_vm=closed['vm'],reuse_zone=closed['zone'],fitting_or_test_started=False,new_test_outcomes_used=False,
        registration_scope='One protected resume only; no parallel instance, no automatic restart/replay, no budget reset.')
    write(ART/'REGISTRATION.json',r);return r


def run(config):
    cloud=Cloud(config);root=Path(config['output']);require(not root.exists() and not (ART/'RESUME_REQUESTED.json').exists(),'Reconcile original resume; never replay')
    root.mkdir(parents=True);reg=json.loads((ART/'REGISTRATION.json').read_text())
    for p,h in reg['runtime_input_sha256'].items():require(digest(p)==h,'Registered repair implementation/input changed')
    snapshot=json.loads((ART/'PRICE_SNAPSHOT.json').read_text());require(0<=time.time()-datetime.fromisoformat(snapshot['retrieved_at_utc']).timestamp()<=7200,'Recapture stale official prices')
    closed=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text());require(closed['status']=='closed_gpu_stopped','Close original study first')
    vm,zone=reg['reuse_vm'],reg['reuse_zone'];price=verify(snapshot,zone.rsplit('-',1)[0],'g2-standard-4','nvidia-l4',zone)
    budget=guard(closed['closed_cumulative_conservative_planning_usd'],price['conservative_hourly_guard_usd']);require(budget==reg['budget'],'Changed remaining allowance')
    fleet=cloud.read(['compute','instances','list']);write(root/'fleet_before.json',fleet)
    require(all(v['status']=='TERMINATED' for v in fleet) and not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Another allocation or operation is unresolved')
    before=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(root/'stopped_before.json',before)
    require(before['status']=='TERMINATED' and before['lastStopTimestamp']==closed['stop_at_utc']
        and before['machineType'].endswith('/g2-standard-4') and len(before['guestAccelerators'])==1
        and before['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4') and before['guestAccelerators'][0]['acceleratorCount']==1,'Original temporary instance differs')
    source=build(root/'source.tar.gz',ART/'SOURCE_BUNDLE.json',source_paths())
    write(ART/'RESUME_REQUESTED.json',dict(vm=vm,zone=zone,utc=utcnow(),source_commit=source['source_commit'],prior_closed_planning_usd=budget['prior_closed_planning_usd'],allowance_reset=False,replay_allowed=False))
    allocated=None;archived=False;error=None
    try:
        result=cloud.command(['compute','instances','set-scheduling',vm,'--zone='+zone,'--max-run-duration='+str(budget['provider_seconds_limit'])+'s','--instance-termination-action=STOP'],root/'set-protection')
        require(result.returncode==0,'Could not configure provider protection before any start')
        protected=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(root/'protected_before_start.json',protected)
        require(protected['status']=='TERMINATED' and int(protected['scheduling']['maxRunDuration']['seconds'])==budget['provider_seconds_limit']
            and protected['scheduling']['instanceTerminationAction']=='STOP' and not protected['scheduling']['automaticRestart'],'Incorrect provider stop protection')
        result=cloud.command(['compute','instances','start',vm,'--zone='+zone],root/'start')
        allocated=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(root/'instance_before.json',allocated)
        require(result.returncode==0 and allocated['status']=='RUNNING','Original L4 could not be resumed; no automatic alternative or replay')
        require(int(allocated['scheduling']['maxRunDuration']['seconds'])==budget['provider_seconds_limit']
            and allocated['scheduling']['instanceTerminationAction']=='STOP' and not allocated['scheduling']['automaticRestart']
            and allocated['machineType'].endswith('/g2-standard-4') and allocated['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4'),'Resumed protection/profile changed')
        start=datetime.fromisoformat(allocated['lastStartTimestamp']).timestamp()
        require(start>datetime.fromisoformat(closed['stop_at_utc']).timestamp(),'Prior and resumed intervals overlap')
        execution=dict(**budget,provider_start_epoch=start,provider_deadline_epoch=int(start)+budget['provider_seconds_limit'],
            guest_deadline_epoch=int(start)+budget['guest_seconds_limit'],source_commit=source['source_commit'],source_archive_sha256=source['archive_sha256'],price=price)
        write(root/'execution-plan.json',execution);write(ART/'ALLOCATED_PROFILE.json',dict(vm=vm,zone=zone,**execution))
        remote='/opt/voc-pilot/paired-repair-61113';write(config['control'],dict(vm=vm,zone=zone,remote=remote,parent=str(root.absolute()),supervisor_pid=os.getpid(),provider_deadline_epoch=execution['provider_deadline_epoch'],cumulative_ceiling_usd=80.))
        for number in range(12):
            try:cloud.ssh(vm,zone,'true',root/'connect');break
            except RuntimeError:
                if number==11:raise
                time.sleep(5)
        cloud.scp(str((root/'source.tar.gz').absolute()),vm+':~/voc-paired-repair-source.tar.gz',zone,root/'source-copy')
        cloud.scp(str((root/'execution-plan.json').absolute()),vm+':~/voc-paired-repair-plan.json',zone,root/'plan-copy')
        command=('sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/voc-paired-repair-source.tar.gz -C '+shlex.quote(remote)
            +' && sudo cp ~/voc-paired-repair-plan.json '+shlex.quote(remote+'/EXECUTION_PLAN.json')
            +' && sudo systemd-run --unit=voc-paired-repair-main --collect --setenv=VOC_BATCH_WORKSPACE='+shlex.quote(remote)
            +' --setenv=VOC_DEADLINE_EPOCH='+str(execution['guest_deadline_epoch'])+' /bin/bash '+shlex.quote(remote+'/scripts/gcp_paired_repair_vm.sh'))
        cloud.ssh(vm,zone,command,root/'launch');write(root/'detached_launch.json',dict(utc=utcnow(),replay_allowed=False))
        errors=0
        while time.time()<execution['provider_deadline_epoch']-120:
            try:
                state=cloud.ssh(vm,zone,'if test -f /var/tmp/voc-paired-repair-results.sha256; then cat /var/tmp/voc-paired-repair-results.sha256; '
                    'else sudo cat '+shlex.quote(remote+'/outputs/paired-repair/current_phase.json')+' 2>/dev/null || true; fi',root/'progress').decode().strip();errors=0
            except RuntimeError:
                errors+=1;print(json.dumps(dict(phase='transport_retry_only',consecutive_errors=errors,job_relaunched=False,deadlines_reset=False)),flush=True)
                if errors>=3:raise
                time.sleep(10);continue
            if '/var/tmp/voc-paired-repair-results.tar.gz' in state:checksum=state.split()[0];break
            print(json.dumps(dict(phase='remote_progress',utc=utcnow(),log=state)),flush=True);time.sleep(25)
        else:raise RuntimeError('No repair archive before protected export window')
        cloud.scp(vm+':/var/tmp/voc-paired-repair-results.tar.gz',str((root/'results.tar.gz').absolute()),zone,root/'download')
        require(digest(root/'results.tar.gz')==checksum,'Repair archive download checksum mismatch');archived=True
    except BaseException as exc:
        error=str(exc);write(root/'failure.json',dict(error=error,utc=utcnow()))
    finally:
        try:
            after=cloud.read(['compute','instances','describe',vm,'--zone='+zone])
            if after['status']!='TERMINATED':
                cloud.command(['compute','instances','stop',vm,'--zone='+zone],root/'stop');after=cloud.read(['compute','instances','describe',vm,'--zone='+zone])
            require(after['status']=='TERMINATED','Resumed L4 not confirmed stopped');write(root/'instance_after.json',after)
            # A successful start can be followed by a lost describe response.
            # Reconcile the original provider interval even when assignment to
            # the local `allocated` variable never completed.
            started=datetime.fromisoformat(after.get('lastStartTimestamp',closed['stop_at_utc']))>datetime.fromisoformat(closed['stop_at_utc'])
            if started and allocated is None:write(root/'RESUMED_INTERVAL_RECOVERED.json',dict(lastStartTimestamp=after['lastStartTimestamp'],lastStopTimestamp=after['lastStopTimestamp'],status=after['status'],request_replayed=False))
            seconds=resumed_seconds(after,closed['stop_at_utc'])
            total=budget['prior_closed_planning_usd']+budget['storage_network_shutdown_reserve_usd']+seconds*budget['hourly_guard_usd']/3600
            require(total<=80.+1e-9,'Cumulative USD80 ceiling exceeded')
            write(root/'allocation_accounting.json',dict(prior_closed_planning_usd=budget['prior_closed_planning_usd'],current_closed_planning_usd=total,
                storage_network_shutdown_reserve_usd=budget['storage_network_shutdown_reserve_usd'],allocated_seconds=seconds,hourly_guard_usd=budget['hourly_guard_usd'],
                archive_present=archived,error=error,invoice_claim=False,instance_before_sha256=digest(root/'instance_before.json') if (root/'instance_before.json').exists() else None,
                instance_after_sha256=digest(root/'instance_after.json')))
        except BaseException as exc:
            write(root/'UNRESOLVED_ALLOCATION.json',dict(error=str(exc),vm=vm,zone=zone,provider_stop_protection_preserved=True));raise
    if error:raise RuntimeError(error)
    write(root/'completed.json',dict(source_commit=source['source_commit'],archive_sha256=digest(root/'results.tar.gz'),closed_planning_usd=total,provider_gpu_stopped=True,raw_answers_not_inspected=True))
    print('PAIRED_REPAIR_ARCHIVE_READY_GPU_STOPPED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--config');a=p.parse_args()
    if a.register:print(json.dumps(register()['budget']))
    else:run(json.loads(Path(a.config).read_text()))
