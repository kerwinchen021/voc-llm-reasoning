"""One optional recovery allocation, carrying the exact same USD80 ceiling."""
from datetime import datetime
from pathlib import Path
import argparse,json,math,os,shlex,time
from scripts.audit_compare_study import digest,require
from scripts.build_study_bundle import build
from scripts.dense_stop_design import input_paths
from scripts.global_gpu_profiles import verify
from scripts.global_gpu_search import Cloud,write,utcnow
from scripts.paired_repair_design import REGISTRY
from scripts.resume_long_repair_labels import completed_contexts
from scripts.run_paired_repair_cloud import resumed_seconds

ART=Path('artifacts/repair-long-rescue-20261113')
PARENT=Path('artifacts/paired-repair-20261113')
FIRST=Path('artifacts/dense-stop-20261113')
VM='voc-dense-stop-61113-000';ZONE='asia-southeast1-c'


def guard(prior,hourly=1.1):
    require(math.isfinite(prior) and 74.27669706579408<prior<80 and 1<=hourly<=1.1,'Invalid closed prior/rate')
    reserve=.3;seconds=min(12000,math.floor((80-prior-reserve)/hourly*3600)-180)
    require(seconds>=7000,'No protected complete recovery/refit window remains')
    return dict(prior_closed_planning_usd=prior,project_total_limit_usd=80.,allowance_reset=False,
        hourly_guard_usd=hourly,storage_network_shutdown_reserve_usd=reserve,provider_seconds_limit=seconds,
        guest_seconds_limit=seconds-600,shutdown_compute_cushion_seconds=180,
        worst_cumulative_planning_usd=prior+reserve+(seconds+180)*hourly/3600)


def source_paths():
    return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        'docs/PAIRED_REPAIR_PREPARATION.md','docs/REPAIR_LONG_RECOVERY_PROTOCOL.md',
        str(ART/'AUTHORIZATION.json'),str(ART/'PRICE_SNAPSHOT.json'),str(ART/'REGISTRATION.json'),
        str(PARENT/'FINAL_ALLOCATION.json'),str(PARENT/'TRAINING_AUDIT.json'),str(PARENT/'LONG_LABEL_AUDIT.json'),
        str(PARENT/'run/round-short'),str(PARENT/'run/training-long'),str(PARENT/'run/augment-long-phase.json'),str(PARENT/'run/exit_code.txt'),
        str(FIRST/'run/training'),str(FIRST/'run/model'),
        'artifacts/advantage-voc-20261112/run/training/resource-batches.jsonl',*map(str,input_paths())]


def register():
    require(not (ART/'REGISTRATION.json').exists(),'Never overwrite paid recovery registration')
    closed=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text());price=json.loads((ART/'PRICE_SNAPSHOT.json').read_text())
    require(closed['status']=='closed_gpu_stopped' and closed['vm']==VM and closed['zone']==ZONE,'Parent allocation is unresolved')
    phase=json.loads((PARENT/'run/augment-long-phase.json').read_text())
    require(phase['exit_code']==124 and not (PARENT/'run/test').exists() and not (PARENT/'run/calibration').exists(),'Only a pre-evaluation collection timeout may resume')
    kept=completed_contexts(PARENT/'run/training-long/additional-batches.jsonl')
    require(json.loads((PARENT/'TRAINING_AUDIT.json').read_text())['status']=='passed','Completed parent weights must be independently checked')
    labels=json.loads((PARENT/'LONG_LABEL_AUDIT.json').read_text())
    require(labels['status']=='passed' and not labels['collection_complete'] and labels['persisted_contexts']==len(kept)
        and labels['raw_batches_sha256']==digest(PARENT/'run/training-long/additional-batches.jsonl'),'Audit all retained official grades and token/engine ledgers before recovery')
    parent_registration=json.loads((PARENT/'REGISTRATION.json').read_text());same={}
    core=['scripts/train_paired_repair_lora.py','scripts/paired_repair_lora.py','scripts/paired_repair_plan.py',
        'scripts/paired_repair_features.py','scripts/measure_paired_repair.py','scripts/verify_repair_shared_backbone.py',
        'scripts/calibrate_dense_stop.py','scripts/collect_joint_v2.py','scripts/augment_long_repair_labels.py',
        'scripts/continuous_backend.py','scripts/train_dense_stop.py','scripts/train_restart_risk.py','scripts/train_advantage_voc.py',
        'scripts/lora_value_math.py','scripts/lora_value_controller.py','scripts/run_gain_study.py']
    core += [p for p in parent_registration['runtime_input_sha256'] if p.startswith(('voc_controller/','voc_baseline/'))]
    for p in core:
        same[p]=digest(p);require(same[p]==parent_registration['runtime_input_sha256'][p],'Recovery may not retune the parent method')
    verified=verify(price,'asia-southeast1','g2-standard-4','nvidia-l4',ZONE);budget=guard(closed['closed_cumulative_conservative_planning_usd'],verified['conservative_hourly_guard_usd'])
    write(ART/'AUTHORIZATION.json',dict(authorized_cumulative_planning_ceiling_usd=80.,allowance_reset=False,
        prior_closed_conservative_planning_usd=budget['prior_closed_planning_usd'],parent_archive_verified_gpu_stopped=True,
        basis='Complete the already authorized fixed768-request training bank within the same cumulativeUSD80 cap. Reuse stopped self-created VM only; do not replay completed contexts or alter training recipe.'))
    pp=[]
    for value in source_paths():
        path=Path(value)
        if path==ART/'REGISTRATION.json':continue
        pp.extend(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not any(part.startswith('.') for part in p.parts)) if path.is_dir() else pp.append(path)
    require(all(p.is_file() for p in pp),'Recovery source/input missing')
    r=dict(registered_at_utc=utcnow(),runtime_input_sha256={str(p):digest(p) for p in sorted(set(pp))},
        retained_contexts=len(kept),missing_contexts=96-len(kept),reused_short_models=5,new_long_models=5,
        budget=budget,price=verified,reuse_vm=VM,reuse_zone=ZONE,new_test_outcomes_used=False,unchanged_parent_method_sha256=same,
        registration_scope='One protected completion of only missing fixed contexts, then identical refit/gate. No completed-context replay, no parallel VM, no automatic restart, no budget reset.')
    write(ART/'REGISTRATION.json',r);return r


def run(config,*,public=ART,parent=PARENT,budget_fn=guard,paths_fn=source_paths,
        remote_path='/opt/voc-pilot/repair-long-rescue-61113',unit='voc-repair-rescue',
        entry='scripts/gcp_repair_long_rescue_vm.sh',archive_stem='voc-repair-rescue-results',
        output_prefix='outputs/repair-long-rescue',study_label='REPAIR_RESCUE'):
    ART,PARENT=Path(public),Path(parent);guard,source_paths=budget_fn,paths_fn
    cloud=Cloud(config);root=Path(config['output']);require(not root.exists() and not (ART/'RESUME_REQUESTED.json').exists(),'Reconcile prior recovery; never replay')
    root.mkdir(parents=True);reg=json.loads((ART/'REGISTRATION.json').read_text())
    for p,sha in reg['runtime_input_sha256'].items():require(digest(p)==sha,'Registered recovery source/input changed')
    snapshot=json.loads((ART/'PRICE_SNAPSHOT.json').read_text());require(0<=time.time()-datetime.fromisoformat(snapshot['retrieved_at_utc']).timestamp()<=7200,'Recapture stale official prices')
    closed=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text());require(closed['status']=='closed_gpu_stopped','Close parent interval before recovery')
    price=verify(snapshot,'asia-southeast1','g2-standard-4','nvidia-l4',ZONE);budget=guard(closed['closed_cumulative_conservative_planning_usd'],price['conservative_hourly_guard_usd'])
    require(budget==reg['budget'],'Changed carried allowance');fleet=cloud.read(['compute','instances','list']);write(root/'fleet_before.json',fleet)
    require(all(v['status']=='TERMINATED' for v in fleet) and not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Another allocation/operation remains')
    before=cloud.read(['compute','instances','describe',VM,'--zone='+ZONE]);write(root/'stopped_before.json',before)
    require(before['status']=='TERMINATED' and before['lastStopTimestamp']==closed['stop_at_utc'] and before['labels'].get('voc-study')=='dense-stop-20261113'
        and before['machineType'].endswith('/g2-standard-4') and len(before['guestAccelerators'])==1
        and before['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4') and before['guestAccelerators'][0]['acceleratorCount']==1,'Not the stopped self-created L4')
    source=build(root/'source.tar.gz',ART/'SOURCE_BUNDLE.json',source_paths())
    write(ART/'RESUME_REQUESTED.json',dict(vm=VM,zone=ZONE,utc=utcnow(),source_commit=source['source_commit'],prior_closed_planning_usd=budget['prior_closed_planning_usd'],allowance_reset=False,replay_allowed=False))
    error=None;archived=False
    try:
        r=cloud.command(['compute','instances','set-scheduling',VM,'--zone='+ZONE,'--max-run-duration='+str(budget['provider_seconds_limit'])+'s','--instance-termination-action=STOP'],root/'set-protection')
        require(r.returncode==0,'Provider protection could not be set before start')
        protected=cloud.read(['compute','instances','describe',VM,'--zone='+ZONE]);write(root/'protected_before_start.json',protected)
        require(protected['status']=='TERMINATED' and int(protected['scheduling']['maxRunDuration']['seconds'])==budget['provider_seconds_limit']
            and protected['scheduling']['instanceTerminationAction']=='STOP' and not protected['scheduling']['automaticRestart'],'Wrong provider stop protection')
        r=cloud.command(['compute','instances','start',VM,'--zone='+ZONE],root/'start')
        allocated=cloud.read(['compute','instances','describe',VM,'--zone='+ZONE]);write(root/'instance_before.json',allocated)
        require(r.returncode==0 and allocated['status']=='RUNNING' and int(allocated['scheduling']['maxRunDuration']['seconds'])==budget['provider_seconds_limit']
            and allocated['scheduling']['instanceTerminationAction']=='STOP' and not allocated['scheduling']['automaticRestart'],'Recovery start/protection failed')
        start=datetime.fromisoformat(allocated['lastStartTimestamp']).timestamp();require(start>datetime.fromisoformat(closed['stop_at_utc']).timestamp(),'Intervals overlap')
        execution=dict(**budget,provider_start_epoch=start,provider_deadline_epoch=int(start)+budget['provider_seconds_limit'],guest_deadline_epoch=int(start)+budget['guest_seconds_limit'],
            source_commit=source['source_commit'],source_archive_sha256=source['archive_sha256'],price=price)
        write(root/'execution-plan.json',execution);write(ART/'ALLOCATED_PROFILE.json',dict(vm=VM,zone=ZONE,**execution))
        remote=remote_path;write(config['control'],dict(vm=VM,zone=ZONE,remote=remote,parent=str(root.absolute()),supervisor_pid=os.getpid(),provider_deadline_epoch=execution['provider_deadline_epoch'],cumulative_ceiling_usd=80.))
        for attempt in range(12):
            try:cloud.ssh(VM,ZONE,'true',root/'connect');break
            except RuntimeError:
                if attempt==11:raise
                time.sleep(5)
        source_home=unit+'-source.tar.gz';plan_home=unit+'-plan.json'
        cloud.scp(str((root/'source.tar.gz').absolute()),VM+':~/'+source_home,ZONE,root/'source-copy')
        cloud.scp(str((root/'execution-plan.json').absolute()),VM+':~/'+plan_home,ZONE,root/'plan-copy')
        command=('sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/'+source_home+' -C '+shlex.quote(remote)
            +' && sudo cp ~/'+plan_home+' '+shlex.quote(remote+'/EXECUTION_PLAN.json')
            +' && sudo systemd-run --unit='+unit+'-main --collect --setenv=VOC_BATCH_WORKSPACE='+shlex.quote(remote)
            +' --setenv=VOC_DEADLINE_EPOCH='+str(execution['guest_deadline_epoch'])+' /bin/bash '+shlex.quote(remote+'/'+entry))
        cloud.ssh(VM,ZONE,command,root/'launch');write(root/'detached_launch.json',dict(utc=utcnow(),completed_context_replay=False))
        failures=0
        while time.time()<execution['provider_deadline_epoch']-120:
            try:
                state=cloud.ssh(VM,ZONE,'if test -f /var/tmp/'+archive_stem+'.sha256; then cat /var/tmp/'+archive_stem+'.sha256; '
                    'else sudo cat '+shlex.quote(remote+'/'+output_prefix+'/current_phase.json')+' 2>/dev/null || true; fi',root/'progress').decode().strip();failures=0
            except RuntimeError:
                failures+=1;print(json.dumps(dict(phase='transport_retry_only',errors=failures,job_relaunched=False)),flush=True)
                if failures>=3:raise
                time.sleep(10);continue
            if '/var/tmp/'+archive_stem+'.tar.gz' in state:checksum=state.split()[0];break
            print(json.dumps(dict(phase='remote_progress',utc=utcnow(),log=state)),flush=True);time.sleep(25)
        else:raise RuntimeError('No recovery archive before protected export window')
        cloud.scp(VM+':/var/tmp/'+archive_stem+'.tar.gz',str((root/'results.tar.gz').absolute()),ZONE,root/'download')
        require(digest(root/'results.tar.gz')==checksum,'Downloaded recovery archive differs');archived=True
    except BaseException as exc:
        error=str(exc);write(root/'failure.json',dict(error=error,utc=utcnow()))
    finally:
        try:
            after=cloud.read(['compute','instances','describe',VM,'--zone='+ZONE])
            if after['status']!='TERMINATED':cloud.command(['compute','instances','stop',VM,'--zone='+ZONE],root/'stop');after=cloud.read(['compute','instances','describe',VM,'--zone='+ZONE])
            require(after['status']=='TERMINATED','Recovery L4 stop unresolved');write(root/'instance_after.json',after)
            seconds=resumed_seconds(after,closed['stop_at_utc']);total=budget['prior_closed_planning_usd']+budget['storage_network_shutdown_reserve_usd']+seconds*budget['hourly_guard_usd']/3600
            require(total<=80+1e-9,'Cumulative USD80 cap exceeded')
            write(root/'allocation_accounting.json',dict(prior_closed_planning_usd=budget['prior_closed_planning_usd'],current_closed_planning_usd=total,
                storage_network_shutdown_reserve_usd=budget['storage_network_shutdown_reserve_usd'],allocated_seconds=seconds,hourly_guard_usd=budget['hourly_guard_usd'],
                archive_present=archived,error=error,invoice_claim=False,instance_after_sha256=digest(root/'instance_after.json')))
        except BaseException as exc:
            write(root/'UNRESOLVED_ALLOCATION.json',dict(error=str(exc),vm=VM,zone=ZONE,provider_stop_protection_preserved=True));raise
    if error:raise RuntimeError(error)
    write(root/'completed.json',dict(source_commit=source['source_commit'],archive_sha256=digest(root/'results.tar.gz'),closed_planning_usd=total,provider_gpu_stopped=True,raw_answers_not_inspected=True))
    print(study_label+'_ARCHIVE_READY_GPU_STOPPED',flush=True)


def close(private,*,public=ART,parent=PARENT):
    ART,PARENT=Path(public),Path(parent)
    private=Path(private);a=json.loads((private/'allocation_accounting.json').read_text());after=json.loads((private/'instance_after.json').read_text());previous=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text())
    seconds=resumed_seconds(after,previous['stop_at_utc']);require(seconds==a['allocated_seconds'] and digest(private/'instance_after.json')==a['instance_after_sha256'],'Recovery provider interval changed')
    total=previous['closed_cumulative_conservative_planning_usd']+a['storage_network_shutdown_reserve_usd']+seconds*a['hourly_guard_usd']/3600
    require(a['prior_closed_planning_usd']==previous['closed_cumulative_conservative_planning_usd'] and abs(total-a['current_closed_planning_usd'])<1e-9 and total<=80,'Carried recovery ledger does not reconcile')
    done=json.loads((private/'completed.json').read_text());require(done['provider_gpu_stopped'] and done['raw_answers_not_inspected'] and digest(private/'results.tar.gz')==done['archive_sha256'],'Archive/stop unresolved')
    result=dict(status='closed_gpu_stopped',vm=VM,zone=ZONE,start_at_utc=after['lastStartTimestamp'],stop_at_utc=after['lastStopTimestamp'],rounded_allocated_seconds=seconds,
        prior_closed_conservative_planning_usd=previous['closed_cumulative_conservative_planning_usd'],current_stage_conservative_planning_usd=total-previous['closed_cumulative_conservative_planning_usd'],
        closed_cumulative_conservative_planning_usd=total,storage_network_reserve_usd=a['storage_network_shutdown_reserve_usd'],hourly_guard_usd=a['hourly_guard_usd'],project_total_limit_usd=80.,
        archive_sha256=done['archive_sha256'],run_error=a['error'],invoice_claim=False,allowance_reset=False,instance_after_sha256=a['instance_after_sha256'],
        private_accounting_sha256=digest(private/'allocation_accounting.json'),temporary_resources_deleted=False)
    p=ART/'FINAL_ALLOCATION.json'
    if p.exists():require(json.loads(p.read_text())==result,'Do not replace a closed recovery allocation')
    else:write(p,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--close');p.add_argument('--config');a=p.parse_args()
    if a.register:print(json.dumps(register()['budget']))
    elif a.close:print(json.dumps(close(a.close)))
    else:run(json.loads(Path(a.config).read_text()))
