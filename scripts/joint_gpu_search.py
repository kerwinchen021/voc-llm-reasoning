"""Single-L4 acquisition for the cumulative USD55 six-action study.

Every allocation and failed capacity-request wall reserve carries forward.
Provider STOP and earlier guest/phase deadlines remain independent of transport.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time

from scripts.audit_compare_study import require,digest
from scripts.global_gpu_search import Cloud
from scripts.joint_v2_budget import prior_accounting,runtime_guard,build
from scripts.global_gpu_profiles import verify


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def utcnow():return datetime.now(timezone.utc).isoformat()


def run(config,plan_path):
    cloud=Cloud(config);root=Path(config['output'])
    resume=config.get('resume_unreconciled_first_request')
    require(not resume,'Reconcile any original pending request explicitly; never replay it')
    if resume:
        # A CLI auth failure after bulkInsert may hide an actual allocation.
        # Reconcile the ORIGINAL operation; never replay the create request.
        require(root.is_dir() and (root/'attempt-000/create.stderr').is_file() and
                not (root/'search_accounting.json').exists() and
                not (root/'attempt-000/instance_before.json').exists(), 'Unsafe first-request resume state')
    else:root.mkdir(parents=True,exist_ok=False)
    plan=json.loads(Path(plan_path).read_text());snapshot=json.loads(Path(plan['source_snapshot']).read_text())
    require(digest(plan['source_snapshot'])==plan['snapshot_sha256'],'Registered price snapshot bytes changed')
    prior=prior_accounting();write(root/'prior_allocation_audit.json',prior)
    base=prior['current_planning_usd'];planning=base;records=[];failures=[]
    images=cloud.read(['compute','images','describe',config['image']]);require(images['status']=='READY','Source image not ready')
    write(root/'source_image.json',images)
    candidates=plan['profiles']
    require(candidates and all(p['gpu_type']=='nvidia-l4' for p in candidates),'Same L4 hardware required')
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(snapshot['retrieved_at_utc'])).total_seconds()
    require(0<=age<=7200,'Need fresh official catalog before acquisition')
    for index,profile in enumerate(candidates):
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(snapshot['retrieved_at_utc'])).total_seconds()
        require(0<=age<=7200,'Official acquisition quote expired; refresh without resetting expenses')
        rate=verify(snapshot,profile['region'],profile['machine_type'],profile['gpu_type'])
        require(rate==profile['price'],'Registered regional price changed')
        try:guard=runtime_guard(planning,rate['conservative_hourly_guard_usd'])
        except ValueError:continue
        vm=f'voc-joint-{root.name[-13:].lower()}-{index:03d}'
        recovering=bool(resume and index==0)
        fleet=cloud.read(['compute','instances','list'])
        require(all(v['status']=='TERMINATED' or (recovering and v['name']==vm) for v in fleet),
                'Another instance is active; refuse overlapping allocations')
        pending=cloud.read(['compute','operations','list','--filter=status!=DONE'])
        require(not pending,'A provider operation is unresolved; reconcile it before another capacity request')
        attempt=root/f'attempt-{index:03d}'
        if not recovering:attempt.mkdir();write(attempt/'fleet_before.json',fleet)
        region=profile['region'];zone=None;before=None;router=False;archive_ok=False;error=None
        if not recovering:write(attempt/'profile.json',profile);write(attempt/'budget_guard.json',guard)
        print(json.dumps({'phase':'capacity_search','index':index,'region':region,'gpu':profile['gpu_type'],
            'hourly_price':rate['gpu_cpu_memory_usd_per_hour'],'prior_planning_usd':planning}),flush=True)
        began=time.monotonic()
        if recovering:
            require(json.loads((attempt/'profile.json').read_text())==profile and
                    json.loads((attempt/'budget_guard.json').read_text())==guard, 'Original request profile or budget differs')
            began-=(time.time()-(attempt/'fleet_before.json').stat().st_mtime)
        else:write(attempt/'request_started.json',{'utc':utcnow(),'vm':vm,'region':region,'profile_id':profile['profile_id']})
        args=['compute','instances','bulk','create','--predefined-names='+vm,'--region='+region,
            '--count=1','--min-count=1','--machine-type='+profile['machine_type'],'--image='+config['image'],
            '--image-project='+cloud.project,'--boot-disk-size=100GB','--boot-disk-type=pd-balanced','--no-address',
            '--network=default','--no-service-account','--no-scopes','--tags=voc-pilot',
            '--labels=voc-study=joint-20261111','--maintenance-policy=TERMINATE','--no-restart-on-failure',
            '--max-run-duration='+str(guard['provider_running_seconds_limit'])+'s','--instance-termination-action=STOP',
            '--provisioning-model=STANDARD','--format=json']
        if profile['gpu_type']!='nvidia-l4':args.append('--accelerator=count=1,type='+profile['gpu_type'])
        if recovering:
            operation=cloud.read(['compute','operations','describe',resume['operation'],'--region='+region])
            write(attempt/'reconciled_operation.json',operation)
            require(operation['operationType']=='bulkInsert' and operation['status']=='DONE' and
                    operation['region'].endswith('/'+region), 'Original bulk operation is not definitively complete')
            # Keep CLI failure evidence intact. Its exit status does not decide
            # whether an instance was allocated; the provider fleet does.
            result=subprocess.CompletedProcess(args,1)
        else:result=cloud.command(args,attempt/'create')
        # Atomic count1 calls do not leave a partial multi-VM group. Reconcile
        # provider fleet even on a CLI failure; an allocated VM is never ignored.
        matches=[v for v in cloud.read(['compute','instances','list']) if v['name']==vm]
        if not matches:
            pending=cloud.read(['compute','operations','list','--filter=status!=DONE'])
            write(attempt/'pending_operations_after_request.json',pending)
            require(not pending and result.returncode!=0,
                'Capacity request is not conclusively failed; preserve the original operation and never replay it')
            reserve=(time.monotonic()-began)*guard['conservative_hourly_guard_usd']/3600
            planning+=reserve;failures.append({'profile_id':profile['profile_id'],'cli_exit':result.returncode,
                'request_wall_planning_reserve_usd':reserve,'GPU_allocation_observed':False,
                'private_stderr_sha256':digest(Path(str(attempt/'create')+'.stderr'))})
            write(root/'search_accounting.json',{'prior_planning_usd':base,'current_planning_usd':planning,
                'allocations':records,'failed_requests':failures,'invoice_claim':False})
            print(json.dumps({'capacity_unavailable':profile['profile_id'],'planning_usd':planning}),flush=True)
            disks=cloud.read(['compute','disks','list','--filter=name='+vm])
            for disk in disks:
                require(not disk.get('users') and disk.get('sourceImage','').endswith('/'+config['image']), 'Refuse unknown disk cleanup')
                scope='--zone='+disk['zone'].split('/')[-1]
                cloud.command(['compute','disks','delete',disk['name'],scope],attempt/'failed-disk-delete')
            continue
        require(len(matches)==1,'Unexpected multiple instances');v=matches[0];zone=v['zone'].split('/')[-1]
        before=v;write(attempt/'instance_before.json',before)
        try:
            for _ in range(30):
                v=cloud.read(['compute','instances','describe',vm,'--zone='+zone])
                if v['status']=='RUNNING':break
                time.sleep(5)
            before=v;write(attempt/'instance_before.json',before)
            require(before['status']=='RUNNING' and before['scheduling']['provisioningModel']=='STANDARD' and
                before['scheduling']['instanceTerminationAction']=='STOP' and
                int(before['scheduling']['maxRunDuration']['seconds'])<=guard['provider_running_seconds_limit'], 'Incorrect running guard')
            require(len(before['guestAccelerators'])==1 and before['guestAccelerators'][0]['acceleratorCount']==1 and
                before['guestAccelerators'][0]['acceleratorType'].endswith('/'+profile['gpu_type']), 'GPU allocation differs')
            machine=cloud.read(['compute','machine-types','describe',profile['machine_type'],'--zone='+zone]);machine['zone']=zone;machine['gpu_type']=profile['gpu_type']
            require(machine['guestCpus']==rate['vcpus'] and machine['memoryMb']==rate['ram_gib']*1024,'Actual CPU/memory differs')
            public=Path('artifacts/joint-voc-20261111');write(public/'ACTIVE_PRICE.json',{**rate,'zone':zone})
            write(public/'ACTIVE_MACHINE.json',{k:machine[k] for k in ('name','zone','guestCpus','memoryMb','gpu_type')})
            write(public/'SELECTED_PROFILE.json',{'profile_id':profile['profile_id'],'zone':zone,'vm_name':vm,
                'budget_guard':guard,'source_image_record_sha256':digest(attempt.parent/'source_image.json'),
                'selected_at_utc':utcnow(),'new_test_outcomes_read':False})
            subprocess.run(['git','add',str(public/'ACTIVE_PRICE.json'),str(public/'ACTIVE_MACHINE.json'),str(public/'SELECTED_PROFILE.json')],check=True)
            subprocess.run(['git','commit','-m','Freeze allocated global GPU profile and cumulative budget before controller training'],check=True)
            subprocess.run(['git','push','origin','panfeng-jiang'],check=True)
            source=build(attempt/'source.tar.gz',public/'SOURCE_BUNDLE.json');write(attempt/'bundle.json',source)
            start=datetime.fromisoformat(before['lastStartTimestamp']).timestamp();deadline=int(start)+guard['provider_running_seconds_limit']-600
            write(Path(config['control']),{'parent':str(attempt.resolve()),'supervisor_pid':os.getpid(),'vm':vm,'zone':zone,
                'remote':'/opt/voc-pilot/joint-study-'+root.name,'planning_before_usd':planning,'provider_deadline_epoch':deadline+600})
            p=cloud.command(['compute','routers','create','voc-joint-router','--region='+region,'--network=default'],attempt/'router');require(p.returncode==0,'NAT router failed');router=True
            p=cloud.command(['compute','routers','nats','create','voc-joint-nat','--router=voc-joint-router','--region='+region,
                '--nat-custom-subnet-ip-ranges=default','--auto-allocate-nat-external-ips'],attempt/'nat');require(p.returncode==0,'NAT failed')
            for retry in range(12):
                try:cloud.ssh(vm,zone,'true',attempt/'connect');break
                except RuntimeError:
                    if retry==11:raise
                    time.sleep(5)
            hardware=cloud.ssh(vm,zone,'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader',attempt/'hardware')
            print(json.dumps({'GPU_READY':hardware.decode().strip(),'zone':zone,'source_commit':source['source_commit']}),flush=True)
            remote='/opt/voc-pilot/joint-study-'+root.name
            cloud.scp(str(attempt/'source.tar.gz'),vm+':~/voc-joint-source.tar.gz',zone,attempt/'source-copy')
            execution={'project_total_limit_usd':55,'allowance_reset':False,
                'prior_conservative_project_planning_usd':planning,'hourly_guard_usd':guard['conservative_hourly_guard_usd'],
                'provider_start_epoch':start,'provider_deadline_epoch':deadline+600,'guest_deadline_epoch':deadline,
                'source_commit':source['source_commit'],'source_archive_sha256':source['archive_sha256'],
                'price_sha256':digest(public/'ACTIVE_PRICE.json'),'prior_closed_ledger_sha256':prior['previous_final_allocation_sha256']}
            write(attempt/'execution-plan.json',execution)
            cloud.scp(str(attempt/'execution-plan.json'),vm+':~/voc-joint-plan.json',zone,attempt/'plan-copy')
            env={'VOC_BATCH_WORKSPACE':remote,'VOC_DEADLINE_EPOCH':str(deadline)}
            assignments=' '.join(k+'='+"'"+value+"'" for k,value in env.items())
            command='sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/voc-joint-source.tar.gz -C '+shlex.quote(remote)+' && sudo cp ~/voc-joint-plan.json '+shlex.quote(remote+'/EXECUTION_PLAN.json')+' && sudo env '+assignments+' bash '+shlex.quote(remote+'/scripts/gcp_joint_v2_vm.sh')
            run_result=cloud.command(['compute','ssh',vm,'--zone='+zone,'--tunnel-through-iap',
                '--ssh-key-file='+config['ssh_key'],'--command='+command],attempt/'run',adapter=True)
            (attempt/'ssh_exit_code.txt').write_text(str(run_result.returncode)+'\n')
            cloud.ssh(vm,zone,'sudo tar -czf /tmp/voc-joint-results.tar.gz -C '+shlex.quote(remote)+' outputs/joint-voc-v2 && sudo chmod 644 /tmp/voc-joint-results.tar.gz',attempt/'archive')
            cloud.scp(vm+':/tmp/voc-joint-results.tar.gz',str(attempt/'results.tar.gz'),zone,attempt/'download');archive_ok=True
            require(run_result.returncode==0,'GPU study phase failed; preserve complete partial archive')
        except BaseException as exc:
            error=str(exc);write(attempt/'failure.json',{'error':error,'at_utc':utcnow(),'heldout_outcomes_inspected':False})
        finally:
            cloud.command(['compute','instances','stop',vm,'--zone='+zone],attempt/'stop')
            after=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(attempt/'instance_after.json',after)
            require(after['status']=='TERMINATED','GPU has not stopped')
            if router:cloud.command(['compute','routers','delete','voc-joint-router','--region='+region],attempt/'router-delete')
            started=datetime.fromisoformat(before.get('lastStartTimestamp',before['creationTimestamp']))
            stopped=datetime.fromisoformat(after['lastStopTimestamp']);seconds=math.ceil((stopped-started).total_seconds())
            charge=seconds*guard['conservative_hourly_guard_usd']/3600;planning+=charge
            require(planning<=55.,'Cumulative guard exceeded')
            records.append({'vm':vm,'zone':zone,'profile_id':profile['profile_id'],'rounded_allocated_seconds':seconds,
                'attempt_tag':attempt.name,
                'guard_charge_usd':charge,'hourly_guard_usd':guard['conservative_hourly_guard_usd'],'error':error,
                'archive_present':archive_ok,'private_before_sha256':digest(attempt/'instance_before.json'),
                'private_after_sha256':digest(attempt/'instance_after.json')})
            write(root/'search_accounting.json',{'prior_planning_usd':base,'current_planning_usd':planning,
                'allocations':records,'failed_requests':failures,'invoice_claim':False})
        if archive_ok and error is None:
            write(root/'completed.json',{'attempt':str(attempt.resolve()),'source_commit':source['source_commit'],
                'archive_sha256':digest(attempt/'results.tar.gz'),'planning_usd':planning,'test_outcomes_inspected':False})
            print('COMPLETE_ARCHIVE_READY_GPU_STOPPED',flush=True);return
        # Stop for diagnosis after a real GPU failure. Capacity failures continue
        # automatically; actual collected data are never silently replaced.
        raise RuntimeError('Allocated GPU stopped with preserved failure; inspect before resuming: '+str(attempt))
    raise RuntimeError('All registered regional capacity profiles unavailable; no actual allocation left running')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--profiles',required=True)
    args=parser.parse_args();run(json.loads(Path(args.config).read_text()),args.profiles)


if __name__=='__main__':main()
