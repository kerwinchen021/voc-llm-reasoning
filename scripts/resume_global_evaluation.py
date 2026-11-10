"""Launch a frozen evaluation only after a training-only GPU session closes.

Reconcile the original provider seconds, retain its raw archive, verify a fresh
regular price, and refuse a paid restart unless the registered runtime rule
already admits a cohort. Authentication/key locations stay in private config.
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
import tarfile
import time

from scripts.audit_compare_study import digest,require
from scripts.audit_migrated_allocations import combine
from scripts.global_gpu_search import Cloud,write
from scripts.global_gpu_profiles import verify,runtime_guard
from scripts.resume_frozen_batch_study import ORCHESTRATION_FILES
from scripts.run_batch_study import test_size


def run(config,previous,control,snapshot_path,output,hourly_guard=None):
    previous=Path(previous);control=json.loads(Path(control).read_text());cloud=Cloud(config)
    root=Path(output);root.mkdir(parents=True,exist_ok=False);attempt=root/'attempt-000';attempt.mkdir()
    closed=json.loads((previous/'completed.json').read_text());old=Path(closed['attempt'])
    archive=old/'results.tar.gz';require(digest(archive)==closed['archive_sha256'],'Original archive changed')
    with tarfile.open(archive) as src:
        require(not any(n.rstrip('/')=='outputs/batch-study-001/test' or
            n.startswith('outputs/batch-study-001/test/') for n in src.getnames()),'Held-out attempt already exists')
        def read(name):return json.load(src.extractfile('outputs/batch-study-001/'+name))
        done=read('completed.json');timing=read('timing16/manifest.json');initial=read('study-plan.json')
        lock=read('TEST_SIZE_LOCK.json');freeze=read('MODEL_FREEZE.json')
        controller_sha=hashlib.sha256(src.extractfile('outputs/batch-study-001/model/controller.json').read()).hexdigest()
        require(done['status']=='training_only_no_test_allowance' and done['questions_per_configuration']==0
                and timing['status']=='complete','Original session did not close without a test')
        require(lock==json.loads(json.dumps(test_size(lock['timing16_wall_seconds'],lock['remaining_seconds'])))
            and lock['questions']==0 and lock['timing16_wall_seconds']==timing['wall_s'] and
            freeze['any_heldout_generation_started'] is False and controller_sha==
            freeze['controller_sha256']==done['controller_sha256'],'Invalid original freeze or runtime decision')
    account=json.loads((previous/'search_accounting.json').read_text())
    base=combine(json.loads(Path(config['prior_sessions']).read_text()))['conservative_project_planning_total_usd']
    require(account['prior_planning_usd']==base and len(account['allocations'])==1,'Unexpected original allocation chain')
    record=account['allocations'][0];b=old/'instance_before.json';a=old/'instance_after.json'
    require(digest(b)==record['private_before_sha256'] and digest(a)==record['private_after_sha256'],'Provider records changed')
    before=json.loads(b.read_text());after=json.loads(a.read_text())
    require(after['status']=='TERMINATED','Original GPU has not stopped')
    seconds=math.ceil((datetime.fromisoformat(after['lastStopTimestamp'])-datetime.fromisoformat(before['lastStartTimestamp'])).total_seconds())
    charge=seconds*record['hourly_guard_usd']/3600
    failures=sum(f['request_wall_planning_reserve_usd'] for f in account['failed_requests'])
    require(seconds==record['rounded_allocated_seconds'] and abs(charge-record['guard_charge_usd'])<1e-9 and
        abs(base+failures-initial['prior_conservative_project_planning_usd'])<1e-8 and
        abs(base+failures+charge-account['current_planning_usd'])<1e-8,'Prior project expense does not reconcile')
    vm,zone=control['vm'],control['zone'];region=zone.rsplit('-',1)[0]
    require(vm==before['name']==record['vm'] and zone==record['zone'] and vm.startswith('voc-global-')
        and before['labels'].get('voc-study')=='global-20261110','Refuse another instance')
    snapshot=json.loads(Path(snapshot_path).read_text())
    price_relative=Path(snapshot_path).resolve().relative_to(Path.cwd()).as_posix()
    require(price_relative.startswith('artifacts/global-gpu-study-20261110/'),'Use a public study price snapshot')
    require(hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+price_relative])).hexdigest()==digest(snapshot_path),
        'Commit the verified price snapshot before preparing a paid restart')
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(snapshot['retrieved_at_utc'])).total_seconds()
    require(0<=age<=7200,'Need a fresh official pre-resume catalog')
    price=verify(snapshot,region,'g2-standard-4','nvidia-l4',zone)
    active=json.loads(Path('artifacts/global-gpu-study-20261110/ACTIVE_PRICE.json').read_text())
    require(all(price[k]==active[k] for k in ('gpu_usd_per_hour','gpu_cpu_memory_usd_per_hour','machine_type','zone')),
        'Frozen cost profile requires unchanged resource price and hardware')
    rate=price['conservative_hourly_guard_usd'] if hourly_guard is None else hourly_guard
    require(rate>=max(1.,1.1*price['gpu_cpu_memory_usd_per_hour']),'Need at least10% above verified full-machine rate and USD1/h')
    guard=runtime_guard(account['current_planning_usd'],rate)
    preview=test_size(timing['wall_s'],max(0,guard['provider_running_seconds_limit']-1200))
    require(preview['questions']>0,'No paid restart: remaining protected allowance cannot complete a cohort')
    fleet=cloud.read(['compute','instances','list']);require(all(v['status']=='TERMINATED' for v in fleet),'Another VM is active')
    current=cloud.read(['compute','instances','describe',vm,'--zone='+zone])
    require(current['status']=='TERMINATED' and current['lastStopTimestamp']==after['lastStopTimestamp'] and
        current['machineType'].endswith('/g2-standard-4') and len(current['guestAccelerators'])==1 and
        current['guestAccelerators'][0]['acceleratorCount']==1 and current['scheduling']['provisioningModel']=='STANDARD',
        'Original stopped resource changed')
    require('scripts/gcp_resume_batch_vm.sh' in Path(config['adapter']).read_text(),'Detached transport does not support the resume wrapper')
    public=Path('artifacts/global-gpu-study-20261110')
    require(not (public/'FROZEN_RESUME_BUDGET.json').exists(),
        'A frozen restart is already registered; reconcile it explicitly before another attempt')
    review={'prior_planning_usd':account['current_planning_usd'],'budget_guard':guard,'runtime_preview':preview,
        'original_archive_sha256':closed['archive_sha256'],'closed_initial_session_seconds':seconds,
        'closed_initial_session_guard_usd':charge,'price_snapshot_sha256':digest(snapshot_path),
        'price':price,'new_heldout_outcomes_read':False,'generator_commit':closed['source_commit'],
        'hourly_guard_scope':'At least10% above verified GPU+CPU+RAM and USD1/h; existing USD3 disk/network reserve retained.'}
    write(public/'FROZEN_RESUME_BUDGET.json',review)
    print(json.dumps({'phase':'frozen_restart_preflight','preview_questions':preview['questions'],
        'prior_planning_usd':account['current_planning_usd'],'provider_seconds_limit':guard['provider_running_seconds_limit']}),flush=True)
    subprocess.run(['git','add',str(public/'FROZEN_RESUME_BUDGET.json')],check=True)
    subprocess.run(['git','commit','-m','Seal cumulative budget and frozen-evaluation restart before held-out generation'],check=True)
    subprocess.run(['git','push','origin','panfeng-jiang'],check=True)
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote_head=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
    require(head==remote_head,'Orchestration source must be pushed')
    for name in (*ORCHESTRATION_FILES,'scripts/resume_global_evaluation.py'):
        require(digest(name)==hashlib.sha256(subprocess.check_output(['git','show',head+':'+name])).hexdigest(),
            'Uncommitted resume source: '+name)
    transport_path='scripts/gcloud_detached_adapter.py'
    transport_sha=hashlib.sha256(subprocess.check_output(['git','show',head+':'+transport_path])).hexdigest()
    require(digest(config['adapter'])==transport_sha,'Detached transport differs from pushed source')
    patch=attempt/'resume-source.tar';patch.write_bytes(subprocess.check_output(['git','archive',head,*ORCHESTRATION_FILES]))
    orchestration={n:hashlib.sha256(subprocess.check_output(['git','show',head+':'+n])).hexdigest() for n in ORCHESTRATION_FILES}
    bundle=json.loads((old/'bundle.json').read_text());require(bundle['source_commit']==closed['source_commit'],'Original generator revision changed')
    write(attempt/'budget_guard.json',guard);write(attempt/'initial_accounting.json',account)
    router=False;before_new=None;archive_ok=False;error=None;began=time.monotonic()
    try:
        p=cloud.command(['compute','instances','set-scheduling',vm,'--zone='+zone,
            '--max-run-duration='+str(guard['provider_running_seconds_limit'])+'s','--instance-termination-action=STOP',
            '--maintenance-policy=TERMINATE','--no-restart-on-failure'],attempt/'schedule')
        require(p.returncode==0,'Provider STOP schedule update failed')
        p=cloud.command(['compute','instances','start',vm,'--zone='+zone],attempt/'start')
        v=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(attempt/'instance_before.json',v)
        require(v['status']=='RUNNING' and v['lastStartTimestamp']!=before['lastStartTimestamp'] and
            v['scheduling']['provisioningModel']=='STANDARD' and
            int(v['scheduling']['maxRunDuration']['seconds'])==guard['provider_running_seconds_limit'] and
            v['scheduling']['instanceTerminationAction']=='STOP','New protected allocation did not start')
        before_new=v;start=datetime.fromisoformat(v['lastStartTimestamp']).timestamp();deadline=int(start)+guard['provider_running_seconds_limit']
        write(Path(config['control']),{'parent':str(attempt.resolve()),'supervisor_pid':os.getpid(),'vm':vm,'zone':zone,
            'remote':control['remote'],'planning_before_usd':account['current_planning_usd'],'provider_deadline_epoch':deadline})
        p=cloud.command(['compute','routers','create','voc-global-router','--region='+region,'--network=default'],attempt/'router')
        require(p.returncode==0,'NAT router failed');router=True
        p=cloud.command(['compute','routers','nats','create','voc-global-nat','--router=voc-global-router','--region='+region,
            '--nat-custom-subnet-ip-ranges=default','--auto-allocate-nat-external-ips'],attempt/'nat');require(p.returncode==0,'NAT failed')
        for retry in range(12):
            try:cloud.ssh(vm,zone,'true',attempt/'connect');break
            except RuntimeError:
                if retry==11:raise
                time.sleep(5)
        hardware=cloud.ssh(vm,zone,'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader',attempt/'hardware')
        require(hardware.decode().strip().startswith('NVIDIA L4,'),'Restart hardware differs')
        print(json.dumps({'GPU_READY_FROZEN':hardware.decode().strip(),'zone':zone,'generator_commit':closed['source_commit']}),flush=True)
        plan={'controller_sha256':done['controller_sha256'],'closed_initial_session_rounded_seconds':seconds,
            'closed_initial_session_hourly_guard_usd':record['hourly_guard_usd'],'prior_planning_usd':account['current_planning_usd'],
            'provider_start_epoch':start,'provider_deadline_epoch':deadline,'hourly_guard_usd':rate,
            'verified_full_machine_usd_per_hour':price['gpu_cpu_memory_usd_per_hour'],'project_total_limit_usd':45,
            'allowance_reset':False,'frozen_generator_commit':closed['source_commit'],
            'frozen_file_sha256':bundle['file_sha256'],'orchestration_file_sha256':orchestration,'orchestration_commit':head,
            'original_archive_sha256':closed['archive_sha256'],'private_initial_before_sha256':digest(b),
            'private_initial_after_sha256':digest(a),'private_new_provider_record_sha256':digest(attempt/'instance_before.json'),
            'price_snapshot_path':price_relative,'price_snapshot_sha256':digest(snapshot_path),
            'transport_source_path':transport_path,'transport_source_sha256':transport_sha,
            'hardware':hardware.decode().strip()}
        write(attempt/'resume-plan.json',plan)
        cloud.scp(str(patch),vm+':~/voc-resume-source.tar',zone,attempt/'patch-copy')
        cloud.scp(str(attempt/'resume-plan.json'),vm+':~/voc-resume-plan.json',zone,attempt/'plan-copy')
        remote=control['remote']
        command='sudo tar -xf ~/voc-resume-source.tar -C '+shlex.quote(remote)+' && sudo cp ~/voc-resume-plan.json '+shlex.quote(remote+'/RESUME_EXECUTION_PLAN.json')+' && sudo env '+\
            'VOC_BATCH_WORKSPACE='+shlex.quote(remote)+' VOC_DEADLINE_EPOCH='+str(deadline-600)+' VOC_FROZEN_RESUME_PLAN=RESUME_EXECUTION_PLAN.json bash '+shlex.quote(remote+'/scripts/gcp_resume_batch_vm.sh')
        p=cloud.command(['compute','ssh',vm,'--zone='+zone,'--tunnel-through-iap','--ssh-key-file='+config['ssh_key'],
            '--command='+command],attempt/'run',adapter=True)
        (attempt/'ssh_exit_code.txt').write_text(str(p.returncode)+'\n')
        cloud.ssh(vm,zone,'sudo tar -czf /tmp/voc-resumed-results.tar.gz -C '+shlex.quote(remote)+' outputs/batch-study-001 && sudo chmod 644 /tmp/voc-resumed-results.tar.gz',attempt/'archive')
        cloud.scp(vm+':/tmp/voc-resumed-results.tar.gz',str(attempt/'results.tar.gz'),zone,attempt/'download');archive_ok=True
        require(p.returncode==0,'Frozen evaluation failed; preserve complete partial archive')
    except BaseException as exc:
        error=str(exc);write(attempt/'failure.json',{'error':error,'heldout_outcomes_inspected':False})
    finally:
        cloud.command(['compute','instances','stop',vm,'--zone='+zone],attempt/'stop')
        last=cloud.read(['compute','instances','describe',vm,'--zone='+zone]);write(attempt/'instance_after.json',last)
        require(last['status']=='TERMINATED','Resumed GPU has not stopped')
        if router:cloud.command(['compute','routers','delete','voc-global-router','--region='+region],attempt/'router-delete')
        if last.get('lastStartTimestamp')!=after['lastStartTimestamp']:
            duration=math.ceil((datetime.fromisoformat(last['lastStopTimestamp'])-datetime.fromisoformat(last['lastStartTimestamp'])).total_seconds())
            cost=duration*rate/3600
        else:duration=0;cost=(time.monotonic()-began)*rate/3600
        total=account['current_planning_usd']+cost;require(total<=45,'Cumulative budget guard exceeded')
        write(root/'search_accounting.json',{'prior_planning_usd':account['current_planning_usd'],'current_planning_usd':total,
            'new_rounded_allocated_seconds':duration,'hourly_guard_usd':rate,'new_guard_charge_usd':cost,
            'original_search_accounting_sha256':digest(previous/'search_accounting.json'),
            'private_new_before_sha256':digest(attempt/'instance_before.json') if (attempt/'instance_before.json').exists() else None,
            'private_new_after_sha256':digest(attempt/'instance_after.json'),'invoice_claim':False,'error':error})
    require(archive_ok and error is None,'Resumed allocation closed without a successful complete archive')
    write(root/'completed.json',{'attempt':str(attempt.resolve()),'source_commit':closed['source_commit'],
        'orchestration_commit':head,'archive_sha256':digest(attempt/'results.tar.gz'),'planning_usd':total,'test_outcomes_inspected':False})
    print('COMPLETE_ARCHIVE_READY_GPU_STOPPED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','previous-run','control','price-snapshot','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--hourly-guard',type=float);a=p.parse_args()
    run(json.loads(Path(a.config).read_text()),a.previous_run,a.control,a.price_snapshot,a.output,a.hourly_guard)


if __name__=='__main__':main()
