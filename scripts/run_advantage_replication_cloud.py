"""Single frozen-model replication; carries A64 costs and never restarts a VM."""
from __future__ import annotations
import argparse,json,math,os,shlex,subprocess,time
from datetime import datetime
from pathlib import Path
from scripts.advantage_replication_design import ART,PARENT,REGISTRY,IMAGE,ENCODER,guard
from scripts.audit_compare_study import digest,require
from scripts.build_study_bundle import build
from scripts.global_gpu_search import Cloud,write,utcnow
from scripts.global_gpu_profiles import verify

def commit(paths,message):
 subprocess.run(['git','add',*map(str,paths)],check=True)
 if subprocess.run(['git','diff','--cached','--quiet','--',*map(str,paths)]).returncode==0:return
 subprocess.run(['git','commit','-m',message],check=True);subprocess.run(['git','push','origin','panfeng-jiang'],check=True)

def source_paths():
 return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',str(ART/'AUTHORIZATION.json'),str(ART/'ACTIVE_PRICE.json'),str(ART/'BUDGET_GUARD.json'),
  str(PARENT/'AUDIT.json'),str(PARENT/'FINAL_ALLOCATION.json'),str(PARENT/'run/MODEL_FREEZE.json'),
  *[str(PARENT/'run/model'/n) for n in ('head.json','resource-model.json','PRIMARY_LOCK.json')],
  *[str(ENCODER/n) for n in ('controller.json','resource-model.json','adapter_and_head.safetensors')]]

def run(config):
 c=Cloud(config);root=Path(config['output']);require(not root.exists() and not (ART/'REQUEST_STARTED.json').exists(),'Never replay a replication request');root.mkdir(parents=True)
 prior=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
 validation=json.loads((PARENT/'RESULTS_VALIDATION.json').read_text());require(validation['status']=='passed','A64 results incomplete')
 saved=subprocess.check_output(['git','show',config['parent_results_commit']+':'+str(PARENT/'RESULTS_VALIDATION.json')])
 require(saved==(PARENT/'RESULTS_VALIDATION.json').read_bytes(),'Save A64 results before replication')
 fleet=c.read(['compute','instances','list']);require(all(v['status']=='TERMINATED' for v in fleet),'A GPU is still active')
 require(not c.read(['compute','operations','list','--filter=status!=DONE']),'Pending provider operation')
 write(root/'fleet_before.json',fleet);image=c.read(['compute','images','describe',IMAGE]);require(image['status']=='READY','Shared environment unavailable');write(root/'source_image.json',image)
 snap=json.loads((ART/'PRICE_SNAPSHOT.json').read_text());require(0<=time.time()-datetime.fromisoformat(snap['retrieved_at_utc']).timestamp()<=7200,'Price snapshot stale')
 failures=0.;allocated=None;error=None;archive=False;source=None;execution=None;requests=[]
 write(ART/'REQUEST_STARTED.json',dict(utc=utcnow(),prior_closed_planning_usd=prior,replay_allowed=False))
 commit([ART/'REQUEST_STARTED.json'],'Bind one fixed fresh replication to the carried cumulative USD70 account')
 try:
  for number,region in enumerate(('asia-southeast1','europe-west4','europe-west1','asia-east1')):
   price=verify(snap,region,'g2-standard-4','nvidia-l4')
   if price['conservative_hourly_guard_usd']>1.1:continue
   budget=guard(prior,price['conservative_hourly_guard_usd'],failures);attempt=root/f'attempt-{number:03d}';attempt.mkdir()
   vm='voc-rep-'+config['run_tag']+f'-{number:03d}';requests.append(vm)
   write(ART/'ACTIVE_PRICE.json',price);write(ART/'BUDGET_GUARD.json',budget)
   commit([ART/'ACTIVE_PRICE.json',ART/'BUDGET_GUARD.json'],'Carry closed A64 expenses and independent runtime caps into frozen replication request')
   write(attempt/'request_started.json',dict(utc=utcnow(),name=vm,region=region));begin=time.monotonic()
   print(json.dumps(dict(phase='replication_capacity',vm=vm,region=region,prior=prior,worst=budget['worst_cumulative_planning_usd'])),flush=True)
   result=c.command(['compute','instances','bulk','create','--predefined-names='+vm,'--region='+region,'--count=1','--min-count=1','--machine-type=g2-standard-4',
    '--image='+IMAGE,'--image-project='+c.project,'--boot-disk-size=100GB','--boot-disk-type=pd-balanced','--no-address','--network=default',
    '--no-service-account','--no-scopes','--tags=voc-pilot','--labels=voc-study=advantage-replication-20261112','--maintenance-policy=TERMINATE',
    '--no-restart-on-failure','--provisioning-model=STANDARD','--max-run-duration='+str(budget['provider_seconds_limit'])+'s','--instance-termination-action=STOP','--format=json'],attempt/'create')
   matches=[v for v in c.read(['compute','instances','list']) if v['name']==vm]
   if not matches:
    require(not c.read(['compute','operations','list','--filter=status!=DONE']),'Unresolved request; reconcile before another allocation')
    failures+=(time.monotonic()-begin)*budget['hourly_guard_usd']/3600
    for disk in c.read(['compute','disks','list','--filter=name='+vm]):
     require(not disk.get('users') and disk.get('sourceImage')==image['selfLink'],'Unknown failed-request disk')
     c.command(['compute','disks','delete',vm,'--zone='+disk['zone'].split('/')[-1]],attempt/'failed-disk-delete')
    write(root/'failed_requests.json',dict(planning_reserve_usd=failures));continue
   require(len(matches)==1,'Multiple replication allocations');before=matches[0];zone=before['zone'].split('/')[-1];allocated=(vm,zone,attempt,before)
   write(attempt/'instance_before.json',before)
   require(result.returncode==0 and before['status']=='RUNNING' and before['machineType'].endswith('/g2-standard-4')
    and before['scheduling']['instanceTerminationAction']=='STOP' and int(before['scheduling']['maxRunDuration']['seconds'])==budget['provider_seconds_limit']
    and len(before['guestAccelerators'])==1 and before['guestAccelerators'][0]['acceleratorCount']==1
    and before['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-l4'),'Wrong protected allocation')
   start=datetime.fromisoformat(before.get('lastStartTimestamp',before['creationTimestamp'])).timestamp()
   execution={**budget,'provider_start_epoch':start,'provider_deadline_epoch':int(start)+budget['provider_seconds_limit'],'guest_deadline_epoch':int(start)+budget['guest_seconds_limit']}
   write(ART/'ALLOCATED_PROFILE.json',dict(vm=vm,zone=zone,price_sha256=digest(ART/'ACTIVE_PRICE.json'),**execution))
   commit([ART/'ALLOCATED_PROFILE.json'],'Freeze one temporary replication L4 and cumulative-budget shutdown deadlines')
   source=build(root/'source.tar.gz',ART/'SOURCE_BUNDLE.json',paths=source_paths())
   execution.update(source_commit=source['source_commit'],source_archive_sha256=source['archive_sha256']);write(root/'execution-plan.json',execution)
   remote='/opt/voc-pilot/replication-'+config['run_tag']
   write(config['control'],dict(vm=vm,zone=zone,remote=remote,parent=str(root.absolute()),supervisor_pid=os.getpid(),provider_deadline_epoch=execution['provider_deadline_epoch'],prior_planning_usd=prior))
   for retry in range(12):
    try:c.ssh(vm,zone,'true',attempt/'connect');break
    except RuntimeError:
     if retry==11:raise
     time.sleep(5)
   c.scp(str((root/'source.tar.gz').absolute()),vm+':~/voc-rep-source.tar.gz',zone,attempt/'source-copy')
   c.scp(str((root/'execution-plan.json').absolute()),vm+':~/voc-rep-plan.json',zone,attempt/'plan-copy')
   command='sudo mkdir '+shlex.quote(remote)+' && sudo tar -xzf ~/voc-rep-source.tar.gz -C '+shlex.quote(remote)+' && sudo cp ~/voc-rep-plan.json '+shlex.quote(remote+'/EXECUTION_PLAN.json')+' && sudo env VOC_BATCH_WORKSPACE='+shlex.quote(remote)+' VOC_DEADLINE_EPOCH='+str(execution['guest_deadline_epoch'])+' bash '+shlex.quote(remote+'/scripts/gcp_advantage_replication_vm.sh')
   print(json.dumps(dict(phase='replication_remote',vm=vm,zone=zone,provider_deadline_epoch=execution['provider_deadline_epoch'])),flush=True)
   result=c.command(['compute','ssh',vm,'--zone='+zone,'--tunnel-through-iap','--ssh-key-file='+config['ssh_key'],'--command='+command],attempt/'run',adapter=True)
   (attempt/'ssh_exit_code.txt').write_text(str(result.returncode)+'\n')
   sha=c.ssh(vm,zone,'sha256sum /var/tmp/voc-advantage-replication-results.tar.gz',attempt/'archive').decode().split()[0]
   c.scp(vm+':/var/tmp/voc-advantage-replication-results.tar.gz',str((root/'results.tar.gz').absolute()),zone,attempt/'download')
   require(digest(root/'results.tar.gz')==sha,'Replication archive changed');archive=True
   require(result.returncode==0,'Replication failed; partial archive preserved');break
  require(allocated,'No complete replication allocation available')
 except BaseException as exc:
  error=str(exc);write(root/'failure.json',dict(error=error,utc=utcnow(),requested_names=requests))
 finally:
  # Reconcile all issued names even if CLI authentication failed after create.
  try:
   fleet=c.read(['compute','instances','list'])
   outstanding=[v for v in fleet if v['name'] in requests]
   require(len(outstanding)<=1,'Unexpected multiple requests require reconciliation')
   if allocated is None and outstanding:
    before=outstanding[0];vm=before['name'];zone=before['zone'].split('/')[-1]
    attempt=next(p for p in root.glob('attempt-*') if json.loads((p/'request_started.json').read_text())['name']==vm)
    allocated=(vm,zone,attempt,before);write(attempt/'instance_before.json',before)
   seconds=0
   if allocated:
    vm,zone,attempt,before=allocated;after=c.read(['compute','instances','describe',vm,'--zone='+zone])
    if after['status']!='TERMINATED':c.command(['compute','instances','stop',vm,'--zone='+zone],attempt/'stop');after=c.read(['compute','instances','describe',vm,'--zone='+zone])
    require(after['status']=='TERMINATED','Replication not confirmed stopped');write(attempt/'instance_after.json',after)
    seconds=math.ceil((datetime.fromisoformat(after['lastStopTimestamp'])-datetime.fromisoformat(before.get('lastStartTimestamp',before['creationTimestamp']))).total_seconds())
   total=prior+.3+failures+seconds*(budget['hourly_guard_usd'] if allocated else 0)/3600;require(total<=70.,'Carried cap exceeded')
   write(root/'search_accounting.json',dict(prior_planning_usd=prior,storage_network_shutdown_reserve_usd=.3,failed_request_reserve_usd=failures,
    current_planning_usd=total,allocated_seconds=seconds,hourly_guard_usd=budget['hourly_guard_usd'] if allocated else None,archive_present=archive,error=error,invoice_claim=False,
    instance_before_sha256=digest(allocated[2]/'instance_before.json') if allocated else None,instance_after_sha256=digest(allocated[2]/'instance_after.json') if allocated else None))
  except BaseException as exc:
   write(root/'UNRESOLVED_ALLOCATION.json',dict(error=str(exc),requested_names=requests,utc=utcnow(),provider_caps_remain_active=True));raise
 if error is not None or not archive:raise RuntimeError('Replication stopped or unresolved; preserve evidence before further work')
 write(root/'completed.json',dict(source_commit=source['source_commit'],archive_sha256=digest(root/'results.tar.gz'),planning_usd=total,fresh_test_outcomes_inspected=False))
 print('REPLICATION_ARCHIVE_READY_GPU_STOPPED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(json.loads(Path(a.config).read_text()))
