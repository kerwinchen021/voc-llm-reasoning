"""Delete only the two backed-up stopped study VMs and their shared image."""
from __future__ import annotations
import argparse,json,subprocess,time
from pathlib import Path
from scripts.audit_compare_study import digest,require
from scripts.cleanup_advantage_resources import pushed_bytes
from scripts.global_gpu_search import Cloud,write,utcnow

def cleanup(config_a,config_b,results_commit):
 require(subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='panfeng-jiang','Wrong branch')
 remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
 require(remote==results_commit,'Push exact final results and README before cleanup')
 public_a=Path('artifacts/advantage-voc-20261112');public_b=Path('artifacts/advantage-replication-20261112')
 cloud=Cloud(config_b);private=Path(config_b['output']);evidence={};studies=[]
 def record(name,obj):
  path=private/('cleanup_'+name+'.json')
  if path.exists():require(json.loads(path.read_text())==obj,'A cleanup identity snapshot changed')
  else:write(path,obj)
  evidence[path.name]=digest(path)
 for public,cfg,label in [(public_a,config_a,'A'),(public_b,config_b,'B')]:
  allocation=json.loads((public/'FINAL_ALLOCATION.json').read_text());valid=json.loads((public/'RESULTS_VALIDATION.json').read_text());imp=json.loads((public/'IMPORT_FULL.json').read_text())
  require(allocation['status']=='closed_gpu_stopped_archive_verified' and valid['status']=='passed' and valid['png_visual_qa_confirmed'],'Incomplete stopped validated study')
  require(digest(Path(cfg['output'])/'results.tar.gz')==allocation['archive_sha256'],'Local opaque archive changed')
  for name,sha in imp['imported_raw_sha256'].items():
   path=public/'run'/name;require(digest(path)==sha,'Raw study bytes changed');pushed_bytes(results_commit,path)
  for name,sha in valid['files'].items():
   path=public/name;require(digest(path)==sha,'Validated result changed');pushed_bytes(results_commit,path)
  pushed_bytes(results_commit,public/'RESULTS_VALIDATION.json')
  before_paths=list(Path(cfg['output']).glob('attempt-*/instance_before.json'));require(len(before_paths)==1,'Unknown allocation count')
  original_vm=json.loads(before_paths[0].read_text());require(digest(before_paths[0])==allocation['private_evidence_sha256']['instance_before.json'],'Allocation proof changed')
  studies.append((public,cfg,allocation,original_vm,label))
 pushed_bytes(results_commit,Path('README.md'))
 total=json.loads((public_b/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd'];require(total<=70.,'Carried cap failed')
 originals=json.loads((Path(config_a['output'])/'fleet_before.json').read_text())
 require(len(originals)==2,'Unexpected original resource set')
 source=json.loads((Path(config_a['output'])/'source_disk_before.json').read_text());image_name='voc-adv-env-20261112'
 image_snap=private/'cleanup_image_before.json'
 images=cloud.read(['compute','images','list']);matches=[v for v in images if v['name']==image_name]
 if matches:
  require(len(matches)==1 and matches[0]['sourceDisk']==source['selfLink'],'Unknown shared image')
  image=matches[0];record('image_before',image)
 else:
  require(image_snap.exists(),'Shared image absent without a cleanup snapshot');image=json.loads(image_snap.read_text());evidence[image_snap.name]=digest(image_snap)
 def verify_originals(fleet,disks):
  for old in originals:
   rows=[v for v in fleet if v['id']==old['id']];require(len(rows)==1,'An original VM disappeared');now=rows[0]
   require(now['status']==old['status']=='TERMINATED' and now.get('lastStartTimestamp')==old.get('lastStartTimestamp')
    and [d['source'] for d in now['disks']]==[d['source'] for d in old['disks']],'An original stopped VM changed')
   for d in old['disks']:
    rows=[v for v in disks if v['selfLink']==d['source']]
    require(len(rows)==1 and rows[0]['sizeGb']=='100' and rows[0].get('users')==[old['selfLink']],'An original disk changed')
    if rows[0]['selfLink']==source['selfLink']:require(rows[0]['id']==source['id'],'Original source disk changed identity')
 fleet=cloud.read(['compute','instances','list']);disks=cloud.read(['compute','disks','list']);verify_originals(fleet,disks)
 require(all(v['status']=='TERMINATED' for v in fleet),'A GPU is still running')
 require(not cloud.read(['compute','operations','list','--filter=status!=DONE']),'Wait for pending operations')
 for public,cfg,allocation,old,label in studies:
  vm,zone=allocation['vm'],allocation['zone'];require(vm.startswith('voc-adv-' if label=='A' else 'voc-rep-') and all(v['id']!=old['id'] for v in originals),'Wrong cleanup scope')
  rows=[v for v in fleet if v['name']==vm]
  if not rows:
   require((private/('cleanup_'+label+'_vm_before.json')).exists(),'VM absent without prior cleanup proof');continue
  now=rows[0];require(now['id']==old['id'] and now['status']=='TERMINATED' and now['lastStopTimestamp']==allocation['provider_stop_utc']
   and len(now['disks'])==1 and now['disks'][0]['boot'] and now['disks'][0]['autoDelete'],'Wrong stopped temporary VM')
  disk=next(v for v in disks if v['selfLink']==now['disks'][0]['source'])
  require(disk['sourceImage']==image['selfLink'] and str(disk['sourceImageId'])==str(image['id']),'Temporary boot disk is not from the shared study image')
  record(label+'_vm_before',now);record(label+'_disk_before',disk)
  result=cloud.command(['compute','instances','delete',vm,'--zone='+zone],private/('cleanup_delete_'+label));require(result.returncode==0,'Temporary VM delete failed')
  for retry in range(7):
   fleet=cloud.read(['compute','instances','list']);disks=cloud.read(['compute','disks','list'])
   if not any(v['id']==old['id'] for v in fleet) and not any(v['id']==disk['id'] for v in disks):break
   time.sleep(5)
  require(not any(v['id']==old['id'] for v in fleet) and not any(v['id']==disk['id'] for v in disks),'Temporary VM or boot disk remains')
 if matches:
  result=cloud.command(['compute','images','delete',image_name],private/'cleanup_delete_shared_image');require(result.returncode==0,'Shared image delete failed')
 images=cloud.read(['compute','images','list']);require(not any(v['id']==image['id'] or v['name']==image_name for v in images),'Shared image remains')
 fleet=cloud.read(['compute','instances','list']);disks=cloud.read(['compute','disks','list']);verify_originals(fleet,disks)
 pending=cloud.read(['compute','operations','list','--filter=status!=DONE']);addresses=cloud.read(['compute','addresses','list']);routers=cloud.read(['compute','routers','list'])
 require(len(fleet)==2 and len(disks)==2 and not pending and all(v['status']=='TERMINATED' for v in fleet)
  and not any(v['name'].startswith(('voc-adv-','voc-rep-')) for v in addresses+routers),'Reconcile remaining temporary resources')
 for name,value in [('fleet_after',fleet),('disks_after',disks),('images_after',images),('pending_after',pending),('addresses_after',addresses),('routers_after',routers)]:record(name,value)
 common=dict(status='temporary_resources_deleted_originals_preserved',verified_at_utc=utcnow(),results_pushed_commit=results_commit,
  deleted_temporary_vms=[s[2]['vm'] for s in studies],deleted_environment_image=image_name,
  remaining_instances=[dict(name=v['name'],zone=v['zone'].split('/')[-1],status=v['status']) for v in fleet],
  remaining_disks=[dict(name=v['name'],zone=v['zone'].split('/')[-1],size_gb=int(v['sizeGb'])) for v in disks],
  original_instances_restarted=False,original_disks_preserved=True,retained_disks_have_storage_charges=True,running_instances=0,pending_operations=0,
  pilot_network_residue=False,new_stage_started=False,closed_cumulative_conservative_planning_usd=total,invoice_claim=False,private_provider_evidence_sha256=evidence)
 for public,cfg,allocation,old,label in studies:
  write(public/'CLEANUP_VERIFIED.json',{**common,'deleted_vm':allocation['vm'],'deleted_zone':allocation['zone'],'auto_deleted_boot_disk':allocation['vm'],'archive_sha256':allocation['archive_sha256']})
 return common

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config-a',required=True);p.add_argument('--config-b',required=True);p.add_argument('--results-commit',required=True);a=p.parse_args()
 r=cleanup(json.loads(Path(a.config_a).read_text()),json.loads(Path(a.config_b).read_text()),a.results_commit);print(json.dumps({k:r[k] for k in ('status','running_instances','closed_cumulative_conservative_planning_usd')}))
