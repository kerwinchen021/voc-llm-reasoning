"""Reproduce all B64 choices/grades and verify unchanged frozen A64 parameters."""
import argparse,json,hashlib,subprocess,math
from pathlib import Path
import pyarrow.parquet as pq
from scripts.advantage_replication_design import ART,PARENT,REGISTRY,ENCODER
from scripts.audit_advantage_voc import measurement
from scripts.audit_joint_v2 import checkpoint_pairing
from scripts.audit_compare_study import digest,require
from scripts.import_advantage_archive import seal_paths
from scripts.cost_latency_metrics import summarize_batches
from scripts.global_gpu_profiles import verify
from scripts.verify_resource_prices import utc
from scripts.train_restart_risk import cached
from voc_controller.pipeline import read_jsonl

def audit(root,seal,train_path,test_path):
 root=Path(root);public=root.parent;reg=json.loads(REGISTRY.read_text());parent=json.loads((PARENT/'AUDIT.json').read_text())
 require(parent['status']=='passed' and reg['parent_audit_sha256']==digest(PARENT/'AUDIT.json') and not reg['training_performed'],'Parent training audit changed')
 commit=(public/'EXECUTED_SOURCE_COMMIT').read_text().strip();proof=json.loads((public/'IMPORT_FULL.json').read_text())
 require(proof['choice_seal_commit']==seal,'Unsealed replication outcomes')
 for name,sha in proof['imported_raw_sha256'].items():require(digest(root/name)==sha,'Raw B64 bytes changed')
 for p in seal_paths(public):require(hashlib.sha256(subprocess.check_output(['git','show',seal+':'+p.as_posix()])).hexdigest()==digest(p),'Sealed B64 model/choices changed')
 for path,sha in reg['inference_helper_sha256'].items():
  require(digest(path)==sha and hashlib.sha256(subprocess.check_output(['git','show',commit+':'+path])).hexdigest()==sha,'Frozen inference engine changed')
 for path,sha in reg['encoder_sha256'].items():require(digest(path)==sha,'Upstream encoder changed')
 for name,sha in reg['model_sha256'].items():require(digest(root/'model'/name)==digest(PARENT/'run/model'/name)==sha,'Model was retrained or changed')
 entry=json.loads((root/'REPLICATION_ENTRYPOINT.json').read_text())
 require(entry['source_commit']==commit and entry['registry_sha256']==digest(REGISTRY) and not entry['training_performed'] and not entry['parameters_changed']
  and entry['engine_source_sha256']==digest('scripts/measure_advantage_voc.py')
  and entry['entrypoint_source_sha256']==hashlib.sha256(subprocess.check_output(['git','show',commit+':scripts/measure_advantage_replication.py'])).hexdigest(),'Registry entrypoint binding differs')
 for label,path in [('train',train_path),('test',test_path)]:require(digest(path)==reg['source_parquet_sha256'][label],'Official snapshot changed')
 original=read_jsonl('examples/cohorts/advantage-voc-20261112/test192.jsonl');bank=read_jsonl(REGISTRY.parent/'test64.jsonl')
 require(bank==original[64:128] and not {r['id'] for r in bank}&set(json.loads((PARENT/'run/test/manifest.json').read_text())['dataset']['ids']),'Replication question selection changed or overlaps A64')
 new=json.loads((PARENT/'run/training/new-training-items.json').read_text());keys={r['question_key'] for r in cached()+new}
 models={k:json.loads(p.read_text()) for k,p in dict(head=root/'model/head.json',cost=root/'model/resource-model.json',primary=root/'model/PRIMARY_LOCK.json',previous=ENCODER/'controller.json',previous_cost=ENCODER/'resource-model.json').items()}
 official={'train':pq.read_table(train_path).to_pylist(),'test':pq.read_table(test_path).to_pylist()}
 batches,test=measurement(root,'test',models,official,keys,registry_path=REGISTRY,source_commit=commit)
 freeze=json.loads((root/'MODEL_FREEZE.json').read_text());manifest=json.loads((root/'test/manifest.json').read_text());done=json.loads((root/'completed.json').read_text())
 original_manifest=json.loads((PARENT/'run/test/manifest.json').read_text())
 require(manifest['model']['versions']==original_manifest['model']['versions']
  and manifest['run_config']['sampling']==original_manifest['run_config']['sampling']
  and json.loads((root/'hardware.json').read_text())['nvidia_smi'].startswith('NVIDIA L4,'),'Changed replication runtime or sampling')
 require(freeze['sha256']==reg['model_sha256']==done['model_sha256'] and utc(freeze['frozen_at_utc'])<utc(manifest['started_at_utc'])
  and not freeze['fresh_generation_started'] and done['status']=='complete' and done['fresh_questions']==64 and not done['training_performed']
  and (root/'exit_code.txt').read_text().strip()=='0','Incomplete or unfrozen replication')
 price=json.loads((public/'ACTIVE_PRICE.json').read_text());snap=json.loads((public/'PRICE_SNAPSHOT.json').read_text());require(verify(snap,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,'Regional price differs')
 allocation=json.loads((public/'FINAL_ALLOCATION.json').read_text());plan=json.loads((root/'study-plan.json').read_text())
 seconds=math.ceil((utc(allocation['provider_stop_utc'])-utc(allocation['provider_start_utc'])).total_seconds())
 total=allocation['prior_closed_planning_usd']+.3+allocation['failed_request_reserve_usd']+seconds*allocation['hourly_guard_usd']/3600
 require(allocation['status']=='closed_gpu_stopped_archive_verified' and seconds==allocation['rounded_allocated_seconds'] and abs(total-allocation['closed_cumulative_conservative_planning_usd'])<1e-9
  and total<=70. and not plan['allowance_reset'] and plan['source_commit']==commit and plan['guest_deadline_epoch']<=plan['provider_deadline_epoch']-600
  and utc(done['finished_at_utc']).timestamp()<=plan['guest_deadline_epoch'] and allocation['archive_sha256']==proof['archive_sha256'],'Carried cap, archive or protected deadline failed')
 return dict(status='passed',fixture_only=False,raw_files_rewritten=False,source_sha256=digest(__file__),source_commit=commit,
  test={**test,'role':'independent_frozen_replication_B64'},price=price,summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour']),
  primary_configuration=reg['primary_configuration'],primary_baseline=reg['primary_baseline'],secondary_baselines=parent['secondary_baselines'],
  choice_seal_commit=seal,checkpoint_pairing=checkpoint_pairing(batches,reg['primary_configuration'],reg['primary_baseline']),
  training_reused_without_refit=True,parent_training_audit_sha256=digest(PARENT/'AUDIT.json'),closed_allocation_sha256=digest(public/'FINAL_ALLOCATION.json'),
  scope='Separate fixed64 unused-question replication of identical A64 models/22 configurations. A64-informed decision to replicate; A64 stays primary and no adaptive pooled significance claim is made.')

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','choice-seal','train','test','output'):p.add_argument('--'+k,required=True)
 a=p.parse_args();r=audit(a.root,a.choice_seal,a.train,a.test);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status=r['status'],test=r['test'])))
