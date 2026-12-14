"""One evaluation-only fresh endpoint; no fitting, retuning or extension."""
import json,os,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone
from scripts import run_gain_study as runner
from scripts.advantage_replication_design import ART,PARENT,REGISTRY,ROOT
from scripts.audit_compare_study import digest,require

def main():
 ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT;reg=json.loads(REGISTRY.read_text());execution=json.loads(Path('EXECUTION_PLAN.json').read_text())
 require(execution['project_total_limit_usd']==70. and not execution['allowance_reset'] and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Invalid carried cap')
 for path,sha in reg['config_sha256'].items():require(digest(path)==sha,'Config changed')
 require(digest(REGISTRY.parent/'test64.jsonl')==reg['cohort_sha256']['test64.jsonl'],'New cohort changed')
 (ROOT/'model').mkdir()
 for name,sha in reg['model_sha256'].items():
  source=PARENT/'run/model'/name;require(digest(source)==sha,'Parent model changed');shutil.copyfile(source,ROOT/'model'/name);(ROOT/'model'/name).chmod(0o444)
 runner.write('MODEL_FREEZE.json',dict(sha256=reg['model_sha256'],frozen_at_utc=datetime.now(timezone.utc).isoformat(),fresh_generation_started=False,inherited_from=str(PARENT)))
 runner.write('EVALUATION_LOCK.json',dict(questions=64,remaining_seconds=runner.remaining(),basis='Fixed prospective replication64; parameters and historical A64 timing locked before allocation. No outcome-based resizing.'))
 runner.write('study-plan.json',execution);runner.write('hardware.json',dict(nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()))
 py='/opt/voc-pilot/.venv-vllm0112/bin/python'
 runner.required('test',[py,'-u','-m','scripts.measure_advantage_replication','--config','configs/advantage_replication_test64.json','--output',str(ROOT/'test'),'--model',str(ROOT/'model')],runner.remaining()-180)
 require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete replication')
 require(all(digest(ROOT/'model'/name)==sha for name,sha in reg['model_sha256'].items()),'Model changed during replication')
 runner.write('completed.json',dict(status='complete',fresh_questions=64,model_sha256=reg['model_sha256'],training_performed=False,further_stage_started=False,finished_at_utc=datetime.now(timezone.utc).isoformat()))
 print('ADVANTAGE_REPLICATION_FINISHED_ARCHIVE_AND_STOP',flush=True)

if __name__=='__main__':main()
