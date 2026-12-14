"""One protected retrain and complete64-question confirmation attempt."""
from datetime import datetime,timezone
import json,os,time,subprocess
from pathlib import Path
from scripts import run_gain_study as runner
from scripts.audit_compare_study import require,digest
from scripts.restart_risk_design import ART,REGISTRY
ROOT=Path('outputs/restart-risk')

def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    execution=json.loads(Path('EXECUTION_PLAN.json').read_text());reg=json.loads(REGISTRY.read_text())
    require(execution['new_stage_allowance_usd']==4 and not execution['allowance_reset'] and not execution['further_stage_authorized'] and execution['provider_deadline_epoch']-execution['provider_start_epoch']<=10680 and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Invalid new USD4 protection')
    for file,sha in reg['cohort_sha256'].items():require(digest(REGISTRY.parent/file)==sha,'Registered bank changed')
    for file,sha in reg['config_sha256'].items():require(digest(file)==sha,'Registered configuration changed')
    price=json.loads((ART/'ACTIVE_PRICE.json').read_text());smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    require(smi.startswith('NVIDIA L4,') and '\n' not in smi and price['gpu_cpu_memory_usd_per_hour']<=execution['hourly_guard_usd'],'Unexpected GPU or price')
    runner.write('hardware.json',dict(nvidia_smi=smi,price_sha256=digest(ART/'ACTIVE_PRICE.json')));runner.write('study-plan.json',{**execution,'registry_sha256':digest(REGISTRY),'fresh_outcomes_used_for_training':False})
    py='/opt/voc-pilot/.venv-vllm0112/bin/python'
    runner.required('fit',[py,'-u','-m','scripts.train_restart_risk','--output',str(ROOT/'model'),'--gpu-rate',str(price['gpu_usd_per_hour']),'--deadline',str(min(time.time()+1700,int(os.environ['VOC_DEADLINE_EPOCH'])-3300))],min(1800,runner.remaining()-3300))
    freeze={name:digest(ROOT/'model'/name) for name in ('controller.json','adapter_and_head.safetensors','resource-model.json','PRIMARY_LOCK.json')}
    runner.write('MODEL_FREEZE.json',dict(sha256=freeze,frozen_at_utc=datetime.now(timezone.utc).isoformat(),fresh_generation_started=False))
    for name in freeze:(ROOT/'model'/name).chmod(0o444)
    runner.required('timing8',[py,'-u','-m','scripts.measure_restart_risk','--config','configs/restart_risk_timing8.json','--output',str(ROOT/'timing8'),'--model',str(ROOT/'model'),'--role','timing'],min(1200,runner.remaining()-900))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete training-side timing')
    estimate=1.25*timing['wall_s']*8+300;run_test=estimate<=runner.remaining()-300
    runner.write('EVALUATION_LOCK.json',dict(questions=64 if run_test else 0,estimated_seconds=estimate,remaining_seconds=runner.remaining(),basis='Training-bank timing only; no fresh answers used.'))
    if run_test:
        runner.required('test64',[py,'-u','-m','scripts.measure_restart_risk','--config','configs/restart_risk_test64.json','--output',str(ROOT/'test64'),'--model',str(ROOT/'model'),'--role','test'],runner.remaining()-300)
        require(json.loads((ROOT/'test64/manifest.json').read_text())['status']=='complete','Incomplete fresh evaluation')
    require(all(digest(ROOT/'model'/name)==sha for name,sha in freeze.items()),'Frozen model changed')
    runner.write('completed.json',dict(status='complete' if run_test else 'training_and_calibration_only',fresh_questions=64 if run_test else 0,model_sha256=freeze,further_stage_started=False,finished_at_utc=datetime.now(timezone.utc).isoformat()))
    print('RESTART_RISK_FINISHED_ARCHIVE_AND_STOP',flush=True)

if __name__=='__main__':main()
