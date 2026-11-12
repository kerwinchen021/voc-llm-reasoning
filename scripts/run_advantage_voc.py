"""One guarded data acquisition, CPU contrast fit and immutable confirmation."""
from datetime import datetime, timezone
import json,os,time,subprocess
from pathlib import Path
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require
from scripts.advantage_design import ART,REGISTRY,evaluation_size,ENCODER
ROOT=Path('outputs/advantage-voc')


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    execution=json.loads(Path('EXECUTION_PLAN.json').read_text());reg=json.loads(REGISTRY.read_text())
    require(execution['project_total_limit_usd']==70 and not execution['allowance_reset']
        and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Wrong cumulative guard')
    for name,sha in reg['cohort_sha256'].items():require(digest(REGISTRY.parent/name)==sha,'Registered bank changed')
    for name,sha in reg['config_sha256'].items():require(digest(name)==sha,'Registered configuration changed')
    for name,sha in reg['fitting_input_sha256'].items():require(digest(name)==sha,'Frozen upstream fitting input changed')
    price=json.loads((ART/'ACTIVE_PRICE.json').read_text());smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    require(smi.startswith('NVIDIA L4,') and '\n' not in smi and price['gpu_cpu_memory_usd_per_hour']<=execution['hourly_guard_usd'],'Wrong GPU/rate')
    runner.write('hardware.json',dict(nvidia_smi=smi));runner.write('study-plan.json',{**execution,'registry_sha256':digest(REGISTRY),'fresh_outcomes_used_for_training':False})
    py='/opt/voc-pilot/.venv-vllm0112/bin/python';os.environ['VOC_COLLECTION_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-7500)
    runner.required('collect',[py,'-u','-m','scripts.collect_advantage','--config','configs/advantage_train256.json','--output',str(ROOT/'training')],runner.remaining()-7500)
    runner.required('fit',[py,'-u','-m','scripts.train_advantage_voc','--package',str(ROOT/'training'),'--output',str(ROOT/'model'),'--deadline',str(time.time()+1500)],min(1800,runner.remaining()-6000))
    freeze={name:digest(ROOT/'model'/name) for name in ('head.json','resource-model.json','PRIMARY_LOCK.json')}
    runner.write('MODEL_FREEZE.json',dict(sha256=freeze,frozen_at_utc=datetime.now(timezone.utc).isoformat(),fresh_generation_started=False))
    for name in freeze:(ROOT/'model'/name).chmod(0o444)
    runner.required('timing8',[py,'-u','-m','scripts.measure_advantage_voc','--config','configs/advantage_timing8.json','--output',str(ROOT/'timing8'),'--model',str(ROOT/'model'),'--role','timing'],min(1200,runner.remaining()-900))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete training-side timing')
    n=evaluation_size(timing['wall_s'],runner.remaining())
    runner.write('EVALUATION_LOCK.json',dict(questions=n,timing_seconds=timing['wall_s'],remaining_seconds=runner.remaining(),basis='Time-only prospective192/128/64 rule; no fresh answers used.'))
    if n:
        runner.required('test',[py,'-u','-m','scripts.measure_advantage_voc','--config',f'configs/advantage_test{n}.json','--output',str(ROOT/'test'),'--model',str(ROOT/'model'),'--role','test'],runner.remaining()-300)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete official-test confirmation')
    require(all(digest(ROOT/'model'/name)==sha for name,sha in freeze.items()),'Frozen head changed')
    require(digest(ENCODER/'adapter_and_head.safetensors')==reg['fitting_input_sha256'][str(ENCODER/'adapter_and_head.safetensors')],'Frozen encoder changed')
    runner.write('completed.json',dict(status='complete' if n else 'training_and_timing_only',fresh_questions=n,model_sha256=freeze,
        further_stage_started=False,finished_at_utc=datetime.now(timezone.utc).isoformat()))
    print('ADVANTAGE_VOC_FINISHED_ARCHIVE_AND_STOP',flush=True)


if __name__=='__main__':main()
