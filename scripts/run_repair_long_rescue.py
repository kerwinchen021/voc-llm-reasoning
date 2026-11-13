"""One protected missing-context completion, identical refit, then fixed gate."""
from datetime import datetime,timezone
from pathlib import Path
import json,os,shutil,subprocess,time
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import evaluation_size
from scripts.paired_repair_design import REGISTRY,PREVIOUS

ART=Path('artifacts/repair-long-rescue-20261113')
PARENT=Path('artifacts/paired-repair-20261113/run')
ROOT=Path('outputs/repair-long-rescue')


def finish(status,**extra):
    runner.write('completed.json',dict(status=status,finished_at_utc=datetime.now(timezone.utc).isoformat(),
        test_outcomes_used_for_selection=False,further_stage_started=False,parent_short_models_reused=5,new_long_models_trained=5,**extra))


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT;execution=json.loads(Path('EXECUTION_PLAN.json').read_text())
    reg=json.loads((ART/'REGISTRATION.json').read_text())
    require(execution['project_total_limit_usd']==80. and not execution['allowance_reset']
        and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Wrong cumulative protection')
    for p,sha in reg['runtime_input_sha256'].items():require(digest(p)==sha,'Recovery runtime/input changed')
    require(not (PARENT/'test').exists() and not (PARENT/'calibration').exists(),'Only pre-evaluation collection timeout is recoverable')
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    require(hardware.startswith('NVIDIA L4,') and '\n' not in hardware,'Wrong accelerator')
    runner.write('hardware.json',dict(nvidia_smi=hardware));runner.write('study-plan.json',execution)
    short=json.loads((PARENT/'round-short/PRIMARY_LOCK.json').read_text());require(not short['engineering_gate_passed'],'Do not replace a passing parent')
    shutil.copytree(PARENT/'round-short',ROOT/'round-short')
    runner.write('REUSED_SHORT_MODELS.json',dict(parent=str(PARENT/'round-short'),new_training=False,
        sha256={str(p.relative_to(PARENT/'round-short')):digest(p) for p in (PARENT/'round-short').rglob('*') if p.is_file()}))
    py='/opt/voc-pilot/.venv-vllm0112/bin/python';package=PREVIOUS/'run/training'
    seconds=min(1500,runner.remaining()-2400);require(seconds>=300,'No safe missing-context/refit window')
    os.environ['VOC_COLLECTION_DEADLINE']=str(int(time.time()+seconds))
    runner.required('recover-long',[py,'-u','-m','scripts.resume_long_repair_labels','--package',str(package),
        '--parent',str(PARENT/'training-long'),'--config','configs/paired_repair_train128.json','--output',str(ROOT/'training-long')],seconds)
    seconds=min(2100,runner.remaining()-600);require(seconds>=1400,'No complete fixed-recipe refit fits')
    runner.required('fit-long',[py,'-u','-m','scripts.train_paired_repair_lora','--package',str(ROOT/'training-long'),
        '--output',str(ROOT/'round-long'),'--deadline',str(time.time()+seconds)],seconds)
    report=json.loads((ROOT/'round-long/PRIMARY_LOCK.json').read_text())
    if not report['engineering_gate_passed']:
        finish('training_gate_failed',fresh_questions=0,selected_branch=None);return
    shutil.copytree(ROOT/'round-long',ROOT/'model')
    report['primary_configuration']='Qwen/Qwen3-0.6B::PairedRepair_tokens_price_'+f"{report['primary_price']:g}"+'_batch_8'
    (ROOT/'model/PRIMARY_LOCK.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fixed={name:digest(ROOT/'model'/name) for name in ('final/controller.json','final/adapter_and_head.safetensors','PRIMARY_LOCK.json','mean-gains.json')}
    for name in fixed:(ROOT/'model'/name).chmod(0o444)
    runner.write('GAIN_MODEL_FREEZE.json',dict(sha256=fixed,selected_branch='long',utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False))
    if runner.remaining()<6000:
        finish('training_gate_passed_no_complete_serving_window',fresh_questions=0,selected_branch='long',model_sha256=fixed);return
    runner.required('shared-backbone-check',[py,'-u','-m','scripts.verify_repair_shared_backbone','--model',str(ROOT/'model'),
        '--package',str(package),'--output',str(ROOT/'SHARED_BACKBONE_CHECK.json')],180)
    os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-3500)
    runner.required('calibration',[py,'-u','-m','scripts.measure_paired_repair','--config','configs/paired_repair_cal32.json',
        '--output',str(ROOT/'calibration'),'--model',str(ROOT/'model'),'--role','calibration'],min(900,runner.remaining()-4500))
    runner.required('calibrate-resources',[py,'-u','-m','scripts.calibrate_dense_stop','--package',str(ROOT/'calibration'),'--model',str(ROOT/'model')],120)
    fixed['resource-model.json']=digest(ROOT/'model/resource-model.json');(ROOT/'model/resource-model.json').chmod(0o444)
    runner.write('MODEL_FREEZE.json',dict(sha256=fixed,selected_branch='long',utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False))
    runner.required('timing8',[py,'-u','-m','scripts.measure_paired_repair','--config','configs/paired_repair_timing8.json',
        '--output',str(ROOT/'timing8'),'--model',str(ROOT/'model'),'--role','timing'],min(2400,runner.remaining()-1200))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete recovery timing')
    left=runner.remaining();n=evaluation_size(timing['wall_s'],left)
    runner.write('EVALUATION_LOCK.json',dict(questions=n,timing_seconds=timing['wall_s'],remaining_seconds=left,
        basis=json.loads(REGISTRY.read_text())['evaluation_rule']))
    if n:
        os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-600)
        runner.required('test',[py,'-u','-m','scripts.measure_paired_repair','--config',f'configs/paired_repair_test{n}.json',
            '--output',str(ROOT/'test'),'--model',str(ROOT/'model'),'--role','test'],runner.remaining()-300)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete recovery independent evaluation')
    require(all(digest(ROOT/'model'/name)==sha for name,sha in fixed.items()),'Selected model changed')
    finish('complete' if n else 'training_calibration_timing_only',fresh_questions=n,selected_branch='long',model_sha256=fixed)


if __name__=='__main__':main()
