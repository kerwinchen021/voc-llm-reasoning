"""One bounded fixed-recipe representation attempt, with a registered branch."""
from datetime import datetime,timezone
from pathlib import Path
import json,os,shutil,subprocess,time
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import evaluation_size
from scripts.paired_repair_design import ART,REGISTRY,PREVIOUS

ROOT=Path('outputs/paired-repair')


def finish(status,**extra):
    runner.write('completed.json',dict(status=status,finished_at_utc=datetime.now(timezone.utc).isoformat(),
        test_outcomes_used_for_selection=False,further_stage_started=False,**extra))


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT;plan=json.loads(Path('EXECUTION_PLAN.json').read_text())
    registration=json.loads((ART/'REGISTRATION.json').read_text());reg=json.loads(REGISTRY.read_text())
    require(plan['project_total_limit_usd']==80. and not plan['allowance_reset']
        and plan['guest_deadline_epoch']<=plan['provider_deadline_epoch']-600,'Wrong cumulative protection')
    for name,sha in registration['runtime_input_sha256'].items():require(digest(name)==sha,'Registered repair runtime/input changed')
    for name,sha in reg['cohort_sha256'].items():require(digest(REGISTRY.parent/name)==sha,'Changed prospective bank')
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    require(hardware.startswith('NVIDIA L4,') and '\n' not in hardware,'Wrong accelerator')
    runner.write('hardware.json',dict(nvidia_smi=hardware));runner.write('study-plan.json',plan)
    py='/opt/voc-pilot/.venv-vllm0112/bin/python';package=PREVIOUS/'run/training'
    seconds=min(2100,runner.remaining()-6000);require(seconds>600,'Insufficient protected initial fitting time')
    runner.required('fit-short',[py,'-u','-m','scripts.train_paired_repair_lora','--package',str(package),'--output',str(ROOT/'round-short'),'--deadline',str(time.time()+seconds)],seconds)
    chosen=ROOT/'round-short';report=json.loads((chosen/'PRIMARY_LOCK.json').read_text());branch='short'
    if not report['engineering_gate_passed']:
        # Reserve a complete refit and timing/at-least32-question route. If
        # those do not fit, archive the real failed attempt rather than tuning.
        if runner.remaining()<13000:
            finish('training_gate_failed_no_safe_augmentation_window',fresh_questions=0,selected_branch=None);return
        os.environ['VOC_COLLECTION_DEADLINE']=str(int(time.time()+4000))
        runner.required('augment-long',[py,'-u','-m','scripts.augment_long_repair_labels','--package',str(package),
            '--config','configs/paired_repair_train128.json','--output',str(ROOT/'training-long')],4000)
        seconds=min(2100,runner.remaining()-6000);require(seconds>600,'No safe refitting window')
        runner.required('fit-long',[py,'-u','-m','scripts.train_paired_repair_lora','--package',str(ROOT/'training-long'),
            '--output',str(ROOT/'round-long'),'--deadline',str(time.time()+seconds)],seconds)
        chosen=ROOT/'round-long';report=json.loads((chosen/'PRIMARY_LOCK.json').read_text());branch='long'
        if not report['engineering_gate_passed']:
            finish('training_gate_failed',fresh_questions=0,selected_branch=None);return
    shutil.copytree(chosen,ROOT/'model')
    report['primary_configuration']='Qwen/Qwen3-0.6B::PairedRepair_tokens_price_'+f"{report['primary_price']:g}"+'_batch_8'
    (ROOT/'model/PRIMARY_LOCK.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fixed={name:digest(ROOT/'model'/name) for name in ('final/controller.json','final/adapter_and_head.safetensors','PRIMARY_LOCK.json','mean-gains.json')}
    for name in fixed:(ROOT/'model'/name).chmod(0o444)
    runner.write('GAIN_MODEL_FREEZE.json',dict(sha256=fixed,selected_branch=branch,utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False))
    runner.required('shared-backbone-check',[py,'-u','-m','scripts.verify_repair_shared_backbone','--model',str(ROOT/'model'),
        '--package',str(package),'--output',str(ROOT/'SHARED_BACKBONE_CHECK.json')],180)
    os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-3500)
    runner.required('calibration',[py,'-u','-m','scripts.measure_paired_repair','--config','configs/paired_repair_cal32.json',
        '--output',str(ROOT/'calibration'),'--model',str(ROOT/'model'),'--role','calibration'],min(900,runner.remaining()-4500))
    runner.required('calibrate-resources',[py,'-u','-m','scripts.calibrate_dense_stop','--package',str(ROOT/'calibration'),'--model',str(ROOT/'model')],120)
    fixed['resource-model.json']=digest(ROOT/'model/resource-model.json');(ROOT/'model/resource-model.json').chmod(0o444)
    runner.write('MODEL_FREEZE.json',dict(sha256=fixed,selected_branch=branch,utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False))
    runner.required('timing8',[py,'-u','-m','scripts.measure_paired_repair','--config','configs/paired_repair_timing8.json',
        '--output',str(ROOT/'timing8'),'--model',str(ROOT/'model'),'--role','timing'],min(2400,runner.remaining()-1200))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete repair timing')
    seconds_left=runner.remaining();n=evaluation_size(timing['wall_s'],seconds_left)
    runner.write('EVALUATION_LOCK.json',dict(questions=n,timing_seconds=timing['wall_s'],remaining_seconds=seconds_left,basis=reg['evaluation_rule']))
    if n:
        os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-600)
        runner.required('test',[py,'-u','-m','scripts.measure_paired_repair','--config',f'configs/paired_repair_test{n}.json',
            '--output',str(ROOT/'test'),'--model',str(ROOT/'model'),'--role','test'],runner.remaining()-300)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete repair independent measurement')
    require(all(digest(ROOT/'model'/name)==sha for name,sha in fixed.items()),'Selected repair model changed')
    finish('complete' if n else 'training_calibration_timing_only',fresh_questions=n,selected_branch=branch,model_sha256=fixed)
    print('PAIRED_REPAIR_COMPLETE_ARCHIVE_AND_STOP',flush=True)


if __name__=='__main__':main()
