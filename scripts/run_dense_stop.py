"""One bounded paired-label, fitting, calibration and35-setting study."""
from datetime import datetime,timezone
from pathlib import Path
import json,os,subprocess,time
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import ART,REGISTRY,evaluation_size

ROOT=Path('outputs/dense-stop')


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    execution=json.loads(Path('EXECUTION_PLAN.json').read_text());reg=json.loads(REGISTRY.read_text())
    registration=json.loads((ART/'REGISTRATION.json').read_text())
    for name,sha in registration['runtime_source_sha256'].items():require(digest(name)==sha,'Registered runtime changed')
    require(execution['project_total_limit_usd']==80. and not execution['allowance_reset']
        and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Wrong cumulative protection')
    for name,sha in reg['cohort_sha256'].items():require(digest(REGISTRY.parent/name)==sha,'Registered bank changed')
    for name,sha in {**reg['config_sha256'],**reg['fitting_input_sha256']}.items():require(digest(name)==sha,'Registered input changed')
    smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    require(smi.startswith('NVIDIA L4,') and '\n' not in smi,'Wrong GPU')
    runner.write('hardware.json',dict(nvidia_smi=smi));runner.write('study-plan.json',execution)
    py='/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['VOC_COLLECTION_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-9500)
    runner.required('collect',[py,'-u','-m','scripts.collect_dense_stop','--config','configs/dense_stop_train128.json','--output',str(ROOT/'training')],runner.remaining()-9500)
    runner.required('fit',[py,'-u','-m','scripts.train_dense_stop','--package',str(ROOT/'training'),'--output',str(ROOT/'model'),'--deadline',str(time.time()+2100)],min(2100,runner.remaining()-7000))
    fixed={name:digest(ROOT/'model'/name) for name in ('head.json','mean-gains.json','PRIMARY_LOCK.json')}
    for name in fixed:(ROOT/'model'/name).chmod(0o444)
    runner.write('GAIN_MODEL_FREEZE.json',dict(sha256=fixed,utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False))
    os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-3500)
    runner.required('calibration',[py,'-u','-m','scripts.measure_dense_stop','--config','configs/dense_stop_cal32.json','--output',str(ROOT/'calibration'),'--model',str(ROOT/'model'),'--role','calibration'],min(1800,runner.remaining()-4500))
    runner.required('calibrate-resources',[py,'-u','-m','scripts.calibrate_dense_stop','--package',str(ROOT/'calibration'),'--model',str(ROOT/'model')],120)
    fixed['resource-model.json']=digest(ROOT/'model/resource-model.json');(ROOT/'model/resource-model.json').chmod(0o444)
    runner.write('MODEL_FREEZE.json',dict(sha256=fixed,utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False))
    runner.required('timing8',[py,'-u','-m','scripts.measure_dense_stop','--config','configs/dense_stop_timing8.json','--output',str(ROOT/'timing8'),'--model',str(ROOT/'model'),'--role','timing'],min(2400,runner.remaining()-1200))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete training timing')
    n=evaluation_size(timing['wall_s'],runner.remaining())
    runner.write('EVALUATION_LOCK.json',dict(questions=n,timing_seconds=timing['wall_s'],remaining_seconds=runner.remaining(),basis=reg['evaluation_size_rule']))
    if n:
        os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-600)
        runner.required('test',[py,'-u','-m','scripts.measure_dense_stop','--config',f'configs/dense_stop_test{n}.json','--output',str(ROOT/'test'),'--model',str(ROOT/'model'),'--role','test'],runner.remaining()-300)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete independent measurement')
    require(all(digest(ROOT/'model'/name)==sha for name,sha in fixed.items()),'Frozen model changed')
    runner.write('completed.json',dict(status='complete' if n else 'training_calibration_timing_only',
        fresh_questions=n,model_sha256=fixed,finished_at_utc=datetime.now(timezone.utc).isoformat(),further_stage_started=False))
    print('DENSE_STOP_COMPLETE_ARCHIVE_AND_STOP',flush=True)


if __name__=='__main__':main()
