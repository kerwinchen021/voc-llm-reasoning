"""Measure the frozen pilot candidate and every original control on unused IDs."""
from datetime import datetime,timezone
from pathlib import Path
import json,os,shutil,subprocess
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import evaluation_size
from scripts.frozen_dense_confirmation import ART,REGISTRY,FIRST,PRIMARY,MODEL_FILES

ROOT=Path('outputs/frozen-dense-confirm')


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    registration=json.loads((ART/'REGISTRATION.json').read_text());reg=json.loads(REGISTRY.read_text());execution=json.loads(Path('EXECUTION_PLAN.json').read_text())
    require(execution['project_total_limit_usd']==80. and not execution['allowance_reset'],'Wrong cumulative cap')
    for p,sha in registration['runtime_input_sha256'].items():require(digest(p)==sha,'Frozen confirmation source/input changed')
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    require(hardware.startswith('NVIDIA L4,') and '\n' not in hardware,'Wrong accelerator')
    runner.write('hardware.json',dict(nvidia_smi=hardware));runner.write('study-plan.json',execution)
    (ROOT/'model').mkdir();copied={}
    for name in MODEL_FILES:
        src=FIRST/'run/model'/name;dst=ROOT/'model'/name;shutil.copyfile(src,dst);copied[name]=digest(dst)
        require(copied[name]==reg['frozen_policy_input_sha256'][str(src)],'Frozen copied model differs');dst.chmod(0o444)
    confirmation=dict(primary_configuration=PRIMARY,primary_price=.12,primary_objective='joint',no_new_training=True,
        source_first_model_sha256=copied,source_registry_sha256=digest(REGISTRY),original_primary_preserved=True,
        selection_basis=reg['selection_basis'],test_outcomes_read=False)
    (ROOT/'model/CONFIRMATION_LOCK.json').write_text(json.dumps(confirmation,indent=2)+'\n');(ROOT/'model/CONFIRMATION_LOCK.json').chmod(0o444)
    frozen={**copied,'CONFIRMATION_LOCK.json':digest(ROOT/'model/CONFIRMATION_LOCK.json')}
    runner.write('MODEL_FREEZE.json',dict(sha256=frozen,frozen_policy_input_sha256=reg['frozen_policy_input_sha256'],
        utc=datetime.now(timezone.utc).isoformat(),test_generation_started=False,no_new_training=True,no_new_calibration=True))
    py='/opt/voc-pilot/.venv-vllm0112/bin/python';os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-1800)
    runner.required('timing8',[py,'-u','-m','scripts.measure_dense_stop','--config','configs/frozen_dense_confirm_timing8.json',
        '--output',str(ROOT/'timing8'),'--model',str(ROOT/'model'),'--role','timing','--registry',str(REGISTRY)],min(1800,runner.remaining()-1800))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete confirmation timing')
    left=runner.remaining();n=evaluation_size(timing['wall_s'],left)
    runner.write('EVALUATION_LOCK.json',dict(questions=n,timing_seconds=timing['wall_s'],remaining_seconds=left,basis=reg['evaluation_rule']))
    if n:
        os.environ['VOC_MEASUREMENT_DEADLINE']=str(int(os.environ['VOC_DEADLINE_EPOCH'])-600)
        runner.required('test',[py,'-u','-m','scripts.measure_dense_stop','--config',f'configs/frozen_dense_confirm_test{n}.json',
            '--output',str(ROOT/'test'),'--model',str(ROOT/'model'),'--role','test','--registry',str(REGISTRY)],runner.remaining()-300)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete frozen confirmation')
    require(all(digest(ROOT/'model'/p)==sha for p,sha in frozen.items()),'Confirmation model changed')
    runner.write('completed.json',dict(status='complete' if n else 'timing_only',fresh_questions=n,no_new_training=True,no_new_calibration=True,
        primary_configuration=PRIMARY,test_outcomes_used_for_selection=False,finished_at_utc=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
