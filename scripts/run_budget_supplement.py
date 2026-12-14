"""Run the preregistered final50 using identical frozenB models; never fit."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil

from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require
from scripts.budget_supplement import BANK,MODELS
from voc_controller.pipeline import read_jsonl

ROOT=Path('outputs/budget-supplement-001')


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['PATH']=str(Path(python).parent)+os.pathsep+os.environ['PATH']
    os.environ['VLLM_NO_USAGE_STATS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    plan=json.loads(Path('budget_supplement_plan.json').read_text())
    require(plan['run'] and plan['test_questions']==50 and plan['bank_offset']==150 and
            plan['primary_scores_read'] is False,'No valid score-blind supplement plan')
    require(digest(BANK)==plan['bank_sha256'] and
            digest(MODELS/'frozen-evaluation-plan.json')==plan['primary_plan_sha256'],'Parent source/plan changed')
    for name,sha in plan['models'].items():require(digest(MODELS/name)==sha,'Frozen parent model changed')
    seconds=plan['planning_seconds_per_question']
    require(runner.remaining()>=50*seconds+300,'Insufficient protected time; do not start evaluation')
    runner.write('budget_guard.json',{'project_total_limit_usd':30,'prior_rounds_reserved_usd':10,
        'network_storage_reserve_usd':3,'cumulative_current_round_seconds_ceiling':61200,
        'used_gpu_seconds_before_this_session':int(os.environ['VOC_PRIOR_GPU_SECONDS']),
        'note':'Same cumulative allowance; originalB primary retained. No new fitting.'})
    runner.write('supplement-parent-plan.json',plan)
    for filename in ('controller.json','budget-blind.json','controller-selection.json','budget-blind-selection.json',
                     'controller-registry.json'):
        shutil.copyfile(MODELS/filename,ROOT/filename)
    # Same bytes, explicitly reused, not new acquisition or a second320-question fit.
    shutil.copytree(MODELS/'training100',ROOT/'training100')
    selected=read_jsonl(BANK)[150:200]
    require([r['id'] for r in selected]==plan['planned_ids_before_seed42_shuffle'],'Frozen tail membership changed')
    (ROOT/'test-data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    data=json.loads(Path('configs/budget_large_train_data.json').read_text())
    data.update(name='frozen-budget-tail50-supplement',purpose='evaluation')
    data['data'].update(split='test',path=str((ROOT/'test-data.jsonl').resolve()),limit=None)
    runner.write('test-data.json',data)
    spec=json.loads(Path('configs/budget_large_train.json').read_text());spec['run_config']='test-data.json'
    runner.write('test-config.json',spec)
    runner.write('frozen-evaluation-plan.json',{'test_questions':50,'models':plan['models'],
        'parent_models':plan['models'],'parent_primary_questions':150,'bank_offset':150,
        'planned_ids_before_seed42_shuffle':[r['id'] for r in selected],
        'bank_sha256':digest(BANK),'test_data_sha256':digest(ROOT/'test-data.jsonl'),
        'test_config_sha256':digest(ROOT/'test-config.json'),'test_data_config_sha256':digest(ROOT/'test-data.json'),
        'budget_levels':[0,128,512,1536],'answer_budget':4096,'repeats':2,'primary_price':.1,
        'planning_seconds_per_question':seconds,'remaining_seconds_before_test':runner.remaining(),
        'parent_plan_sha256':plan['primary_plan_sha256'],'primary_scores_read':False,
        'training_reused_without_refitting':True,'role':'preplanned-budget-supplementary-tail50'})
    runner.required('offline-budget-tests',[python,'-m','unittest','tests.test_budget_sweep','-q'],120)
    print('FROZEN_BUDGET_SUPPLEMENT questions=50; primary150 unchanged',flush=True)
    runner.required('evaluate-budget-supplement',[python,'-u','-m','scripts.budget_trial','--mode','test',
        '--config',str(ROOT/'test-config.json'),'--output',str(ROOT/'evaluation'),
        '--model',str(ROOT/'controller.json'),'--blind-model',str(ROOT/'budget-blind.json')],runner.remaining()-300)
    runner.write('completed.json',{'status':'complete','test_questions':50,'pilot_performed':True,
        'reason':'complete_preplanned_frozen_budget_tail50','finished_at_utc':datetime.now(timezone.utc).isoformat(),
        'earlier_endpoints_unchanged':True,'training_reused_without_refitting':True})
    print('BUDGET_SUPPLEMENT_COMPLETE; archive then stop VM.',flush=True)


if __name__=='__main__':main()
