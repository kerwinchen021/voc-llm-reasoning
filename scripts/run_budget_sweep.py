"""A new user-authorized multi-budget pilot inside the original USD20 ceiling."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path

from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require

ROOT=Path('outputs/budget-sweep-001')


def test_size(seconds,generated_per_training_question):
    # Prior single-request prefix rate44.15t/s; conservative26t/s plus25% margin.
    estimate=1.25*(generated_per_training_question+256)/26+10
    return next((n for n in (20,12) if n*estimate+600<=seconds),0),estimate


def main():
    ROOT.mkdir(exist_ok=False,parents=True);runner.ROOT=ROOT
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['PATH']=str(Path(python).parent)+os.pathsep+os.environ['PATH']
    os.environ['VLLM_NO_USAGE_STATS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    runner.write('budget_guard.json',{'project_total_limit_usd':20,'prior_rounds_reserved_usd':10,
        'network_storage_reserve_usd':2,'cumulative_current_round_seconds_ceiling':28800,
        'used_gpu_seconds_before_this_session':int(os.environ['VOC_PRIOR_GPU_SECONDS']),
        'note':'Includes every failed/startup/idle session; no new money or reset.'})
    cohort=json.loads(Path('examples/cohorts/budget-sweep-20261109/manifest.json').read_text())
    require(digest('examples/cohorts/budget-sweep-20261109/train20.jsonl')==cohort['train_sha256'] and
            digest('examples/cohorts/budget-sweep-20261109/reserved-test50.jsonl')==cohort['reserved_test50_sha256'],
            'Frozen cohort changed')
    runner.required('offline-budget-tests',[python,'-m','unittest','tests.test_budget_sweep','-q'],120)
    training=ROOT/'training20'
    runner.required('collect-budget-train',[python,'-u','-m','scripts.budget_trial',
        '--config','configs/budget_sweep_train.json','--output',str(training),'--mode','train'],
        min(1800,runner.remaining()-2600))
    model=ROOT/'controller.json'
    runner.required('fit-budget-controller',[python,'-u','-m','scripts.budget_gain','--collection',str(training),
        '--output',str(model),'--report',str(ROOT/'controller-selection.json')],min(300,runner.remaining()-2100))
    manifest=json.loads((training/'manifest.json').read_text())
    rows=[json.loads(l) for l in (training/'rollouts.jsonl').read_text().splitlines()]
    n,estimate=test_size(runner.remaining(),sum(r['cost']['generated_tokens'] for r in rows)/manifest['counts']['states'])
    runner.write('controller-registry.json',{'controller_sha256':digest(model),'selection_sha256':digest(ROOT/'controller-selection.json'),
        'test_outcomes_used':False,'primary_policy':'BudgetVoC_cap_1536_lambda_0.1',
        'primary_reference':'Fixed_512','comparison_reference':'Fixed_1536'})
    if n:
        reserved=[json.loads(l) for l in Path('examples/cohorts/budget-sweep-20261109/reserved-test50.jsonl').read_text().splitlines()]
        selected=reserved[:n]
        (ROOT/'test-data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
        data=json.loads(Path('configs/budget_sweep_train_data.json').read_text())
        data.update(name='budget-sweep-frozen-followup-test',purpose='evaluation')
        data['data'].update(split='test',path=str((ROOT/'test-data.jsonl').resolve()),limit=None)
        runner.write('test-data.json',data)
        spec=json.loads(Path('configs/budget_sweep_train.json').read_text());spec['run_config']='test-data.json'
        runner.write('test-config.json',spec)
        runner.write('frozen-evaluation-plan.json',{'test_questions':n,'planned_ids_before_seed42_shuffle':[r['id'] for r in selected],
            'controller_sha256':digest(model),'test_data_sha256':digest(ROOT/'test-data.jsonl'),
            'test_config_sha256':digest(ROOT/'test-config.json'),'test_data_config_sha256':digest(ROOT/'test-data.json'),
            'budgets':[0,128,512,1536],'answer_budget':4096,'repeats':2,'primary_price':.1,
            'planning_seconds_per_question':estimate,'remaining_seconds_before_test':runner.remaining(),
            'selection_basis':'Runtime and frozen bank order only; no held-out outcomes.',
            'role':'new user-authorized budget-allocation follow-up; original failed gate/endpoints unchanged'})
        print('FROZEN_BUDGET_PILOT questions='+str(n),flush=True)
        runner.required('evaluate-budget-sweep',[python,'-u','-m','scripts.budget_trial','--config',str(ROOT/'test-config.json'),
            '--output',str(ROOT/'evaluation'),'--mode','test','--model',str(model)],runner.remaining()-300)
    runner.write('completed.json',{'status':'complete','test_questions':n,'pilot_performed':bool(n),
        'reason':'complete_frozen_budget_followup' if n else 'insufficient_guarded_time',
        'finished_at_utc':datetime.now(timezone.utc).isoformat(),'original_endpoints_unchanged':True})
    print('BUDGET_SWEEP_COMPLETE; archive then stop VM.',flush=True)


if __name__=='__main__':main()
