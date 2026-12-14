"""Expanded frozen-budget study funded by the explicit cumulative USD30 limit."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path

from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require

ROOT=Path('outputs/budget-large-001')
PILOT_TRAIN='artifacts/budget-sweep-20261109/run/training20'


def test_size(remaining,seconds_per_question):
    return next((n for n in (200,150,100,50) if n*seconds_per_question+900<=remaining),0)


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['PATH']=str(Path(python).parent)+os.pathsep+os.environ['PATH']
    os.environ['VLLM_NO_USAGE_STATS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    prior=int(os.environ['VOC_PRIOR_GPU_SECONDS'])
    runner.write('budget_guard.json',{'project_total_limit_usd':30,'prior_rounds_reserved_usd':10,
        'network_storage_reserve_usd':3,'cumulative_current_round_seconds_ceiling':61200,
        'used_gpu_seconds_before_this_session':prior,'note':'Explicit additionalUSD10; all earlier time retained.'})
    reference=json.loads(Path('pilot_runtime_reference.json').read_text())
    seconds=reference['planning_seconds_per_question'];runner.write('pilot_runtime_reference.json',reference)
    cohort=json.loads(Path('examples/cohorts/budget-large-20261109/manifest.json').read_text())
    for filename,sha in cohort['cohort_sha256'].items():
        require(digest(Path('examples/cohorts/budget-large-20261109')/filename)==sha,'Registered cohort changed')
    require(json.loads((Path(PILOT_TRAIN)/'manifest.json').read_text())['status']=='complete','Pilot training labels missing')
    runner.required('offline-budget-tests',[python,'-m','unittest','tests.test_budget_sweep','-q'],120)
    training=ROOT/'training100';minimum_eval_reserve=50*seconds+900
    runner.required('collect-budget-train100',[python,'-u','-m','scripts.budget_trial','--mode','train',
        '--config','configs/budget_large_train.json','--output',str(training)],
        min(7200,runner.remaining()-minimum_eval_reserve-1200))
    models={}
    for name,flags in [('controller',[]),('budget-blind',['--budget-blind'])]:
        path=ROOT/(name+'.json')
        runner.required('fit-'+name,[python,'-u','-m','scripts.budget_gain','--collection',str(training),
            '--additional-collection',PILOT_TRAIN,'--output',str(path),
            '--report',str(ROOT/(name+'-selection.json')),*flags],min(600,runner.remaining()-minimum_eval_reserve))
        models[path.name]=digest(path)
    runner.write('controller-registry.json',{'models':models,'test_outcomes_used':False,
        'primary_policy':'BudgetVoC_cap_1536_lambda_0.1','primary_reference':'Fixed_512',
        'additional_references':['Fixed_1536','BudgetBlind_cap_1536_lambda_0.1','Confidence_cap_1536']})
    n=test_size(runner.remaining(),seconds)
    if n:
        bank=Path('examples/cohorts/budget-large-20261109/test200.jsonl')
        selected=[json.loads(l) for l in bank.read_text().splitlines()][:n]
        (ROOT/'test-data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
        data=json.loads(Path('configs/budget_large_train_data.json').read_text())
        data.update(name='expanded-budget-frozen-followup',purpose='evaluation')
        data['data'].update(split='test',path=str((ROOT/'test-data.jsonl').resolve()),limit=None)
        runner.write('test-data.json',data)
        spec=json.loads(Path('configs/budget_large_train.json').read_text());spec['run_config']='test-data.json'
        runner.write('test-config.json',spec)
        runner.write('frozen-evaluation-plan.json',{'test_questions':n,'models':models,
            'planned_ids_before_seed42_shuffle':[r['id'] for r in selected],
            'bank_sha256':digest(bank),'test_data_sha256':digest(ROOT/'test-data.jsonl'),
            'test_config_sha256':digest(ROOT/'test-config.json'),'test_data_config_sha256':digest(ROOT/'test-data.json'),
            'budget_levels':[0,128,512,1536],'answer_budget':4096,'repeats':2,'primary_price':.1,
            'planning_seconds_per_question':seconds,'remaining_seconds_before_test':runner.remaining(),
            'pilot_scores_read':False,'role':'expanded-followup-primary; original pilotA and earlier endpoints retained'})
        print('FROZEN_EXPANDED_BUDGET_TEST questions='+str(n),flush=True)
        runner.required('evaluate-budget-large',[python,'-u','-m','scripts.budget_trial','--mode','test',
            '--config',str(ROOT/'test-config.json'),'--output',str(ROOT/'evaluation'),
            '--model',str(ROOT/'controller.json'),'--blind-model',str(ROOT/'budget-blind.json')],runner.remaining()-300)
    runner.write('completed.json',{'status':'complete','test_questions':n,'pilot_performed':bool(n),
        'reason':'complete_frozen_expanded_budget_test' if n else 'insufficient_guarded_time',
        'finished_at_utc':datetime.now(timezone.utc).isoformat(),'earlier_endpoints_unchanged':True})
    print('EXPANDED_BUDGET_COMPLETE; archive then stop VM.',flush=True)


if __name__=='__main__':main()
