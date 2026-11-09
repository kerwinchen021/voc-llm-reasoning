"""Spend only the remaining cumulative allowance on training and a gated pilot."""
from __future__ import annotations

from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil

from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require

ROOT=Path('outputs/gain-refinement-001')
OLD=Path('artifacts/gain-study-20261109/run')
TIME_PER_QUESTION=(4785.258944417+8474.92846511)/150


def pilot_size(seconds):
    return next((n for n in (50,30) if n*TIME_PER_QUESTION*1.25+300<=seconds),None)


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['PATH']=str(Path(python).parent)+os.pathsep+os.environ['PATH']
    os.environ['VLLM_NO_USAGE_STATS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    prior=int(os.environ['VOC_PRIOR_GPU_SECONDS'])
    runner.write('budget_guard.json',{'project_total_limit_usd':20,'used_gpu_seconds_before_this_session':prior,
        'current_gpu_seconds_ceiling':28800,'round_network_storage_reserve_usd':2,'prior_rounds_reserved_usd':10,
        'note':'Same cumulative guard; no new budget or reset.'})
    runner.write('backend_choice.json',{'backend':'vllm','basis':'Identical previously verified frozen environment'})
    cohort=json.loads(Path('examples/cohorts/refinement-20261109/manifest.json').read_text())
    for name,sha in cohort['cohort_sha256'].items():
        require(digest(Path('examples/cohorts/refinement-20261109')/name)==sha,'Frozen cohort changed')
    runner.required('offline-refinement-tests',[python,'-m','unittest','tests.test_crossfit_controller','tests.test_refinement_budget','-q'],120)
    collection=ROOT/'collection100-r4'
    runner.required('collect100-r4',[python,'-u','-m','voc_controller','collect-batched',
        '--config','configs/controller_refinement100_vllm_train_r4.json','--output',str(collection)],
        min(4800,runner.remaining()-1200))
    sources=[str(OLD/'collection100-r4'),str(collection)]
    runner.required('fit-crossfit',[python,'-u','-m','scripts.train_crossfit_controller','--inputs',*sources,
        '--output',str(ROOT/'crossfit')],min(900,runner.remaining()-300))
    cv=json.loads((ROOT/'crossfit/nested-cv.json').read_text());gate=cv['spending_gate']
    runner.write('pilot_gate.json',gate)
    print('TRAINING_CV_GATE_PASSED='+str(gate['passed'])+'; not held-out test accuracy',flush=True)
    performed=False;count=0;reason='training_cv_gate_failed'
    if gate['passed'] and pilot_size(runner.remaining()-600) is not None:
        runner.required('fit-matched-controls',[python,'-u','-m','voc_controller','train-gain-suite','--inputs',*sources,
            '--output',str(ROOT/'models')],min(600,runner.remaining()-600))
        models=ROOT/'models';registry=json.loads((models/'registry.json').read_text())
        extra=json.loads((ROOT/'crossfit/registry.json').read_text())
        for filename,sha in extra['models'].items():
            shutil.copyfile(ROOT/'crossfit'/filename,models/filename)
            require(digest(models/filename)==sha,'Frozen crossfit model copy changed')
            registry['model_paths'].append(filename);registry['models'][filename]=sha
        filename='legacy-frozen20.json';shutil.copyfile(OLD/'models'/filename,models/filename)
        registry['model_paths'].append(filename);registry['models'][filename]=digest(models/filename)
        (models/'registry.json').write_text(json.dumps(registry,indent=2)+'\n')
        count=pilot_size(runner.remaining()-300) or 0
        if count:
            reserved=[json.loads(line) for line in Path('examples/cohorts/refinement-20261109/reserved-test50.jsonl').read_text().splitlines()]
            chosen=reserved[:count]
            (ROOT/'supplementary-data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chosen))
            data=json.loads((OLD/'test-data.json').read_text());data['name']='crossfit-refinement-followup-pilot'
            data['data'].update(path=str((ROOT/'supplementary-data.jsonl').resolve()),limit=None)
            runner.write('test-data.json',data);runner.write('test-config.json',json.loads((OLD/'test-config.json').read_text()))
            runner.write('frozen_policy_registry.json',{'models':registry['models'],'test_questions':count,
                'test_config_sha256':digest(ROOT/'test-config.json'),'test_data_config_sha256':digest(ROOT/'test-data.json'),
                'test_outcomes_used_for_selection':False,'primary_penalty':.1,'quality_targets':[.6,.7,.8],
                'supplementary':True,'followup_pilot':True,'original_primary_questions':50,
                'supplementary_data_sha256':digest(ROOT/'supplementary-data.jsonl'),
                'planned_test_ids':[r['id'] for r in chosen],
                'curve_note':'Separate post-study development pilot; original primary50/pooled150 results unchanged.'})
            runner.write('pilot_plan.json',{'questions':count,'planning_seconds_per_question':TIME_PER_QUESTION*1.25,
                'remaining_seconds_before_test':runner.remaining(),'ids':[r['id'] for r in chosen],
                'basis':'Predeclared training CV gate and time only; no new test outcomes.'})
            print('FROZEN_REFINEMENT_PILOT questions='+str(count),flush=True)
            runner.required('heldout-refinement',[python,'-u','-m','voc_controller','compare',
                '--config',str(ROOT/'test-config.json'),'--models',*[str(models/name) for name in registry['model_paths']],
                '--self-assess','--output',str(ROOT/'comparison')],runner.remaining()-300)
            performed=True;reason='complete_frozen_followup_pilot'
        else:reason='insufficient_time_after_matched_control_fit'
    elif gate['passed']:reason='insufficient_time_after_crossfit'
    runner.write('completed.json',{'status':'complete','backend':'vllm','training_sources':sources,
        'test_questions':count,'pilot_performed':performed,'reason':reason,
        'finished_at_utc':datetime.now(timezone.utc).isoformat(),'original_endpoints_unchanged':True})
    print('REFINEMENT_COMPLETE; preserve outputs then stop VM.',flush=True)


if __name__=='__main__':main()
