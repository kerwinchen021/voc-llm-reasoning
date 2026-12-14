"""Evaluate unchanged frozen policies on the pre-sealed unused question bank."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

from scripts import run_gain_study as runner

ROOT=Path('outputs/gain-extension-001')
SOURCE=Path('artifacts/gain-study-20261109/run')
SEAL=Path('artifacts/gain-study-20261109/PRE_UNBLINDING_SEAL.json')


def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    runner.ROOT=ROOT
    os.environ['PATH']='/opt/voc-pilot/.venv-vllm0112/bin:'+os.environ['PATH']
    os.environ['VLLM_NO_USAGE_STATS']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    plan=json.loads(Path('extension_plan.json').read_text())
    seal=json.loads(SEAL.read_text())
    assert hashlib.sha256(SEAL.read_bytes()).hexdigest()==plan['pre_unblinding_seal_sha256']
    assert plan['questions'] in (50,100,150) and plan['test_scores_read'] is False
    assert plan['test_ids_in_bank_order']==seal['reserved_extension_ids_in_order'][:plan['questions']]
    runner.write('extension_plan.json',plan)
    runner.write('budget_guard.json',{'project_total_limit_usd':20,'current_gpu_seconds_ceiling':28800,
        'used_gpu_seconds_before_this_session':int(os.environ['VOC_PRIOR_GPU_SECONDS']),
        'note':'Same cumulative allowance as primary training/test and interrupted environment attempt; no reset.'})
    runner.write('backend_choice.json',{'backend':'vllm','basis':'Reuse verified frozen environment; no new model selection'})
    models=ROOT/'models';shutil.copytree(SOURCE/'models',models)
    registry=json.loads((models/'registry.json').read_text())
    assert registry['models']==seal['models']
    for filename,sha in seal['models'].items():
        assert hashlib.sha256((models/filename).read_bytes()).hexdigest()==sha
    pool_path=Path('examples/cohorts/gain-bank-20261109/test200.jsonl')
    assert hashlib.sha256(pool_path.read_bytes()).hexdigest()==seal['bank_sha256']
    pool=[json.loads(line) for line in pool_path.read_text().splitlines()]
    random.Random(42).shuffle(pool)
    assert [r['id'] for r in pool[:50]]==seal['primary_test_ids']
    chosen=pool[50:50+plan['questions']]
    assert [r['id'] for r in chosen]==plan['test_ids_in_bank_order']
    (ROOT/'supplementary-data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chosen))
    data=json.loads((SOURCE/'test-data.json').read_text())
    data['name']='gain-study-frozen-supplementary'
    data['data'].update(path=str((ROOT/'supplementary-data.jsonl').resolve()),limit=None)
    runner.write('test-data.json',data)
    runner.write('test-config.json',json.loads((SOURCE/'test-config.json').read_text()))
    runner.write('frozen_policy_registry.json',{'models':seal['models'],'test_questions':plan['questions'],
        'test_config_sha256':hashlib.sha256((ROOT/'test-config.json').read_bytes()).hexdigest(),
        'test_data_config_sha256':hashlib.sha256((ROOT/'test-data.json').read_bytes()).hexdigest(),
        'test_outcomes_used_for_selection':False,'primary_penalty':.1,'quality_targets':[.6,.7,.8],
        'supplementary_data_sha256':hashlib.sha256((ROOT/'supplementary-data.jsonl').read_bytes()).hexdigest(),
        'planned_test_ids':plan['test_ids_in_bank_order'],
        'supplementary':True,'original_primary_questions':50,
        'primary_freeze_sha256':seal['frozen_policy_registry_sha256'],
        'curve_note':'Unchanged frozen policies; supplementary inference cost-accuracy study. Original primary 50 remains separately reported.'})
    print(f"FROZEN_SUPPLEMENTARY_TEST questions={plan['questions']}; no fitting",flush=True)
    runner.required('heldout-extension',['/opt/voc-pilot/.venv-vllm0112/bin/python','-u','-m','voc_controller','compare',
        '--config',str(ROOT/'test-config.json'),'--models',*[str(models/n) for n in registry['model_paths']],
        '--self-assess','--output',str(ROOT/'comparison')],runner.remaining()-300)
    runner.write('completed.json',{'status':'complete','backend':'vllm','supplementary':True,
        'test_questions':plan['questions'],'training_sources':['artifacts/gain-study-20261109/run/collection100-r4'],
        'finished_at_utc':datetime.now(timezone.utc).isoformat(),'primary_endpoint_unchanged':True})
    print('FROZEN_SUPPLEMENTARY_COMPLETE; copy outputs then stop VM.',flush=True)


if __name__=='__main__':main()
