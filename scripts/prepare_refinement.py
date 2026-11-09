"""Freeze diverse training questions and the untouched final bank membership."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

from scripts.audit_compare_study import digest,require
from voc_baseline.data import partition_for


def main():
    import pyarrow.parquet as pq
    destination=Path('examples/cohorts/refinement-20261109');destination.mkdir(parents=True,exist_ok=False)
    existing=list(Path('examples/cohorts').rglob('*.jsonl'))
    excluded=set();inputs={}
    for path in existing:
        inputs[str(path)]=digest(path)
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if 'question' in row:excluded.add(' '.join(row['question'].split()))
    for path in (Path('artifacts/repeat4-investment-20261109/collection/states.jsonl'),
                 Path('artifacts/gain-study-20261109/run/collection100-r4/states.jsonl')):
        inputs[str(path)]=digest(path)
        excluded.update(' '.join(json.loads(line)['state']['question'].split()) for line in path.read_text().splitlines())
    source=Path('outputs/pinned-gsm8k/train.parquet')
    rows=pq.read_table(source).to_pylist();groups={'train':[],'validation':[]};seed=202611091
    order=sorted(range(len(rows)),key=lambda i:hashlib.sha256((str(seed)+':'+rows[i]['question']).encode()).hexdigest())
    seen=set(excluded)
    for index in order:
        row=rows[index];key=' '.join(row['question'].split())
        if key in seen:continue
        seen.add(key);groups[partition_for(row['question'])].append((index,row))
    selected=groups['train'][:70]+groups['validation'][:30];require(len(selected)==100,'Insufficient new training questions')
    random.Random(seed).shuffle(selected)
    training=[{'id':f'gsm8k:train:{i}','question':r['question'],'answer':r['answer'].rsplit('####',1)[1].strip(),
               'grader':'numeric_v2'} for i,r in selected]
    seal=json.loads(Path('artifacts/gain-study-20261109/PRE_UNBLINDING_SEAL.json').read_text())
    bank=Path('examples/cohorts/gain-bank-20261109/test200.jsonl');require(digest(bank)==seal['bank_sha256'],'Original test bank changed')
    bank_rows={r['id']:r for r in map(json.loads,bank.read_text().splitlines())}
    reserved_ids=seal['reserved_extension_ids_in_order'][100:]
    require(len(reserved_ids)==50,'Expected exactly50 untouched bank questions')
    reserved=[bank_rows[i] for i in reserved_ids]
    paths={}
    for filename,content in [('train100.jsonl',training),('reserved-test50.jsonl',reserved)]:
        path=destination/filename;path.write_text(''.join(json.dumps(r)+'\n' for r in content));paths[filename]=digest(path)
    report={'dataset':'openai/gsm8k','revision':'740312add88f781978c0658806c59bc2815b9866',
        'selection_seed':seed,'fit_calibration_counts':{'train':70,'validation':30},'train_questions':100,
        'training_ids':[r['id'] for r in training],'reserved_test_ids_in_order':reserved_ids,
        'test_outcomes_read_for_selection':False,'source_train_parquet_sha256':digest(source),
        'excluded_normalized_questions':len(excluded),'exclusion_inputs_sha256':inputs,'cohort_sha256':paths,
        'original_bank_sha256':digest(bank),'source_sha256':digest(__file__)}
    (destination/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    config=json.loads(Path('configs/controller_gain100_vllm_train_data.json').read_text())
    config.update(name='refinement-fresh100-vllm')
    config['data']['path']='../examples/cohorts/refinement-20261109/train100.jsonl'
    Path('configs/controller_refinement100_vllm_train_data.json').write_text(json.dumps(config,indent=2)+'\n')
    spec=json.loads(Path('configs/controller_gain100_vllm_train_r4.json').read_text())
    spec['run_config']='controller_refinement100_vllm_train_data.json'
    Path('configs/controller_refinement100_vllm_train_r4.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps({'training_questions':100,'fit_calibration':[70,30],'reserved_test_questions':50}))


if __name__=='__main__':main()
