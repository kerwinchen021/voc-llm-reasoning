"""Freeze fresh training questions and preserve untouched test-bank order."""
import hashlib
import json
from pathlib import Path

from scripts.audit_compare_study import digest,require


def main():
    import pyarrow.parquet as pq
    target=Path('examples/cohorts/budget-sweep-20261109');target.mkdir(exist_ok=False)
    exclusions={};seen=set()
    for p in Path('examples/cohorts').rglob('*.jsonl'):
        exclusions[str(p)]=digest(p)
        for line in p.read_text().splitlines():
            row=json.loads(line)
            if 'question' in row:seen.add(' '.join(row['question'].split()))
    for p in (Path('artifacts/gain-study-20261109/run/collection100-r4/states.jsonl'),
              Path('artifacts/crossfit-refinement-20261109/run/collection100-r4/states.jsonl')):
        exclusions[str(p)]=digest(p)
        seen.update(' '.join(json.loads(l)['state']['question'].split()) for l in p.read_text().splitlines())
    source=Path('outputs/pinned-gsm8k/train.parquet');rows=pq.read_table(source).to_pylist()
    order=sorted(range(len(rows)),key=lambda i:hashlib.sha256(('budget202611093:'+rows[i]['question']).encode()).hexdigest())
    selected=[i for i in order if ' '.join(rows[i]['question'].split()) not in seen][:20]
    require(len(selected)==20,'Need20 fresh training questions')
    train=[{'id':f'gsm8k:train:{i}','question':rows[i]['question'],
            'answer':rows[i]['answer'].rsplit('####',1)[1].strip(),'grader':'numeric_v2'} for i in selected]
    path=target/'train20.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in train))
    reserved=Path('examples/cohorts/refinement-20261109/reserved-test50.jsonl')
    (target/'reserved-test50.jsonl').write_bytes(reserved.read_bytes())
    (target/'manifest.json').write_text(json.dumps({'training_questions':20,'training_ids':[r['id'] for r in train],
        'source_train_parquet_sha256':digest(source),'exclusion_inputs_sha256':exclusions,
        'train_sha256':digest(path),'reserved_test50_sha256':digest(reserved),'new_test_outcomes_used':False,
        'source_sha256':digest(__file__)},indent=2)+'\n')
    data=json.loads(Path('configs/controller_refinement100_vllm_train_data.json').read_text())
    data.update(name='budget-sweep-fresh20');data['data'].update(path='../examples/cohorts/budget-sweep-20261109/train20.jsonl',limit=None)
    Path('configs/budget_sweep_train_data.json').write_text(json.dumps(data,indent=2)+'\n')
    spec={'run_config':'budget_sweep_train_data.json','checkpoints':[256],'remaining_tokens':5632,
          'step_tokens':1536,'repeats':2,'actions':['STOP','CONTINUE']}
    Path('configs/budget_sweep_train.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('FROZEN20freshtrain;50untouchedtestbank;budgets0,128,512,1536')


if __name__=='__main__':main()
