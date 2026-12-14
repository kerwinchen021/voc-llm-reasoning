"""Register100 fresh train and200 fresh test candidates before any new scores."""
import hashlib
import json
from pathlib import Path

from scripts.audit_compare_study import digest,require


def main():
    import pyarrow.parquet as pq
    target=Path('examples/cohorts/budget-large-20261109');target.mkdir(exist_ok=False)
    excluded=set();inputs={}
    for path in Path('examples/cohorts').rglob('*.jsonl'):
        inputs[str(path)]=digest(path)
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if 'question' in row:excluded.add(' '.join(row['question'].split()))
    for path in (Path('artifacts/gain-study-20261109/run/collection100-r4/states.jsonl'),
                 Path('artifacts/crossfit-refinement-20261109/run/collection100-r4/states.jsonl')):
        inputs[str(path)]=digest(path)
        excluded.update(' '.join(json.loads(l)['state']['question'].split()) for l in path.read_text().splitlines())
    files={};selected_ids={};parquet_hashes={}
    for split,count in (('train',100),('test',200)):
        parquet=Path(f'outputs/pinned-gsm8k/{split}.parquet');rows=pq.read_table(parquet).to_pylist()
        parquet_hashes[split]=digest(parquet)
        order=sorted(range(len(rows)),key=lambda i:hashlib.sha256((f'budget202611094:{split}:'+rows[i]['question']).encode()).hexdigest())
        chosen=[]
        for i in order:
            key=' '.join(rows[i]['question'].split())
            if key in excluded:continue
            excluded.add(key);chosen.append({'id':f'gsm8k:{split}:{i}','question':rows[i]['question'],
                'answer':rows[i]['answer'].rsplit('####',1)[1].strip(),'grader':'numeric_v2'})
            if len(chosen)==count:break
        require(len(chosen)==count,'Insufficient disjoint fresh questions')
        filename=f'{split}{count}.jsonl';path=target/filename
        path.write_text(''.join(json.dumps(r)+'\n' for r in chosen));files[filename]=digest(path)
        selected_ids[split]=[r['id'] for r in chosen]
    (target/'manifest.json').write_text(json.dumps({'train_questions':100,'test_bank_questions':200,
        'cohort_sha256':files,'official_parquet_sha256':parquet_hashes,'ids_in_order':selected_ids,
        'exclusion_inputs_sha256':inputs,'pilot_or_test_outcomes_read_for_selection':False,
        'source_sha256':digest(__file__)},indent=2)+'\n')
    data=json.loads(Path('configs/budget_sweep_train_data.json').read_text());data['name']='budget-large-fresh100'
    data['data']['path']='../examples/cohorts/budget-large-20261109/train100.jsonl'
    Path('configs/budget_large_train_data.json').write_text(json.dumps(data,indent=2)+'\n')
    spec=json.loads(Path('configs/budget_sweep_train.json').read_text());spec['run_config']='budget_large_train_data.json'
    Path('configs/budget_large_train.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('FROZEN100freshtrain200freshtest; excludesallpriorcohorts/entireoriginal200testbank')


if __name__=='__main__':main()
