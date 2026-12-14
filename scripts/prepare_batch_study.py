"""Register fresh batch-control training and test cohorts before GPU work."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.audit_compare_study import digest,require
from scripts.budget_gain import training_items


ROOT=Path('examples/cohorts/batch-voc-20261110')


def main():
    import pyarrow.parquet as pq
    parquet=Path('outputs/pinned-gsm8k/train.parquet')
    require(digest(parquet)=='ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d','Official data changed')
    require(not ROOT.exists(),'Do not replace a registered cohort')
    old,hashes=training_items('artifacts/budget-large-20261109/run/training100',
                              'artifacts/budget-sweep-20261109/run/training20')
    require(len(old)==320,'Require the original320 training questions')
    excluded={r['question_key'] for r in old};sources={}
    for p in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(p)]=digest(p)
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if 'question' in r:excluded.add(' '.join(r['question'].split()))
    rows=pq.read_table(parquet).to_pylist()
    order=sorted(range(len(rows)),key=lambda i:hashlib.sha256(('batch-voc-20261110:'+rows[i]['question']).encode()).hexdigest())
    chosen=[]
    for i in order:
        key=' '.join(rows[i]['question'].split())
        if key in excluded:continue
        excluded.add(key);chosen.append({'id':f'gsm8k:train:{i}','question':rows[i]['question'],
            'answer':rows[i]['answer'].rsplit('####',1)[1].strip(),'grader':'numeric_v2'})
        if len(chosen)==192:break
    require(len(chosen)==192,'Insufficient fresh questions');ROOT.mkdir(parents=True)
    banks={'train64':chosen[:64],'timing16':chosen[:16],
           'test64':chosen[64:128],'test96':chosen[64:160],'test128':chosen[64:192]}
    files={};configs={}
    for name,items in banks.items():
        p=ROOT/(name+'.jsonl');p.write_text(''.join(json.dumps(r)+'\n' for r in items));files[p.name]=digest(p)
        data=json.loads(Path('configs/cost_latency_0p6b_pilot8_data.json').read_text())
        data.update(name='batch-voc-'+name,purpose='evaluation' if name.startswith('test') else 'development')
        data['data'].update(path='../'+p.as_posix(),limit=None)
        d=Path('configs')/('batch_voc_'+name+'_data.json');d.write_text(json.dumps(data,indent=2)+'\n');configs[str(d)]=digest(d)
        spec=json.loads(Path('configs/cost_latency_0p6b_pilot8.json').read_text());spec['run_config']=d.name
        spec['repeats']=4 if name=='train64' else 1
        p=Path('configs')/('batch_voc_'+name+'.json');p.write_text(json.dumps(spec,indent=2)+'\n');configs[str(p)]=digest(p)
    artifacts=Path('artifacts/batch-voc-20261110');artifacts.mkdir(parents=True,exist_ok=True)
    old_path=artifacts/'old-training-items.json';require(not old_path.exists(),'Preserve old training snapshot')
    old_path.write_text(json.dumps({'items':old,'input_sha256':hashes,'role':'Old320 training only; no B/C/E evaluation labels.'},separators=(',',':'))+'\n')
    (ROOT/'manifest.json').write_text(json.dumps({'role':'New batch-aware VoC training and untouched held-out service evaluation',
        'train_questions':64,'old_fit_only_questions':320,'test_bank_questions':128,
        'timing16_role':'Subset of new training cohort, used only for runtime before test size is fixed',
        'cohort_sha256':files,'config_sha256':configs,'exclusion_inputs_sha256':sources,
        'old_training_snapshot_sha256':digest(old_path),'official_train_parquet_sha256':digest(parquet),
        'test_size_rule':'Largest128/96/64 satisfying1.25*timing16_wall*N/16+1200<=remaining; fixed before any test generation.',
        'prior_E_informed_system_design':True,'prior_B_C_E_test_labels_used_for_fitting':False,
        'source_sha256':digest(__file__)},indent=2)+'\n')
    print(json.dumps({'registered_train':64,'untouched_test_bank':128,'old_fit_only':len(old),'GPU_started':False}))


if __name__=='__main__':main()
