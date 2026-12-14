"""Register fresh training/test banks and immutable cached training inputs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest, require

ROOT=Path('examples/cohorts/joint-voc-20261111')
ART=Path('artifacts/joint-voc-20261111')


def main():
    import pyarrow.parquet as pq
    require(not ROOT.exists(),'Never replace a registered question bank')
    previous=Path('artifacts/global-gpu-study-20261110/run/training')
    old=Path('artifacts/batch-voc-20261110/old-training-items.json')
    items=json.loads(old.read_text())['items']+json.loads((previous/'new-training-items.json').read_text())
    vectors=np.r_[np.load(previous/'old-features.npy',allow_pickle=False),
                  np.load(previous/'new-features.npy',allow_pickle=False)]
    require(len(items)==384 and vectors.shape==(384,1024) and vectors.dtype==np.float32,'Cached training inputs changed')
    require(len({r['question_key'] for r in items})==384,'Duplicate previous fitting questions')
    snapshot=ART/'previous-training-items.json'; features=ART/'previous-features.npy'
    require(not snapshot.exists() and not features.exists(),'Preserve existing registered inputs')
    snapshot.write_text(json.dumps({'items':items,'role':'Previous384 TRAINING questions only; excludes all historical evaluations.'},separators=(',',':'))+'\n')
    with features.open('xb') as handle:np.save(handle,vectors,allow_pickle=False)
    cached_sources=[old,previous/'new-training-items.json',previous/'old-features.npy',previous/'new-features.npy']
    (ART/'PREVIOUS_TRAINING_INPUTS.json').write_text(json.dumps({'questions':384,'features_shape':[384,1024],
        'source_sha256':{str(p):digest(p) for p in cached_sources},'snapshot_sha256':digest(snapshot),
        'features_sha256':digest(features),'new_gpu_forwards':0,'previous_test_labels_used':False},indent=2)+'\n')
    excluded={r['question_key'] for r in items};sources={}
    for p in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(p)]=digest(p)
        for line in p.read_text().splitlines():
            row=json.loads(line)
            if 'question' in row:excluded.add(' '.join(row['question'].split()))
    official=Path('outputs/pinned-gsm8k/train.parquet')
    expected=json.loads(Path('examples/cohorts/batch-voc-20261110/manifest.json').read_text())['official_train_parquet_sha256']
    require(digest(official)==expected,'Pinned official data changed')
    rows=pq.read_table(official).to_pylist()
    order=sorted(range(len(rows)),key=lambda i:hashlib.sha256(('joint-v2-20261111:'+rows[i]['question']).encode()).hexdigest())
    selected=[]
    for i in order:
        key=' '.join(rows[i]['question'].split())
        if key in excluded:continue
        excluded.add(key);selected.append({'id':f'gsm8k:train:{i}','question':rows[i]['question'],
            'answer':rows[i]['answer'].rsplit('####',1)[1].strip(),'grader':'numeric_v2'})
        if len(selected)==256:break
    require(len(selected)==256,'Insufficient fresh questions')
    banks={'train128':selected[:128],'timing8':selected[:8],
        'test64':selected[128:192],'test96':selected[128:224],'test128':selected[128:256]}
    ROOT.mkdir(parents=True);files={};configs={}
    for name,questions in banks.items():
        file=ROOT/(name+'.jsonl');file.write_text(''.join(json.dumps(q)+'\n' for q in questions));files[file.name]=digest(file)
        data=json.loads(Path('configs/batch_voc_train64_data.json').read_text())
        data.update(name='joint-v2-'+name,purpose='evaluation' if name.startswith('test') else 'development')
        data['data'].update(path='../'+file.as_posix(),limit=None)
        config=Path('configs')/('joint_v2_'+name+'_data.json');config.write_text(json.dumps(data,indent=2)+'\n');configs[str(config)]=digest(config)
        spec=json.loads(Path('configs/batch_voc_train64.json').read_text());spec['run_config']=config.name
        spec['repeats']=4 if name=='train128' else 1
        config=Path('configs')/('joint_v2_'+name+'.json');config.write_text(json.dumps(spec,indent=2)+'\n');configs[str(config)]=digest(config)
    registry={'role':'New joint-control training and fresh question-held-out confirmation',
        'old_fit_only_questions':384,'new_train_questions':128,'untouched_test_bank_questions':128,
        'source_official_split':'train','official_train_parquet_sha256':expected,
        'cohort_sha256':files,'config_sha256':configs,'exclusion_inputs_sha256':sources,
        'old_training_snapshot_sha256':digest(snapshot),'cached_old_features_sha256':digest(features),
        'prior_independent64_used_for_diagnosis_only':True,'prior_evaluation_labels_used_for_fitting':False,
        'test_size_rule':'Largest128/96/64 fitting1.25*training_side_timing8_wall*N/8+1200<=remaining protected time.',
        'source_sha256':digest(__file__)}
    (ROOT/'manifest.json').write_text(json.dumps(registry,indent=2)+'\n')
    print(json.dumps({'old_cached_training':384,'fresh_training':128,'untouched_test_bank':128,'new_gpu_started':False}))


if __name__=='__main__':main()
