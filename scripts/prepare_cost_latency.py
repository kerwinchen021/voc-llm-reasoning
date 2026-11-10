"""Freeze fresh resource-measurement inputs; never read B/C action outcomes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.audit_compare_study import digest,require


MODELS=[('0p6b','Qwen/Qwen3-0.6B','c1899de289a04d12100db370d81485cdf75e47ca',True),
        ('1p7b','Qwen/Qwen3-1.7B','70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',False),
        ('4b','Qwen/Qwen3-4B','1cfa9a7208912126459214e8b04321603b3df60c',False)]


def main():
    import pyarrow.parquet as pq
    parquet=Path('outputs/pinned-gsm8k/train.parquet')
    require(digest(parquet)=='ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d',
            'Official training snapshot changed')
    target=Path('examples/cohorts/cost-latency-20261109');require(not target.exists(),'Preserve prior cohort')
    excluded=set();inputs={}
    for path in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        inputs[str(path)]=digest(path)
        for line in path.read_text().splitlines():
            value=json.loads(line)
            if 'question' in value:excluded.add(' '.join(value['question'].split()))
    for path in (Path('artifacts/budget-large-20261109/run/controller.json'),
                 Path('artifacts/full-budget-selection-20261109/controller.json')):
        inputs[str(path)]=digest(path);excluded.update(json.loads(path.read_text())['training_questions'])
    rows=pq.read_table(parquet).to_pylist()
    order=sorted(range(len(rows)),key=lambda i:hashlib.sha256(
        ('cost-latency20261109:'+rows[i]['question']).encode()).hexdigest())
    chosen=[]
    for i in order:
        key=' '.join(rows[i]['question'].split())
        if key in excluded:continue
        excluded.add(key);chosen.append({'id':f'gsm8k:train:{i}','question':rows[i]['question'],
            'answer':rows[i]['answer'].rsplit('####',1)[1].strip(),'grader':'numeric_v2'})
        if len(chosen)==24:break
    require(len(chosen)==24,'Insufficient fresh development questions')
    target.mkdir();files={};configs={}
    for name,items in [('bank24',chosen),('pilot8',chosen[:8]),('extension8',chosen[8:16]),('extension16',chosen[8:24])]:
        path=target/(name+'.jsonl');path.write_text(''.join(json.dumps(v)+'\n' for v in items));files[path.name]=digest(path)
    for slug,model_id,revision,controllers in MODELS:
        for phase in ('pilot8','extension8','extension16'):
            data=json.loads(Path('configs/budget_large_train_data.json').read_text())
            data.update(name='cost-latency-'+slug+'-'+phase,purpose='development')
            data['model'].update(id=model_id,revision=revision,local_files_only=False)
            data['data'].update(source='jsonl',split='train',partition='all',limit=None,
                path='../'+(target/(phase+'.jsonl')).as_posix())
            path=Path('configs')/('cost_latency_'+slug+'_'+phase+'_data.json')
            require(not path.exists(),'Preserve frozen resource config');path.write_text(json.dumps(data,indent=2)+'\n')
            configs[str(path)]=digest(path)
            spec=json.loads(Path('configs/budget_large_train.json').read_text())
            spec.update(run_config=path.name,repeats=1)
            path=Path('configs')/('cost_latency_'+slug+'_'+phase+'.json')
            require(not path.exists(),'Preserve frozen resource config');path.write_text(json.dumps(spec,indent=2)+'\n')
            configs[str(path)]=digest(path)
    (target/'manifest.json').write_text(json.dumps({'role':'post-pilotA exploratory resource measurement, not a replacement primary test',
        'bank_questions':24,'ids_in_order':[r['id'] for r in chosen],'cohort_sha256':files,
        'official_train_parquet_sha256':digest(parquet),'exclusion_inputs_sha256':inputs,'config_sha256':configs,
        'models':[{'slug':s,'model_id':m,'revision':r,'frozen_controllers_available':c,
                   'revision_evidence_url':'https://huggingface.co/api/models/'+m} for s,m,r,c in MODELS],
        'B_or_C_test_outcomes_read_for_design':False,'pilotA_informed_design':True,
        'actual_models_and_sample_size':'Must be chosen by verified residual compute time and memory before new scores; candidate list is not a claim of completed runs.',
        'source_sha256':digest(__file__)},indent=2)+'\n')
    print('FROZEN24freshdevelopmentquestions;3pinnedcandidatebackbones;noGPUstarted')


if __name__=='__main__':main()
