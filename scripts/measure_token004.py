"""Run the registered batch-eight policy grid with a shared frozen solver."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from scripts.advantage_models import predict
from scripts.audit_compare_study import digest
from scripts.collect_advantage import Features
from scripts.continuous_backend import ContinuousBackend
from scripts.joint_actions_v2 import SPECS
from scripts.measure_dense_stop import select as original_select
from scripts.measure_lora_study import measured
from scripts.token004_design import CALIBRATION_NAMES, COHORT, NEW_PRIMARY, ORIGINAL, REFERENCE, STUDY, cells, gate, summarize
from scripts.token004_tail import choose
from scripts.train_advantage_voc import prior_values
from scripts.train_dense_stop import coherent
from voc_controller.pipeline import initialize, read_jsonl, write_json


OUTPUT = Path('outputs/token004-study')
PARENT = Path('artifacts/dense-stop-20261113/run/model')


def select(cell,states,features,models,prefix_s,feature_s):
    if cell['family']!='token004_tail':
        return original_select(cell,states,features,models,prefix_s,feature_s)
    priors=prior_values([dict(state=s.to_dict()) for s in states],features)
    values=coherent(predict(models['head'],states,priors,hidden=features))
    actions,resources,decision=choose(values,states,models['tail'],cell['price'],models['calibration'])
    return actions,[SPECS[a][1] for a in actions],values,resources,decision


def load_models(calibration):
    def read(p): return json.loads(p.read_text())
    return dict(head=read(PARENT/'head.json'),cost=read(PARENT/'resource-model.json'),
                means=read(PARENT/'mean-gains.json'),tail=read(STUDY/'tail-model.json'),calibration=calibration)


def formal_order(problems, registered_ids):
    """Restore the predeclared physical blocks after the generic loader shuffles a bank."""
    by_id = {p.id: p for p in problems}
    if len(by_id) != len(problems) or len(problems) != len(registered_ids) or set(registered_ids) != set(by_id):
        raise ValueError('Loaded questions differ from the registered formal bank')
    return [by_id[pid] for pid in registered_ids]


def evaluate(phase,names,calibration):
    reg=json.loads((COHORT/'manifest.json').read_text()); seed=1337 if phase=='repeat128' else 42
    expected={'cal64':64,'dev64':64,'test512':512,'repeat128':128}[phase]
    def preflight(cfg,spec,problems):
        if cfg.seeds!=[seed] or cfg.answer_budget!=4096 or len(problems)!=expected or spec['checkpoints']!=[256]:
            raise ValueError('Changed registered solver or question bank')
    _,_,problems,backend,dst,manifest=initialize(f'configs/token004_{phase}.json',OUTPUT/phase,'token004_tail_serving',preflight)
    if (backend.fixture_only or manifest['dataset']['sha256']!=reg['cohort_sha256'][phase+'.jsonl']
            or manifest['source_sha256']!='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7'
            or digest(STUDY/'tail-model.json')!=reg['tail_model_sha256']):
        raise ValueError('Real frozen model, physical inputs and registered bank required')
    if phase in ('test512','repeat128'):
        ids = [row['id'] for row in read_jsonl(COHORT/(phase+'.jsonl'))]
        problems = formal_order(problems, ids)
        manifest['dataset'].update(ids=ids, serving_order='registered physical blocks')
    grid=[c for c in cells() if c['name'] in names]; random.Random(42).shuffle(grid)
    if len(grid)!=len(names):raise ValueError('Unknown or duplicate configuration')
    models=load_models(calibration); extractor=Features(); examples={}; handles={}
    manifest.update(phase=phase,seed=seed,configurations=grid,calibration=calibration,tail_model_sha256=reg['tail_model_sha256'],
                    started_at_utc=datetime.now(timezone.utc).isoformat(),complete_batches=0,expected_batches=expected//8*len(grid))
    write_json(dst/'manifest.json',manifest)
    try:
        with ExitStack() as stack:
            for c in grid:
                p=dst/c['name'];p.mkdir()
                handles[c['name']]=[stack.enter_context((p/(name+'.jsonl')).open('x')) for name in ('states','batches')]
                examples[c['name']]=[]
            engine=stack.enter_context(ContinuousBackend(backend))
            for block in range(expected//8):
                order=block%len(grid)
                for cell in grid[order:]+grid[:order]:
                    if time.time()>int(os.environ['VOC_DEADLINE_EPOCH'])-150:
                        raise TimeoutError('Preserving time for archive and shutdown')
                    name=cell['name']; states,batches=handles[name]; hidden=examples[name]
                    def save_choice(row):
                        states.write(json.dumps(row)+'\n');states.flush()
                    def save_features(values):
                        offset=len(hidden);hidden.extend(values.copy()); return list(range(offset,len(hidden)))
                    b=measured(engine,problems[8*block:8*(block+1)],cell,models,extractor,
                               f'{phase}:{block}:{name}',save_choice,save_features,select,seed=seed)
                    b.update(block_index=block,seed=seed);batches.write(json.dumps(b)+'\n');batches.flush()
                    manifest['complete_batches']+=1
                    progress=dict(phase=phase,block=block,configuration=name,complete_batches=manifest['complete_batches'],
                                  expected_batches=manifest['expected_batches'],utc=datetime.now(timezone.utc).isoformat())
                    write_json(OUTPUT/'progress.json',progress);print(json.dumps(progress),flush=True)
        manifest['status']='complete'
    finally:
        for name,hidden in examples.items():
            if hidden:np.save(dst/name/'features.npy',np.asarray(hidden,np.float32),allow_pickle=False)
        manifest['finished_at_utc']=datetime.now(timezone.utc).isoformat();write_json(dst/'manifest.json',manifest)
    return [summarize(c['name'],read_jsonl(dst/c['name']/'batches.jsonl')) for c in grid]


def resource_scales(directory):
    walls,mean,tail=[],[],[]
    for name in CALIBRATION_NAMES:
        if not name.startswith('TailVoC_'):continue
        for b in read_jsonl(directory/name/'batches.jsonl'):
            pred=b['queries'][0]['decision']['predicted_resources'];walls.append(b['wall_seconds'])
            mean.append(pred['batch_seconds']);tail.append(pred['tail_batch_seconds'])
    if len(walls)!=16:raise ValueError('Need 16 physical batches from the two tail policies')
    return dict(mean_scale=float(np.clip(np.median(np.divide(walls,mean)),.5,2)),
                tail_scale=float(np.clip(np.quantile(np.divide(walls,tail),.90),.5,2)),
                evidence='development resource clocks only',batches=len(walls))


def main(phase):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if phase=='cal64':
        evaluate(phase,CALIBRATION_NAMES,None)
        write_json(OUTPUT/'calibration.json',resource_scales(OUTPUT/phase));return
    calibration_path=OUTPUT/'calibration.json' if phase=='dev64' else STUDY/'calibration.json'
    if phase in ('test512','repeat128') and not json.loads((STUDY/'GATE.json').read_text())['passed']:
        raise ValueError('Development did not qualify for the formal evaluation')
    calibration=json.loads(calibration_path.read_text())
    names=(REFERENCE,ORIGINAL,NEW_PRIMARY) if phase=='repeat128' else [c['name'] for c in cells()]
    rows=evaluate(phase,names,calibration);write_json(OUTPUT/(phase+'-summary.json'),rows)
    if phase=='dev64':write_json(OUTPUT/'GATE.json',gate(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('cal64','dev64','test512','repeat128'))
    main(parser.parse_args().phase)
