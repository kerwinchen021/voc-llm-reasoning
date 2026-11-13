"""Fixed384 comparison with disjoint bank selection and a development-only gate."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest
from scripts.dense_stop_design import configurations as original_configurations, MODEL


COHORT = Path('examples/cohorts/token004-tail-fixed384-20261113')
STUDY = Path('artifacts/token004-tail-fixed384-20261113')
GRID = (.030, .040, .055)
ORIGINAL = 'DenseStop_tokens_price_0.04_batch_8'
REFERENCE = 'Fixed_384_batch_8'
NEW_PRIMARY = 'TailVoC_0.04_batch_8'
CALIBRATION_NAMES = (REFERENCE, ORIGINAL, 'TailVoC_0.03_batch_8', NEW_PRIMARY)


def cells():
    names = (REFERENCE, 'Fixed_256_batch_8', 'Fixed_512_batch_8', ORIGINAL)
    old = {r['name']:r for r in original_configurations()}
    result = [old[key] for key in names]
    for price in GRID:
        name = f'TailVoC_{price:g}_batch_8'
        result.append(dict(name=name, configuration_id=MODEL+'::'+name, family='token004_tail',
                           price=price, objective='tokens_tail', batch_size=8))
    return result


def exclusions():
    ids, text = set(), set()
    def absorb(row):
        for field in ('id','problem_id'):
            if isinstance(row.get(field),str): ids.add(row[field])
        for field in ('question','question_key'):
            if isinstance(row.get(field),str): text.add(' '.join(row[field].split()))
    for p in Path('examples/cohorts').rglob('*.jsonl'):
        if COHORT in p.parents: continue
        with p.open() as f:
            for line in f: absorb(json.loads(line))
    for p in Path('examples/cohorts').rglob('manifest*.json'):
        if COHORT not in p.parents: ids.update(re.findall(r'"(gsm8k:(?:test|train):\d+)"', p.read_text()))
    for p in Path('artifacts').rglob('states.jsonl'):
        with p.open() as f:
            for line in f:
                row=json.loads(line); absorb(row.get('state',row))
    for p in Path('artifacts').rglob('manifest.json'):
        ds=json.loads(p.read_text()).get('dataset')
        if isinstance(ds,dict): ids.update(ds.get('ids',[]))
    for name in ('batch-tail-stage-a-20261111/old512-training-items.json',
                 'batch-tail-stage-a-20261111/run/training/new-training-items.json',
                 'advantage-voc-20261112/run/training/new-training-items.json',
                 'dense-stop-20261113/run/training/new-training-items.json'):
        rows=json.loads((Path('artifacts')/name).read_text())
        for row in rows if isinstance(rows,list) else rows['items']:
            absorb(row);absorb(row['state'])
    return ids,text


def prepare():
    import pyarrow.parquet as pq
    if (COHORT/'manifest.json').exists():
        raise ValueError('The cohort is already registered')
    ids,text=exclusions(); keys={}; eligible_counts={}
    for split in ('train','test'):
        path=Path('outputs/pinned-gsm8k')/(split+'.parquet'); records=pq.read_table(path).to_pylist()
        available=[]; unique=set()
        for i,row in enumerate(records):
            pid=f'gsm8k:{split}:{i}';question=' '.join(row['question'].split())
            if pid in ids or question in text or question in unique: continue
            unique.add(question); available.append((hashlib.sha256(('token004-tail-v1:'+pid+':'+question).encode()).digest(),
                         dict(id=pid,question=row['question'],answer=row['answer'].rsplit('####',1)[1].strip(),grader='numeric_v2')))
        eligible_counts[split]=len(available)
        need=128 if split=='train' else 512
        if len(available)<need: raise ValueError('Insufficient untouched questions')
        chosen=[r for _,r in sorted(available)[:need]]
        for r in chosen: text.add(' '.join(r['question'].split()));ids.add(r['id'])
        if split=='train': keys.update(cal64=chosen[:64],dev64=chosen[64:])
        else:
            keys['test512']=chosen
            # Preserve all eight questions in each repeated batch; spread blocks across the test order.
            keys['repeat128']=[row for block in range(0,64,4) for row in chosen[8*block:8*(block+1)]]
    COHORT.mkdir(parents=True,exist_ok=True); hashes={}; cfg_hashes={}
    for phase,rows in keys.items():
        p=COHORT/(phase+'.jsonl');p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));hashes[p.name]=digest(p)
        split='train' if phase in ('cal64','dev64') else 'test'
        cfg=json.loads(Path('configs/frozen_dense_confirm_test64_data.json').read_text())
        cfg.update(name='token004-tail-'+phase,purpose='development' if split=='train' else 'evaluation')
        cfg['data'].update(split=split,path='../'+p.as_posix()); cfg['seeds']=[1337 if phase=='repeat128' else 42]
        data=Path('configs')/f'token004_{phase}_data.json';data.write_text(json.dumps(cfg,indent=2)+'\n')
        spec=json.loads(Path('configs/frozen_dense_confirm_test64.json').read_text());spec['run_config']=data.name
        wrapper=Path('configs')/f'token004_{phase}.json';wrapper.write_text(json.dumps(spec,indent=2)+'\n')
        cfg_hashes.update({str(f):digest(f) for f in (data,wrapper)})
    out=dict(eligible=eligible_counts,cohort_sha256=hashes,config_sha256=cfg_hashes,configurations=cells(),
             tail_model_sha256=digest(STUDY/'tail-model.json'),primary=NEW_PRIMARY,reference=REFERENCE,
             dev_calibration_blocks=32,dev_evaluation_blocks=56,test_evaluation_blocks=448,repeat_evaluation_blocks=48,
             gate='Fixed before development: one primary. At least two more correct than Fixed384 on dev64, full mean tokens within 2%, and lower mean or p95 physical batch time than original token0.04.',
             previous_closed_usd=79.53672484357186,new_allowance_usd=12.,new_stage_hard_limit_usd=91.53672484357186,
             allow_new_label_collection=False,repeat_is_subset=True,solver_answer_budget=4096)
    (COHORT/'manifest.json').write_text(json.dumps(out,indent=2)+'\n');return out


def gate(rows):
    by_name={r['name']:r for r in rows}
    fixed,original,primary=(by_name[n] for n in (REFERENCE,ORIGINAL,NEW_PRIMARY))
    if not all(by_name[n]['questions']==64 and by_name[n]['batches']==8 for n in (REFERENCE,ORIGINAL,NEW_PRIMARY)):
        raise ValueError('Incomplete development comparison')
    ratio=primary['tokens']/fixed['tokens']
    checks=dict(accuracy_signal=primary['correct']-fixed['correct']>=2,matched_tokens=abs(ratio-1)<=.02,
                improved_batch_wall=primary['batch_mean_s']<original['batch_mean_s'] or primary['batch_p95_s']<original['batch_p95_s'])
    return dict(passed=all(checks.values()),checks=checks,primary=NEW_PRIMARY,reference=REFERENCE,
                paired_accuracy_difference_pp=100*(primary['correct']-fixed['correct'])/64,
                token_ratio_vs_fixed384=ratio,all_development_rows=rows)


def summarize(name,blocks):
    rows=[q for block in blocks for q in block['queries']]; walls=[b['wall_seconds'] for b in blocks]
    return dict(name=name,questions=len(rows),batches=len(blocks),correct=sum(int(q['correct']) for q in rows),
                accuracy=float(np.mean([q['correct'] for q in rows])),tokens=float(np.mean([q['full_generated_tokens'] for q in rows])),
                latency_mean_s=float(np.mean([q['latency_seconds'] for q in rows])),batch_mean_s=float(np.mean(walls)),
                batch_p95_s=float(np.quantile(walls,.95)),batch_max_s=max(walls))


if __name__=='__main__':
    r=prepare();print(json.dumps({k:r[k] for k in ('eligible','primary','reference','cohort_sha256')}))
