"""Measure a 224-token native option for learning a budget with a sampling margin."""
import fcntl
import json
from fractions import Fraction
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from evaluate_rotated_option_adapter import incumbent
from measure_native_budget_split import CUE
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from measure_stop_release import raw_rows,SEEDS
from mmlupro_blind_fusion_live import scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer


def run(root,panel):
    assert panel in ('source','transfer','transfer175')
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'native-reserve';out.mkdir(exist_ok=True)
    stage=out/panel;stage.mkdir(exist_ok=True)
    evidence=[e/'stop-release/value/conservative/FROZEN.json',e/'executable/FROZEN.json']
    if panel!='source':evidence.append(out/'FROZEN.json')
    if panel=='transfer175':
        transfer=read(out/'TRANSFER.json')
        assert transfer['result']['meets'] and read(out/'SOURCE.json')['result']['meets']
        evidence.append(out/'TRANSFER.json')
    reg=register(stage/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),parents=[hash_file(f) for f in evidence],
        seeds=SEEDS,cap=224,scope='Keep existing trusted and lexical branches. Compare current incumbent against shortening the remaining post-Q native stream to 224, with an actual calibrated option read only if needed. '
        'Charge two preceding symbolic queries, selected suffix and full conditional and neutral requests. Historical matched native prefix, grade each observed exit. Source and older transfer are development. '
        'Use 175 only after both development groups pass. No held-out question accessed.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    ids,base,orig,eligible=incumbent(root,p,e,bank,panel);ids2=[k for k in ids if k in eligible];raw=raw_rows(ids2)
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);backend,_,_=v60.gate.backend_for(REG,plan);scorer=scorer_for(backend)
    neutral=backend.encode(CUE);records={};receipts={};total_seconds=0
    for batch in range(0,len(ids2),12):
        group=ids2[batch:batch+12];path=stage/f'{batch//12:03}.json'
        if not path.exists():
            tick=perf_counter();rows={}
            for k in group:
                q=bank[k];values=options(q['question']);suffixes=[backend.encode(v+'}') for v in values]
                query=len(backend.encode(q['question']));prior=None;results={}
                for s in SEEDS:
                    v=at_cap(backend,raw[k,s],224,values);text=v['text'];g=v['gen'];t=v['total']+2*query
                    if v['read']:
                        if prior is None:prior=np.array(scorer(backend,neutral,suffixes))
                        old=v['read'];idx=int((np.array(old['scores'])-.5*prior).argmax())
                        diff=len(suffixes[idx])-old['generated'];g+=diff;t+=diff+len(neutral)+len(values)*(max(map(len,suffixes))-1)
                        text=r'\boxed{'+values[idx]+'}'
                    results[str(s)]=dict(text=text,phase=v['phase'],metrics=[int(grade_answer(text,q['answer'],q['grader']).correct),g,t],raw=v)
                rows[k]=dict(seeds=results,prior=prior.tolist() if prior is not None else None)
            atomic(path,dict(registration=reg,rows=rows,seconds=perf_counter()-tick))
        d=read(path);assert d['registration']==reg and list(d['rows'])==group
        receipts[path.name]=hash_file(path);records.update(d['rows']);total_seconds+=d['seconds']
    cap=base.copy()
    for i,k in enumerate(ids):
        if k in records:
            cap[:,i]=[records[k]['seeds'][str(s)]['metrics'] for s in SEEDS]
    atomic(stage/'AUDIT.json',dict(registration=reg,receipts=receipts,ids=ids,native=ids2,seeds=SEEDS,base=base.tolist(),reference=orig.tolist(),short=cap.tolist(),measured_seconds=total_seconds))
    print(panel,len(records),cap.sum(axis=1).tolist(),flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root,sys.argv[2])
