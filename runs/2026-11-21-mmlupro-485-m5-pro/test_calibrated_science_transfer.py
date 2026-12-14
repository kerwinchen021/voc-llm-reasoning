"""Transfer the unchanged numerical policy to the registered science development panels."""
from pathlib import Path
from time import perf_counter
from string import ascii_uppercase
from unittest.mock import patch
import fcntl
import json
import sys
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_calibrated_transfer_pilot import candidate,built
from mmlupro_route_confirmation import options
from run_expression_policy_pilot import setup
from run_resume16_transfer import panels
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def actual_menu(question):
    values=options(question)
    if not 2<=len(values)<=len(ascii_uppercase):raise ValueError('Unsupported numerical menu')
    return dict(zip(ascii_uppercase[:len(values)],values,strict=True))


def run(root):
    word,qmodel,plan,_=bind(root);p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'science-transfer';out.mkdir(exist_ok=True)
    f=e/'reserved-transfer/FROZEN.json';cfg=read(f)['policy'];groups=panels(root,word);seeds=[103303,103307]
    assert cfg['caps']==dict(STOP=512,other=448) and cfg['neutral_strength']==.5
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),policy=hash_file(f),implementation=hash_file(Path(candidate.__code__.co_filename)),
        parser='Actual number of offered numeric values, otherwise identical to original five-choice parser. Validate equality on all 896 old menu strings. No new text, options or padding submitted.',seeds=seeds,inputs={n:r[-1] for n,r in groups.items()},scope='Untuned frozen MathQA policy evaluated on all exposed science development questions: ARC-Challenge23, ARC-Easy7, SciQ26. Real end-to-end candidate and complete Original70 per paired hardware batch in counterbalanced order. No interim decisions, tuning or formal items. Mask reference labels from both inference arms; grade after execution. Same solver, actual option count, two CPU lookups and mixed neural/CPU accounting as frozen. Warm shared immutable indices/model outside timers, time setup separately. Preserve original rows and costs, re-score against author labels for the audit.'))
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    start=perf_counter();b,_,_=v60.gate.backend_for(REG,plan)
    math={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    assert all(actual_menu(q["question"])==built.expanded.measured.numeric_choices(q["question"]) for q in math.values())
    indices=setup(p,math);setup_s=perf_counter()-start;receipts={};outputs={};elapsed={}
    for name,(panel,questions,prior,_,_) in sorted(groups.items()):
        seed=int(Path(name).stem.split('-')[-1]);batch=int(Path(name).stem.split('-')[-2])
        order=['candidate','original'] if (batch+seeds.index(seed))%2==0 else ['original','candidate']
        pairs=[(Problem(q['id'],q['question'],'-987654321',q['grader']),seed) for q in questions]
        file=out/name
        if not file.exists():
            arms={}
            for arm in order:
                tick=perf_counter()
                if arm=='candidate':
                    with patch.object(built.expanded.measured,'numeric_choices',actual_menu):
                        data=candidate(b,qmodel,pairs,indices,cfg['lexical_threshold'])
                    sec=perf_counter()-tick
                else:
                    result=baseline(b,qmodel,v60,pairs);sec=result['seconds'];data={}
                    for r in result['rows']:
                        raw=r['raw'];data[r['problem_id']]=dict(route='original',text=(raw.get('answer') or {}).get('text',''),calls=[[r['input_tokens_submitted'],r['output_tokens']]],record=r)
                arms[arm]=dict(rows=data,seconds=sec)
            atomic(file,dict(registration=reg,order=order,seed=seed,arms=arms,setup=setup_s))
        d=read(file);assert d['registration']==reg and d['order']==order;receipts[name]=hash_file(file)
        for a,arm in d['arms'].items():
            tt=elapsed.setdefault(panel,{}).setdefault(seed,{});tt[a]=tt.get(a,0.)+arm['seconds']
            assert set(arm['rows'])=={q['id'] for q in questions}
            for q in questions:
                k=q['id'];v=arm['rows'][k];calls=v['calls'];gen=sum(g for _,g in calls)
                if a=='original':
                    r=v['record'];assert gen==len(r['original_state']['reasoning'])+sum(len((r['raw'].get(z) or {}).get('token_ids',[])) for z in ('answer','continuation'))
                row=outputs.setdefault(panel,{}).setdefault(k,{}).setdefault(seed,{})
                row[a]=[int(grade_answer(v['text'],q['answer'],q['grader']).correct),gen,gen+sum(t for t,_ in calls)]
                if a=='candidate':row['route']=v['route']
        print(name,[(a,round(d['arms'][a]['seconds'],2)) for a in order],flush=True)
    report_by={}
    for panel,records in outputs.items():
        arrays={a:np.array([[v[s][a] for v in records.values()] for s in seeds]) for a in ('candidate','original')}
        diff=arrays['candidate'][:,:,0]-arrays['original'][:,:,0]
        report_by[panel]=dict(n=len(records),paired=report(arrays['candidate'],arrays['original']),elapsed=elapsed[panel],
            wins=(diff>0).sum(axis=1).tolist(),losses=(diff<0).sum(axis=1).tolist(),routes={s:{a:sum(v[s]['route']==a for v in records.values()) for a in ('native','trusted','retrieval')} for s in seeds})
    atomic(out/'AUDIT.json',dict(registration=reg,policy=hash_file(f),seeds=seeds,panels=report_by,receipts=receipts,rows=outputs))
    print({k:v['paired']['totals'] for k,v in report_by.items()})


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
