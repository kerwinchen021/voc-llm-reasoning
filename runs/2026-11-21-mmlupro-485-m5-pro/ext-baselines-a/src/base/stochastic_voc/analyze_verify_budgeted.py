"""Check the paired semantic VERIFY results and report accuracy and token deltas."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_early import question_type
from stochastic_voc.budget_online_analysis import assert_numeric_equal
from stochastic_voc.data import digest,write
from stochastic_voc.verify_budgeted import CAPS,final_grade
from stochastic_voc.verify_budgeted_fit import choose,predict
from stochastic_voc.verify_budgeted_online import ARMS,FROZEN,ORIGINAL,verify_inputs
from voc_baseline.data import load_problems
from voc_controller.pipeline import grade,read_jsonl,settings
from voc_controller.state import State,eligible


def effect(left,right,seed=78221):
    def means(rows):
        grouped=defaultdict(list)
        for r in rows:
            grouped[r['problem_id']].append((r['correct'],r['full_generated_tokens']))
        return sorted(grouped),np.asarray([np.mean(grouped[q],axis=0) for q in sorted(grouped)])
    ids,x=means(left)
    other,y=means(right)
    assert ids==other
    draw=np.random.default_rng(seed).integers(0,len(ids),size=(4000,len(ids)))
    a,b=x[draw].mean(axis=1),y[draw].mean(axis=1)
    delta=a[:,0]-b[:,0]
    saving=1-a[:,1]/b[:,1]
    return dict(questions=len(ids),accuracy_difference=dict(mean=float((x-y).mean(axis=0)[0]),
        ci95=np.quantile(delta,[.025,.975]).tolist()),output_saving=dict(mean=float(1-x[:,1].mean()/y[:,1].mean()),
        ci95=np.quantile(saving,[.025,.975]).tolist()))


def audit(root,reg):
    plan=verify_inputs(reg,digest(reg))
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['status']=='complete' and not manifest['errors'] and not manifest['fixture_only']
    assert not manifest['confirmation_generated'] and manifest['registration_sha256']==digest(reg)
    config,_=settings(reg.with_name('controller.json'))
    problems={p.id:p for p in load_problems(config.data)[0]}
    frozen=json.loads(FROZEN.read_text())
    original=FrozenQAdapter(ORIGINAL,expected_sha256=frozen['original_sha256'])
    episodes=read_jsonl(root/'episodes.jsonl')
    rows=read_jsonl(root/'records.jsonl')
    by_key={(r['problem_id'],r['seed'],r['arm']):r for r in rows}
    expected={(q,s) for q in plan['question_ids'] for s in plan['seeds']}
    assert len(episodes)==len(expected)==manifest['completed_states']
    assert {(r['problem_id'],r['seed']) for r in episodes}==expected
    assert len(by_key)==len(rows)==len(expected)*len(ARMS)
    arms=defaultdict(list)
    profiles=defaultdict(Counter)
    repairs=Counter()
    for case in episodes:
        pid,seed=case['problem_id'],case['seed']
        problem=problems[pid]
        first,incumbent=(State.from_dict(case[k]) for k in ('first','original'))
        assert first.problem_id==incumbent.problem_id==pid and first.prefix_seed==incumbent.prefix_seed==seed
        raw=case['original_action']
        ref=by_key[pid,seed,'original70_greedy']
        assert original.predict(incumbent,eligible(incumbent,512,4096))[0]==raw['action']
        assert raw['state_id']==incumbent.id and raw['cost']['complete']
        assert grade(dict(raw),problem)['correct']==ref['correct']
        assert ref['full_generated_tokens']==len(incumbent.reasoning)+raw['cost']['generated_tokens']
        forecasts=predict(frozen['model'],first)
        candidate=choose(forecasts,frozen['recipe'])
        assert candidate==case['candidate']
        assert_numeric_equal(forecasts[0],case['gain_prediction'])
        assert_numeric_equal(forecasts[1],case['token_prediction'])
        options=case['options']
        for action,option in options.items():
            if option.get('original_fallback'):
                assert option['correct']==ref['correct']
                if action=='ORIGINAL':
                    assert option['full_generated_tokens']==ref['full_generated_tokens']+len(first.reasoning)
                continue
            if action=='RESTART':
                observed=option['raw_original']
                assert observed['state_id']==first.id
                assert grade(dict(observed),problem)['correct']==option['correct']
                assert option['full_generated_tokens']==len(first.reasoning)+observed['cost']['generated_tokens']
                continue
            state=State.from_dict(option['state'])
            assert len(state.reasoning)<=CAPS[action] and state.reasoning[:len(first.reasoning)]==first.reasoning
            raw_answer=option['raw_answer']
            computed,changed=final_grade(raw_answer['text'],problem.answer,problem.grader)
            assert changed==option['repair'] and computed.correct==option['correct']
            assert option['full_generated_tokens']==len(state.reasoning)+len(raw_answer['token_ids'])
            if action==candidate and changed:
                before=grade_anchor(raw_answer['text'],problem)
                repairs.update(triggered=1,gain=int(computed.correct and not before),
                               harm=int(before and not computed.correct))
        for arm,key in zip(ARMS,(candidate,None,'STOP','VERIFY96','VERIFY128'),strict=True):
            row=by_key[pid,seed,arm]
            if key is not None:
                for metric in ('correct','full_generated_tokens','input_tokens_submitted'):
                    assert row[metric]==options[key][metric]
            if arm=='learned_verify':
                assert_numeric_equal(row['predicted_selected_full_tokens'],forecasts[1][candidate])
            arms[arm].append(row)
        stop=options['STOP']
        profile=profiles[question_type(problem.question)]
        profile.update(states=1,scheduled_verification=int(candidate.startswith('VERIFY')))
        for arm in ('VERIFY96','VERIFY128'):
            review=options[arm]
            profile.update({f'{arm}_rescues':int(review['correct'] and not stop['correct']),
                            f'{arm}_harms':int(stop['correct'] and not review['correct']),
                            f'{arm}_extra_tokens':review['full_generated_tokens']-stop['full_generated_tokens']})
    gate,ref=arms['learned_verify'],arms['original70_greedy']
    a=np.asarray([r['full_generated_tokens'] for r in gate])
    forecast=np.asarray([r['predicted_selected_full_tokens'] for r in gate])
    primary=effect(gate,ref)
    return dict(status='audited',questions=len(problems),pairs=len(expected),fresh_confirmation_used=False,
        model=manifest['model']['model_id'],primary=primary,timing_scope=manifest['timing_scope'],
        arms={k:dict(correct=sum(r['correct'] for r in v),accuracy=float(np.mean([r['correct'] for r in v])),
                     output=float(np.mean([r['full_generated_tokens'] for r in v])),
                     input=float(np.mean([r['input_tokens_submitted'] for r in v])),
                     choices=dict(Counter(r['action'] for r in v))) for k,v in arms.items()},
        seeds={str(s):effect([r for r in gate if r['seed']==s],[r for r in ref if r['seed']==s])
               for s in plan['seeds']},verification_case_types={k:dict(v) for k,v in profiles.items()},
        repair_effect=dict(repairs),selected_token_wape=float(np.abs(a-forecast).sum()/a.sum()),
        token_predicted_mean=float(forecast.mean()),token_observed_mean=float(a.mean()),
        accuracy_target_met=primary['accuracy_difference']['mean']>=.001,
        token_target_met=primary['output_saving']['mean']>=.50,
        source_hashes={name:digest(root/name) for name in ('manifest.json','episodes.jsonl','records.jsonl')})


def grade_anchor(text,problem):
    from voc_baseline.grading import grade_answer
    return grade_answer(text,problem.answer,problem.grader).correct


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    parser.add_argument('registration',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    write(args.output,audit(args.results,args.registration))
