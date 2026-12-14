"""Replay the frozen native-checkpoint gate and verify token accounting."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online_analysis import assert_numeric_equal, contrast, point
from stochastic_voc.data import digest, write
from stochastic_voc.verify_draft_bridge import ORIGINAL, verify_inputs
from stochastic_voc.verify_early_fit import choose, estimate
from stochastic_voc.verify_early_online import ARMS, FROZEN
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import grade, read_jsonl, settings
from voc_controller.state import State, eligible


def question_type(question):
    words=question.lower()
    if 'average' in words:
        return 'average'
    if any(word in words for word in ('total','combined','altogether','in all')):
        return 'aggregate'
    if any(word in words for word in (' each',' per ','twice','times as')):
        return 'rate_or_multiplier'
    return 'other'


def audit(root,register,*,frozen_file=FROZEN,forecast_action=estimate,choose_action=choose):
    p=verify_inputs(register,digest(register))
    m=json.loads((root/'manifest.json').read_text())
    assert m['status']=='complete' and not m['errors'] and not m['fixture_only']
    assert m['registration_sha256']==digest(register) and not m['confirmation_generated']
    assert p['arms']==list(ARMS)
    cfg,_=settings(register.with_name('controller.json'))
    problems={q.id:q for q in load_problems(cfg.data)[0]}
    frozen=json.loads(frozen_file.read_text())
    cap=p.get('initial_cap',32)
    baseline=FrozenQAdapter(ORIGINAL,expected_sha256=frozen['original_sha256'])
    episodes=read_jsonl(root/'episodes.jsonl')
    rows=read_jsonl(root/'records.jsonl')
    records={(r['problem_id'],r['policy_seed'],r['arm']):r for r in rows}
    expected={(q,s) for q in p['question_ids'] for s in p['seeds']}
    assert len(episodes)==len(expected)==m['completed_states']
    assert {(r['problem_id'],r['prefix_seed']) for r in episodes}==expected
    assert len(records)==len(rows)==len(expected)*len(ARMS)
    groups=defaultdict(list)
    diagnostics=Counter()
    matched_feedback=Counter()
    by_question_type=defaultdict(Counter)
    for e in episodes:
        q,s=e['problem_id'],e['prefix_seed']
        problem=problems[q]
        early,progressed,orig=(State.from_dict(e[k]) for k in ('early','advanced','original_state'))
        assert early.problem_id==progressed.problem_id==orig.problem_id==q
        assert early.prefix_seed==progressed.prefix_seed==orig.prefix_seed==s
        assert len(early.reasoning)<=cap and len(progressed.reasoning)<=128
        assert progressed.reasoning[:len(early.reasoning)]==early.reasoning
        forecasts=forecast_action(frozen['model'],early)
        assert_numeric_equal(forecasts[0],e['gain_prediction'])
        assert_numeric_equal(forecasts[1],e['token_prediction'])
        assert choose_action(forecasts,frozen['recipe'])==e['choices']['early_gate']
        ref=records[q,s,'original70_greedy']
        raw=e['original_outcome']
        assert orig.id==raw['state_id']
        assert baseline.predict(orig,eligible(orig,512,4096))[0]==raw['action']==ref['action']
        assert grade(dict(raw),problem)['correct']==ref['correct']
        assert ref['full_generated_tokens']==len(orig.reasoning)+raw['cost']['generated_tokens']
        groups['original70_greedy'].append(ref)
        for arm,choice in e['choices'].items():
            row,path=records[q,s,arm],e['pathways'][choice]
            assert row['action']==choice and row['cost_complete']
            if path.get('original_fallback'):
                state=early if choice in ('ORIGINAL','STOP') else progressed
                count=ref['full_generated_tokens']+len(state.reasoning)
                correct=ref['correct']
            elif choice=='RESTART':
                restart=path['raw_restart']
                assert restart['state_id']==early.id
                count=len(early.reasoning)+restart['cost']['generated_tokens']
                correct=grade(dict(restart),problem)['correct']
            else:
                state=early if choice=='STOP' else progressed
                count=len(path['terminal_token_ids'])+len(state.reasoning)
                correct=grade_answer(path['terminal_text'],problem.answer,problem.grader).correct
            assert count==row['full_generated_tokens'] and correct==row['correct']
            assert_numeric_equal(row['predicted_selected_full_tokens'],forecasts[1].get(choice,forecasts[1]['ORIGINAL']))
            groups[arm].append(row)
        gate=records[q,s,'early_gate']
        verify=records[q,s,'fixed_verify']
        stop=records[q,s,'fixed_early_stop']
        diagnostics['actual_gate_verifications']+=bool(gate.get('actual_verify'))
        diagnostics['fixed_verification_possible']+=bool(verify.get('actual_verify'))
        diagnostics['fixed_macro_rescued_early_stop']+=verify['correct'] and not stop['correct']
        diagnostics['fixed_macro_harmed_early_stop']+=stop['correct'] and not verify['correct']
        profile=by_question_type[question_type(problem.question)]
        profile.update(states=1,explicit_numeric_mentions=len(re.findall(r'\d+(?:\.\d+)?',problem.question)),
            chosen_verify_routes=int(gate['action'].startswith('VERIFY')),
            actual_feedback=int(bool(gate.get('actual_verify'))),
            advance_rescues=int(verify['correct'] and not stop['correct']),
            advance_harms=int(stop['correct'] and not verify['correct']),
            advance_extra_tokens=verify['full_generated_tokens']-stop['full_generated_tokens'])
        paired_no_feedback=e.get('arithmetic_no_feedback')
        if paired_no_feedback is not None:
            assert verify['actual_verify'] and not paired_no_feedback['actual_verify']
            assert verify['terminal_seed']==paired_no_feedback['terminal_seed']
            assert len(progressed.reasoning)+len(paired_no_feedback['terminal_token_ids'])==paired_no_feedback['full_generated_tokens']
            ordinary=grade_answer(paired_no_feedback['terminal_text'],problem.answer,problem.grader).correct
            assert ordinary==paired_no_feedback['correct']
            matched_feedback.update(eligible_states=1,improved=int(verify['correct'] and not ordinary),
                harmed=int(ordinary and not verify['correct']),both_correct=int(ordinary and verify['correct']),
                both_incorrect=int(not ordinary and not verify['correct']),
                incremental_tokens=verify['full_generated_tokens']-paired_no_feedback['full_generated_tokens'])
    chosen,ref=groups['early_gate'],groups['original70_greedy']
    observed=np.asarray([r['full_generated_tokens'] for r in chosen])
    forecasts=np.asarray([r['predicted_selected_full_tokens'] for r in chosen])
    by_action={}
    for name in {r['action'] for r in chosen}:
        selected=np.asarray([r['action']==name for r in chosen])
        actual=observed[selected]
        predicted=forecasts[selected]
        by_action[name]=dict(states=int(selected.sum()),predicted_mean=float(predicted.mean()),
            observed_mean=float(actual.mean()),wape=float(np.abs(actual-predicted).sum()/actual.sum()))
    primary=contrast(chosen,ref)
    return dict(status='audited',model=m['model']['model_id'],questions=len(problems),paired_states=len(expected),
        initial_cap=cap,
        arms={k:point(rr) for k,rr in groups.items()},
        correct_counts={k:sum(r['correct'] for r in rr) for k,rr in groups.items()},
        primary=primary,vs_fixed_verify=contrast(chosen,groups['fixed_verify']),
        vs_early_stop=contrast(chosen,groups['fixed_early_stop']),mechanism=dict(diagnostics),
        matched_arithmetic_feedback=dict(matched_feedback),
        advance_vs_stop_by_question_type={k:dict(v) for k,v in by_question_type.items()},
        per_seed={str(s):contrast([r for r in chosen if r['policy_seed']==s],
                                  [r for r in ref if r['policy_seed']==s]) for s in p['seeds']},
        selected_token_wape=float(np.abs(observed-forecasts).sum()/observed.sum()),
        token_forecast=dict(predicted_mean=float(forecasts.mean()),observed_mean=float(observed.mean()),
            relative_bias=float((forecasts.sum()-observed.sum())/observed.sum()),by_action=by_action),
        target_accuracy_point_pass=primary['correct_difference']['mean']>=.001,
        target_token_point_pass=primary['full_generated_tokens_saving_fraction']['mean']>=.5,
        reserved_used=False,hashes={name:digest(root/name) for name in ('manifest.json','episodes.jsonl','records.jsonl')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    parser.add_argument('registration',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--shorter',action='store_true')
    args=parser.parse_args()
    if args.shorter:
        from stochastic_voc.verify_shorter_fit import choose as shorter_choose, estimate as shorter_estimate
        from stochastic_voc.verify_shorter_online import FROZEN as shorter_frozen
        results=audit(args.results,args.registration,frozen_file=shorter_frozen,
                      forecast_action=shorter_estimate,choose_action=shorter_choose)
    else:
        results=audit(args.results,args.registration)
    write(args.output,results)
