"""Append missing frozen interventions after interruption; never retry by score.

Prior outcome records are parsed only for structural keys and copied as opaque
bytes. No accuracy, answer, utility or favorable-retry selection occurs here.
Each invocation writes a new immutable segment, never an old run directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from scripts.audit_compare_study import digest, require
from scripts.audit_budget_trial import CORE_SHA
from scripts.budget_gain import BUDGETS
from scripts.budget_trial import choices
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.pipeline import grade, initialize, write_json
from voc_controller.state import State, checkpoint


def records(path):
    """Return exact newline-terminated records and an untouched partial tail."""
    raw=Path(path).read_bytes();parts=raw.splitlines(keepends=True);complete=[];tail=b''
    for index,line in enumerate(parts):
        if not line.endswith(b'\n'):
            require(index==len(parts)-1,'Nonfinal partial JSONL record');tail=line;continue
        require(line.strip(),'Blank JSONL record')
        complete.append((json.loads(line),line))
    return complete,tail


def prior_index(directories,planned_ids):
    """Inspect identity/eligibility only; correctness is never accessed."""
    items=[];state_bytes={};rows={};row_bytes={};sources=[]
    for directory in map(Path,directories):
        saved,stail=records(directory/'states.jsonl')
        previous_ids=[]
        for index,(item,line) in enumerate(saved):
            state=State.from_dict(item['state']);sid=state.id
            require(item['state_id']==sid and index<len(planned_ids) and
                    state.problem_id==planned_ids[index],'Prior states must follow the frozen question order')
            require(sid not in previous_ids,'Duplicate prior state');previous_ids.append(sid)
            if index<len(items):
                require(items[index]['state_id']==sid and state_bytes[sid]==line,'Prior prefix bytes changed')
            else:items.append(item);state_bytes[sid]=line
        saved_rows,rtail=records(directory/'rollouts.jsonl')
        indexed={i['state_id']:i for i in items}
        for row,line in saved_rows:
            key=(row['state_id'],row['budget'],row['repeat'])
            require(key not in rows,'Duplicate prior intervention key')
            require(key[0] in indexed and key[1] in indexed[key[0]]['available_budgets'] and
                    type(key[2]) is int and key[2] in (0,1),'Unexpected prior intervention key')
            require(row['problem_id']==indexed[key[0]]['state']['problem_id'],'Prior question identity changed')
            require(row['status'] in ('ok','invalid_answer','premature_eos') and row['cost']['complete'],
                    'Failed prior observation must be retained, never silently retried')
            rows[key]=row;row_bytes[key]=line
        require(not (directory/'errors.jsonl').read_bytes(),'Prior checkpoint errors must not be silently replaced')
        sources.append({'files_sha256':{n:digest(directory/n) for n in
            ('states.jsonl','rollouts.jsonl','errors.jsonl','manifest.json')},
            'complete_states':len(saved),'complete_rollouts':len(saved_rows),
            'partial_state_tail_bytes':len(stail),'partial_rollout_tail_bytes':len(rtail),
            'partial_state_tail_sha256':hashlib.sha256(stail).hexdigest(),
            'partial_rollout_tail_sha256':hashlib.sha256(rtail).hexdigest()})
    # A state was always flushed before its branches. Preserve every such state,
    # including the last, partly forked question; only absent keys are generated.
    return items,state_bytes,rows,row_bytes,sources


def ordered_keys(items):
    result=[]
    for index,item in enumerate(items):
        available=item['available_budgets'];offset=index%len(available)
        order=available[offset:]+available[:offset]
        result.extend((item['state_id'],budget,repeat) for repeat in (0,1) for budget in order)
    return result


def run(origin,priors,output,recovery_commit):
    origin=Path(origin);output=Path(output)
    require(len(recovery_commit)==40 and all(c in '0123456789abcdef' for c in recovery_commit),
            'Need the registered recovery implementation commit')
    model_path=origin/'controller.json';blind_path=origin/'budget-blind.json'
    model=json.loads(model_path.read_text());blind=json.loads(blind_path.read_text())
    original=json.loads((origin/'evaluation/manifest.json').read_text())
    plan=json.loads((origin/'frozen-evaluation-plan.json').read_text())
    require(original['status']!='complete','Use the original completed run rather than recovering it')
    def preflight(config,spec,problems):
        require(spec['checkpoints']==[256] and spec['repeats']==2 and spec['remaining_tokens']==5632 and
                config.answer_budget==4096,'Frozen recovery settings changed')
        require(config.data.split=='test' and config.purpose=='evaluation' and config.backend=='vllm',
                'Recovery must use the original held-out real solver')
        require(len(problems)==plan['test_questions']==150,'Original primary sample size changed')
        require(set(model['training_questions'])==set(blind['training_questions']) and
                not set(model['training_questions'])&{' '.join(p.question.split()) for p in problems},
                'Frozen model membership or train/test separation changed')
    # This uses the original immutable config at its original absolute path.
    config,spec,problems,backend,destination,manifest=initialize(origin/'test-config.json',output,
                                                                'budget_recovery_segment',preflight)
    require(manifest['git_commit']==recovery_commit,'Executed recovery workspace differs from registered commit')
    require(manifest['source_sha256']==CORE_SHA,'Frozen inference packages changed')
    require(backend.metadata==original['model']==model['solver_model']==blind['solver_model'],
            'Frozen backend, versions, device or weights changed')
    require(config.to_dict()['sampling']==model['sampling']==original['run_config']['sampling'],
            'Frozen sampling changed')
    require(digest(model_path)==plan['models']['controller.json'] and
            digest(blind_path)==plan['models']['budget-blind.json'],'Frozen model bytes changed')
    ids=[p.id for p in problems]
    require(ids==original['dataset']['ids'],'Original shuffled order changed')
    items,state_bytes,old_rows,old_bytes,sources=prior_index(priors,ids)
    started=time.perf_counter()
    manifest.update(recovery_commit=recovery_commit,recovery_source_sha256=digest(__file__),
        original_actor_commit=original['git_commit'],original_plan_sha256=digest(origin/'frozen-evaluation-plan.json'),
        prior_segments=sources,fixture_only=False,budget_levels=list(BUDGETS),
        frozen_controller_sha256=digest(model_path),frozen_blind_sha256=digest(blind_path),
        timing_scope='single_request_solo_no_prefix_cache',
        budget_order='cyclic by original problem index; repeat0 then1',
        selection_rule='generate absent structural keys only; never inspect correctness',
        new_states=0,new_rollouts=0,checkpoint_errors=0,rollout_errors=0)
    write_json(destination/'manifest.json',manifest)
    try:
        with (destination/'states.jsonl').open('xb') as states,(destination/'rollouts.jsonl').open('xb') as rows,\
                (destination/'errors.jsonl').open('x') as errors:
            for item in items:states.write(state_bytes[item['state_id']])
            states.flush()
            for index,problem in enumerate(problems):
                if index<len(items):item=items[index];state=State.from_dict(item['state'])
                else:
                    state=checkpoint(backend,problem,256,5632,42)
                    available=list(BUDGETS) if state.finish_reason=='length' else [0]
                    item={'state_id':state.id,'state':state.to_dict(),'available_budgets':available,
                          'policies':choices(model,state,available,blind),'fixture_only':False}
                    states.write((json.dumps(item)+'\n').encode());states.flush();items.append(item)
                    manifest['new_states']+=1
                available=item['available_budgets'];offset=index%len(available)
                order=available[offset:]+available[:offset]
                for repeat in (0,1):
                    for budget in order:
                        key=(state.id,budget,repeat)
                        if key in old_rows:continue
                        seed=derived_seed(state.prefix_seed,state.id,f'rollout:{repeat}')
                        row=grade(execute(backend,state,'CONTINUE' if budget else 'STOP',max(1,budget),
                                          4096,seed,['STOP','CONTINUE']),problem)
                        row.update(budget=budget,repeat=repeat,fixture_only=False,timing_scope=manifest['timing_scope'])
                        rows.write((json.dumps(row)+'\n').encode());rows.flush();manifest['new_rollouts']+=1
                        manifest['rollout_errors']+=row['status'] in ('runtime_error','grading_error','unresolved_gold')
                manifest.update(total_states_seen=len(items),wall_s=time.perf_counter()-started)
                write_json(destination/'manifest.json',manifest)
                print(json.dumps({'recovery_problem_done':problem.id,'new_rollouts':manifest['new_rollouts'],
                                  'new_states':manifest['new_states'],'wall_s':manifest['wall_s']}),flush=True)
        require(not manifest['rollout_errors'],'Preserve unsuccessful segment; no outcome-based retries')
        manifest['status']='complete'
    except BaseException:
        manifest['status']='interrupted';raise
    finally:
        manifest['wall_s']=time.perf_counter()-started
        write_json(destination/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('origin','output','recovery-commit'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--prior-evaluation',action='append',required=True);args=parser.parse_args()
    run(args.origin,args.prior_evaluation,args.output,args.recovery_commit)


if __name__=='__main__':main()
