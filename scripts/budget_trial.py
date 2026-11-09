"""Actual paired budget interventions; training batching, solo held-out timing."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from scripts.audit_compare_study import digest,require
from scripts.budget_gain import BUDGETS,PRICES,choose,predictions,canonical_state
from voc_controller.actions import execute
from voc_controller.batching import BatchingBackend
from voc_controller.gain_model import encode,predict_head
from voc_controller.pipeline import grade,initialize,write_json
from voc_controller.state import checkpoint
from voc_baseline.inference import derived_seed


def choices(model,state,available,blind=None):
    saved={}
    for cap in BUDGETS:
        permitted=[b for b in available if b<=cap]
        saved[f'Fixed_{cap}']={'budget':max(permitted),'controller_s':0.,'cap':cap}
        for price in PRICES:
            start=time.perf_counter();values=predictions(model,state.to_dict())
            b=choose(values,available,cap,price,model['risk'],model['widths'])
            saved[f'BudgetVoC_cap_{cap}_lambda_{price:g}']={'budget':b,
                'controller_s':time.perf_counter()-start,'predictions':values,'cap':cap,'price':price}
        start=time.perf_counter()
        probability=max(0.,min(1.,float(predict_head(model['stop_head'],encode(canonical_state(state.to_dict()),model['encoder']))[0])))
        b=0 if probability>=model['confidence_threshold'] else max(permitted)
        saved[f'Confidence_cap_{cap}']={'budget':b,'controller_s':time.perf_counter()-start,'cap':cap,
                                      'stop_probability':probability}
        if blind:
            for price in PRICES:
                start=time.perf_counter();values=predictions(blind,state.to_dict())
                b=choose(values,available,cap,price,blind['risk'],blind['widths'])
                saved[f'BudgetBlind_cap_{cap}_lambda_{price:g}']={'budget':b,'controller_s':time.perf_counter()-start,
                                                               'predictions':values,'cap':cap,'price':price}
    return saved


def run(config_path,output,mode,model_path=None,blind_path=None):
    model=json.loads(Path(model_path).read_text()) if model_path else None
    blind=json.loads(Path(blind_path).read_text()) if blind_path else None
    if blind:require(set(blind['training_questions'])==set(model['training_questions']) and not blind['budget_aware'],
                     'Budget-blind ablation must use identical training questions')
    def preflight(config,spec,problems):
        require(spec['repeats']==2 and spec['checkpoints']==[256] and config.answer_budget==4096 and
                spec['remaining_tokens']==5632,'Budget protocol changed')
        require(config.backend in ('vllm','fixture'),'Budget trial requires frozen fast backend')
        if mode=='test':
            require((config.purpose=='evaluation' or config.backend=='fixture') and config.data.split=='test' and model is not None,'Need frozen held-out model')
            forbidden=set(model['training_questions'])
            require(not forbidden & {' '.join(p.question.split()) for p in problems},'Training/test overlap')
        else:require(config.data.split=='train','Training data must be officialtrain')
    config,spec,problems,backend,destination,manifest=initialize(config_path,output,'collect' if mode=='train' else 'budget_evaluate',preflight)
    if model and not backend.fixture_only:
        for key in ('model_id','resolved_revision','chat_template_sha256','dtype'):
            require(backend.metadata[key]==model['solver_model'][key],'Frozen solver differs from training')
        require(config.to_dict()['sampling']==model['sampling'],'Frozen sampling differs from training')
    manifest.update(purpose='budget_train' if mode=='train' else 'budget_evaluate',budget_levels=list(BUDGETS),
        timing_scope='training_batch_context' if mode=='train' else 'single_request_solo_no_prefix_cache',
        budget_order='cyclic by problem index; repeat0 then1',
        frozen_controller_sha256=digest(model_path) if model_path else None)
    if blind:manifest['frozen_blind_sha256']=digest(blind_path)
    counts={'states':0,'rollouts':0,'checkpoint_errors':0,'rollout_errors':0};started=time.perf_counter()
    write_json(destination/'manifest.json',manifest)
    def intervention(adapter,state,budget,repeat,problem):
        seed=derived_seed(state.prefix_seed,state.id,f'rollout:{repeat}')
        row=grade(execute(adapter,state,'STOP' if budget==0 else 'CONTINUE',max(1,budget),4096,seed,['STOP','CONTINUE']),problem)
        row.update(budget=budget,repeat=repeat,fixture_only=backend.fixture_only,
                   timing_scope=manifest['timing_scope'])
        return row
    try:
        with (destination/'states.jsonl').open('x') as states,(destination/'rollouts.jsonl').open('x') as rows,(destination/'errors.jsonl').open('x') as errors:
            # Each training question forks in parallel; held-out interventions always run solo.
            with BatchingBackend(backend) if mode=='train' else NullContext(backend) as adapter:
                for index,problem in enumerate(problems):
                    try:state=checkpoint(backend,problem,256,5632,42)
                    except Exception as exc:
                        errors.write(json.dumps({'problem_id':problem.id,'error':str(exc)})+'\n');errors.flush();counts['checkpoint_errors']+=1
                        continue
                    available=list(BUDGETS) if state.finish_reason=='length' else [0]
                    policies=choices(model,state,available,blind) if model else {}
                    states.write(json.dumps({'state_id':state.id,'state':state.to_dict(),'available_budgets':available,
                                             'policies':policies,'fixture_only':backend.fixture_only})+'\n');states.flush();counts['states']+=1
                    order=available[index%len(available):]+available[:index%len(available)]
                    tasks=[(b,repeat) for repeat in range(2) for b in order]
                    if mode=='train':
                        with ThreadPoolExecutor(max_workers=8) as pool:
                            futures=[pool.submit(intervention,adapter,state,b,r,problem) for b,r in tasks]
                            results=[f.result() for f in futures]
                    else:results=(intervention(adapter,state,b,r,problem) for b,r in tasks)
                    for row in results:
                        rows.write(json.dumps(row)+'\n');rows.flush();counts['rollouts']+=1
                        counts['rollout_errors']+=row['status'] in ('runtime_error','grading_error','unresolved_gold')
                    manifest.update(counts=dict(counts),wall_s=time.perf_counter()-started)
                    write_json(destination/'manifest.json',manifest)
                    print(json.dumps({'problem_done':problem.id,**counts,'wall_s':manifest['wall_s']}),flush=True)
        manifest['status']='complete' if not counts['checkpoint_errors'] and not counts['rollout_errors'] else 'complete_with_errors'
    except BaseException:
        manifest['status']='interrupted';raise
    finally:
        manifest.update(counts=dict(counts),wall_s=time.perf_counter()-started)
        write_json(destination/'manifest.json',manifest)
    require(manifest['status']=='complete','Preserve failed run; do not score an incomplete trial')
    return manifest


class NullContext:
    def __init__(self,value):self.value=value
    def __enter__(self):return self.value
    def __exit__(self,*args):pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--mode',choices=('train','test'),required=True);parser.add_argument('--model')
    parser.add_argument('--blind-model')
    args=parser.parse_args();run(args.config,args.output,args.mode,args.model,args.blind_model)


if __name__=='__main__':main()
