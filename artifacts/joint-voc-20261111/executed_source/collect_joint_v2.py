"""Collect new paired labels and mixed-batch resources, reusing cached features."""
from __future__ import annotations

from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import time
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.continuous_backend import ContinuousBackend
from scripts.measure_batch_voc import prefixes,persist_features
from scripts.joint_actions_v2 import ACTION_IDS,SPECS,REFERENCE,available
from scripts.semantic_features import FrozenFeatures,prefix_hash
from voc_controller.pipeline import initialize,write_json,grade
from voc_controller.actions import execute
from voc_baseline.inference import derived_seed

ART=Path('artifacts/joint-voc-20261111')
MIXED=('round_robin','half_stop_long','half_mid_long','half_stop_mid',
       'half_stop_verify','half_short_restart','random_balanced')


def requested_actions(kind,target,repeat,block):
    if kind=='uniform':return [target]*8
    basic=ACTION_IDS[:4]
    if kind=='round_robin':return [basic[i%4] for i in range(8)]
    if kind=='random_balanced':
        values=list(ACTION_IDS)*2;random.Random(20261111+101*block+repeat).shuffle(values);return values[:8]
    pairs={'half_stop_long':('STOP','CONTINUE1536'),'half_mid_long':('CONTINUE512','CONTINUE1536'),
           'half_stop_mid':('STOP','CONTINUE512'),'half_stop_verify':('STOP','VERIFY512'),
           'half_short_restart':('CONTINUE128','RESTART512')}
    require(kind in pairs,'Unknown resource context');a,b=pairs[kind]
    return [a]*4+[b]*4


def context_plans(block):
    result=[('uniform',a,r) for r in range(4) for a in ACTION_IDS]
    result += [(kind,None,r) for kind in MIXED for r in range(2)]
    random.Random(20261111+block).shuffle(result)
    return result


def planned_prefix(backend,state,action_id):
    action,_=SPECS[action_id];prefix=list(state.prompt+state.reasoning);check=None
    if action=='RESTART':prefix=backend.prepare(state.question+'\nUse a different solution strategy. Start over independently.')
    if action=='VERIFY':
        from voc_controller.state import verification
        check=verification(state.text);require(check is not None,'Verification requires a meaningful check')
        feedback=f"\nArithmetic check: {check['claim']}; valid={check['valid']}; left side={check['computed_left']}. Reconsider this step if needed.\n"
        prefix+=backend.encode(feedback)
    return {'intervention_prefix_token_ids':list(prefix),'verification':check}


def action_results(adapter,problems,states,action_ids,repeat):
    plans=[planned_prefix(adapter,s,a) for s,a in zip(states,action_ids)]
    start=time.perf_counter()
    def one(state,action_id):
        action,budget=SPECS[action_id]
        row=execute(adapter,state,action,max(1,budget),4096,
            derived_seed(42,state.id,f'rollout:{repeat}'),['STOP','CONTINUE','VERIFY','RESTART'])
        return row,time.perf_counter()-start
    with ThreadPoolExecutor(len(states)) as pool:
        futures=[pool.submit(one,s,a) for s,a in zip(states,action_ids)]
        result=[f.result() for f in futures]
    wall=time.perf_counter()-start;rows=[]
    for problem,action_id,plan,(row,latency) in zip(problems,action_ids,plans,result):
        row['fixture_only']=adapter.fixture_only;row=grade(row,problem)
        require(row['status'] in ('ok','invalid_answer','premature_eos') and row['cost']['complete'],'Preserve failed intervention')
        # The frozen core stores this list by reference, then appends continuation IDs.
        if action_id!='STOP':require(row['intervention_prefix_token_ids']==plan['intervention_prefix_token_ids']+row['continuation']['token_ids'],'Planned intervention prefix changed')
        require(row['verification']==plan['verification'],'Verification feedback changed')
        rows.append((row,latency,plan))
    return rows,wall


def collect(config,output):
    registry=json.loads(Path('examples/cohorts/joint-voc-20261111/manifest.json').read_text())
    def preflight(cfg,spec,problems):
        require(cfg.purpose=='development' and len(problems)==128 and cfg.answer_budget==4096
            and cfg.seeds==[42] and spec['repeats']==4,'Changed training protocol')
    cfg,spec,problems,backend,destination,m=initialize(config,output,'joint_voc_v2_training',preflight)
    require(not backend.fixture_only and m['source_sha256']=='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7','Require frozen real solver')
    require(m['dataset']['sha256']==registry['cohort_sha256']['train128.jsonl'],'Unregistered training bank')
    previous=ART/'previous-action-training-items.json';cache=ART/'previous-features.npy'
    require(digest(previous)==registry['old_action_training_snapshot_sha256'] and
        digest(cache)==registry['cached_old_features_sha256'],'Cached training inputs changed')
    require(np.load(cache,allow_pickle=False).shape==(384,1024),'Invalid cached feature shape')
    shutil.copyfile(cache,destination/'old-features.npy')
    extractor=FrozenFeatures();m.update(source_script_sha256=digest(__file__),
        supporting_source_sha256={name:digest('scripts/'+name) for name in ('measure_batch_voc.py','continuous_backend.py','semantic_features.py')},
        old_training_sha256=digest(previous),cached_old_feature_sha256=digest(cache),old_feature_forward_calls=0,
        old_training_questions=384,new_training_questions=128,uniform_label_repeats=4,
        action_ids=list(ACTION_IDS),resource_contexts_per_block=38,frozen_feature_model=extractor.metadata,
        started_at_utc=datetime.now(timezone.utc).isoformat(),counts={'queries':0,'batches':0,'errors':0})
    write_json(destination/'manifest.json',m);started=time.perf_counter();new=[];vectors_all=[]
    try:
        with ContinuousBackend(backend) as adapter,(destination/'resource-batches.jsonl').open('x') as batch_file,(destination/'prefix-states.jsonl').open('x') as prefix_file:
            for block in range(16):
                group=problems[8*block:8*(block+1)];states,prefix_s=prefixes(adapter,group)
                vectors,feature=extractor.extract(states);vectors_all.extend(vectors)
                persist_features(destination/'new-features.npy',vectors_all)
                observed={s.id:{a:[] for a in available(s)} for s in states}
                for state in states:
                    prefix_file.write(json.dumps({'state':state.to_dict(),'prefix_sha256':prefix_hash(state)})+'\n')
                prefix_file.flush()
                for kind,target,repeat in context_plans(block):
                    requested=requested_actions(kind,target,repeat,block)
                    selected=[a if a in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP'
                        for a,s in zip(requested,states)]
                    result,wall=action_results(adapter,group,states,selected,repeat);queries=[]
                    for state,requested_id,action_id,(row,latency,plan) in zip(states,requested,selected,result):
                        queries.append({'state':state.to_dict(),'decision':{'action_id':action_id,'requested_action_id':requested_id,
                            'action':SPECS[action_id][0],'budget':SPECS[action_id][1],**plan},'repeat':repeat,
                            'action_record':row,'latency_seconds':latency,'correct':row['correct']})
                        if kind=='uniform' and target in observed[state.id]:observed[state.id][target].append(row)
                    batch={'block_index':block,'kind':kind,'target_action_id':target,'repeat':repeat,'queries':queries,
                        'action_wall_seconds':wall,'prefix_wall_seconds':prefix_s,'feature_stage':feature,
                        'equivalent_full_batch_seconds':prefix_s+feature['wall_seconds']+wall,
                        'equivalent_full_mean_latency_seconds':prefix_s+feature['wall_seconds']+np.mean([q['latency_seconds'] for q in queries]),
                        'cost_role':'Training-only interventions; shared prefix/features measured once. Actual session allocation is accounted separately.'}
                    batch_file.write(json.dumps(batch)+'\n');batch_file.flush()
                    m['counts']['queries']+=8;m['counts']['batches']+=1
                    m.update(wall_s=time.perf_counter()-started,current_block=block,current_context=kind)
                    write_json(destination/'manifest.json',m)
                for state in states:
                    labels={}
                    for action_id,samples in observed[state.id].items():
                        require(len(samples)==4,'Missing paired uniform outcomes')
                        labels[action_id]=[float(np.mean([r['correct'] for r in samples])),
                            float(np.mean([r['cost']['generated_tokens'] for r in samples])/1024),
                            float(np.mean([r['cost']['input_tokens_submitted'] for r in samples])/1024)]
                    new.append({'state':state.to_dict(),'question_key':' '.join(state.question.split()),'observed':labels})
                write_json(destination/'new-training-items.json',new)
                print(json.dumps({'training_block_complete':block,**m['counts']}),flush=True)
        require(m['counts']=={'queries':4864,'batches':608,'errors':0},'Incomplete training collection')
        m['status']='complete'
    except BaseException:
        m['status']='interrupted';raise
    finally:
        m.update(wall_s=time.perf_counter()-started,finished_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(destination/'manifest.json',m)
    return m


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();collect(args.config,args.output)
