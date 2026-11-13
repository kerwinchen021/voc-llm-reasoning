"""Serve the frozen 384 anchor and the guarded policy on both runtime profiles."""
import argparse
import json
import os
from pathlib import Path
import time

from scripts.audit_compare_study import digest, require
from scripts.continuous_backend import ContinuousBackend
from scripts.measure_lora_study import measured
from scripts.quality_speed_design import BANK, MODES, MODEL, POLICIES, choose
from scripts.semantic_features import MODEL as SOLVER, REVISION
from voc_baseline.config import ModelConfig, SamplingConfig
from voc_baseline.data import Problem
from voc_baseline.inference import HFBackend
from voc_controller.pipeline import read_jsonl, write_json


OUTPUT = Path('outputs/token004-study')
WARMUP = Path('examples/cohorts/frozen-dense-confirm-20261113/timing8.jsonl')


def make_backend(profile):
    import torch
    import vllm
    from voc_baseline.vllm_backend import VLLMBackend
    require(profile in MODES and vllm.__version__=='0.11.2','Unexpected runtime')
    config=ModelConfig(id=SOLVER,revision=REVISION,device='cuda',dtype='float16',local_files_only=True)
    sampling=SamplingConfig(temperature=.6,top_p=.95,top_k=20)
    settings=dict(enforce_eager=profile=='eager',enable_prefix_caching=False,max_num_seqs=16,
                  max_model_len=8192,tensor_parallel_size=1,gpu_memory_utilization=.75,seed=42)
    if profile=='eager':
        backend=VLLMBackend(config,sampling)
    else:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, GenerationConfig
        backend=HFBackend.__new__(HFBackend)
        snapshot=snapshot_download(config.id,revision=REVISION,local_files_only=True)
        backend.tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
        terminal=GenerationConfig.from_pretrained(snapshot,local_files_only=True).eos_token_id or backend.tokenizer.eos_token_id
        backend.eos_ids=[terminal] if isinstance(terminal,int) else list(terminal)
        boundary=backend.encode('</think>');require(len(boundary)==1,'Changed reasoning boundary')
        backend.think_end=boundary[0];backend.context_limit=8192;backend.params_cls=vllm.SamplingParams
        backend.sampling=sampling;backend.torch=torch;backend.device='cuda'
        settings['compilation_config']=dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=list(range(1,9)))
        backend.engine=vllm.LLM(model=snapshot,tokenizer=snapshot,dtype='float16',trust_remote_code=False,
                               generation_config='vllm',**settings)
    actual=backend.engine.llm_engine.vllm_config
    info=dict(enforce_eager=bool(actual.model_config.enforce_eager),cache=bool(actual.cache_config.enable_prefix_caching),
              cudagraph_mode=str(actual.compilation_config.cudagraph_mode),
              capture_sizes=actual.compilation_config.cudagraph_capture_sizes,torch=torch.__version__,vllm=vllm.__version__)
    require(not info['cache'] and info['enforce_eager']==settings['enforce_eager'],'Changed execution profile')
    if profile=='graph':require('FULL' in info['cudagraph_mode'],'Full decode capture unavailable')
    return backend,dict(requested=settings,actual=info)


def decide(cell,states,_hidden,head,_prefix_clock,_feature_clock):
    decisions=[choose(s,cell['policy'],head) for s in states]
    budgets=[b for b,_ in decisions]
    actions=['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    return actions,budgets,None,None,dict(policy=cell['policy'],risk=[score for _,score in decisions])


def cell(profile,policy):
    name=profile+'/'+policy
    # Both algorithms operate on causal numeric state only; the physical runner's fixed
    # family turns off the optional GPU feature forward. The policy field selects the actual head.
    return dict(name=name,configuration_id=SOLVER+'::'+name,family='fixed',budget=384,batch_size=8,policy=policy,profile=profile)


def subjects(path):
    return [Problem(r['id'],r['question'],r['answer'],'numeric_v2') for r in read_jsonl(path)]


def run(profile,blocks,segment):
    target=OUTPUT/segment
    target.mkdir(exist_ok=False,parents=True)
    bank=BANK/'fresh128.jsonl';registered=json.loads((BANK/'manifest.json').read_text())
    require(registered['cohort_sha256']==digest(bank) and registered['head_sha256']==digest(MODEL),'Unregistered inputs')
    head=json.loads(MODEL.read_text());problems=subjects(bank);warm=subjects(WARMUP)
    require(len(problems)==128 and len(warm)==8 and not {p.id for p in problems}&{p.id for p in warm},'Warmup leaked into measurement')
    started=time.perf_counter()
    backend,runtime=make_backend(profile)
    load_s=time.perf_counter()-started
    manifest=dict(profile=profile,segment=segment,blocks=list(blocks),runtime=runtime,load_s=load_s,seed=42,model=SOLVER,
                  revision=REVISION,bank_sha256=digest(bank),head_sha256=digest(MODEL),warmup_sha256=digest(WARMUP),
                  source=Path('SOURCE_COMMIT').read_text().strip(),status='running')
    write_json(target/'manifest.json',manifest)
    require(not backend.fixture_only,'Physical engine required')
    with ContinuousBackend(backend) as service:
        t=time.perf_counter()
        measured(service,warm,cell(profile,'Fixed384'),head,None,'warmup',lambda row:None,None,decide,seed=42)
        manifest['warmup_s']=time.perf_counter()-t
        with (target/'batches.jsonl').open('x') as batches, (target/'sealed.jsonl').open('x') as choices:
            def save(row):
                choices.write(json.dumps(row)+'\n');choices.flush()
            for index in blocks:
                for policy in (POLICIES if index%2==0 else tuple(reversed(POLICIES))):
                    require(time.time()<int(os.environ['VOC_DEADLINE_EPOCH'])-150,'Protected budget deadline')
                    group=problems[8*index:8*index+8];bid=f'{profile}:{index}:{policy}'
                    batch=measured(service,group,cell(profile,policy),head,None,bid,save,None,decide,seed=42)
                    batch['block_index']=index
                    batches.write(json.dumps(batch)+'\n');batches.flush()
                    progress=dict(segment=segment,profile=profile,block=index,policy=policy,last_batch_seconds=batch['wall_seconds'])
                    write_json(OUTPUT/'progress.json',progress)
                    print(json.dumps(progress),flush=True)
    manifest['status']='complete';write_json(target/'manifest.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('segment',choices=('eager-first','graph-all','eager-last'));a=p.parse_args()
    args={'eager-first':('eager',range(8)),'graph-all':('graph',range(16)),'eager-last':('eager',range(8,16))}
    run(*args[a.segment],a.segment)
