"""Train a compact solver and arithmetic-review adapter on one pinned Qwen3 model."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from stochastic_voc.budget_online import check_deadline,utc
from stochastic_voc.data import digest,write
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted import V7_SOURCES
from stochastic_voc.verify_draft_bridge import ORIGINAL,SOURCE_RUN,verify_inputs
from voc_baseline.config import load_config
from voc_baseline.data import partition_for
from voc_baseline.grading import numeric_value
from voc_controller.pipeline import new_output,read_jsonl
from voc_controller.state import verification


JOB='verify-distill-train-v9'
ROOT=Path('research/stochastic_voc')/JOB
SEED=81427
RANK=16
EPOCHS=3
MICROBATCH=4
ACCUMULATE=8
MAX_SEQUENCE=448
LR=0.0002
DATA=Path('outputs/pinned-gsm8k/train.parquet')
INVENTORY=Path('work/exposure-inventory-stochastic-20261118/INVENTORY.json')
SOURCE_SHA='ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'
TARGETS=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')


def standard_prompt(question):
    return f'{question}\n\nShow a concise calculation and finish with one numeric answer in \\boxed{{}}.'


def verify_prompt(question,draft):
    claim=verification(draft)
    result=(f"Arithmetic check: {claim['claim']}. Computed left side {claim['computed_left']}. "
            f"Equality valid: {claim['valid']}." if claim else 'Review the calculation and the stated quantities.')
    return (f'{question}\n\nCheck this proposed solution. Verify the units and the requested quantity.\n'
            f'{result}\nProposed solution:\n{draft}\n\n'
            'Give a concise corrected solution with the numerical answer in \\boxed{}.')


def token_scope():
    return dict(seed=SEED,rank=RANK,epochs=EPOCHS,microbatch=MICROBATCH,accumulation=ACCUMULATE,
                max_sequence=MAX_SEQUENCE,learning_rate=LR,modules=list(TARGETS))


def prepare():
    import pyarrow.parquet as pq

    if ROOT.exists():
        raise FileExistsError(ROOT)
    assert digest(DATA)==SOURCE_SHA
    inventory=json.loads(INVENTORY.read_text())
    allowed={r['id'] for r in inventory['eligible_train_ids']}
    excluded=set(inventory['recorded_or_reserved_ids'])
    occurrences=pq.read_table(DATA,columns=['question','answer']).to_pylist()
    selected=[(f'gsm8k:train:{i}',r) for i,r in enumerate(occurrences)
              if f'gsm8k:train:{i}' in allowed and f'gsm8k:train:{i}' not in excluded
              and partition_for(r['question'])=='train']
    selected.sort(key=lambda item:hashlib.sha256(f'{JOB}|{item[0]}'.encode()).digest())
    accepted=set()
    cards=[]
    for pid,row in selected:
        question=row['question']
        normalized=' '.join(question.split())
        if normalized in accepted:
            continue
        accepted.add(normalized)
        rationale,answer=row['answer'].rsplit('####',1)
        gold=str(numeric_value(answer))
        cleaned=re.sub(r'<<[^<>]+>>','',rationale).strip()
        completion=cleaned+'\n'+r'\boxed{'+gold+'}'
        cards.append(dict(problem_id=pid,question=question,mode='solve',prompt=standard_prompt(question),
                          target=completion))
        executable=[verification(s) for s in re.findall(r'<<([^<>]+)>>',rationale)]
        executable=[r for r in executable if r and r['valid']]
        draw=random.Random(f'{JOB}|{pid}|repair')
        if executable and draw.random()<.42:
            last=executable[-1]
            left=last['claim'].split(' = ',1)[0]
            wrong=Fraction(last['claimed_right'])+draw.choice((-5,-2,-1,1,2,5))
            if wrong==Fraction(gold):
                wrong+=7
            draft=f'{left} = {wrong}\n'+r'\boxed{'+str(wrong)+'}'
            assert verification(draft) and not verification(draft)['valid']
            cards.append(dict(problem_id=pid,question=question,mode='review',
                              prompt=verify_prompt(question,draft),target=completion))
    assert len(accepted)>=1500
    ROOT.mkdir()
    rows,config=ROOT/'examples.jsonl',ROOT/'run.json'
    with rows.open('x') as handle:
        for row in cards:
            append(handle,row)
    write(config,json.loads(SOURCE_RUN.read_text()))
    paths=[rows,config,ORIGINAL,*(Path('stochastic_voc')/f'{m}.py' for m in (*V7_SOURCES,'verify_distill'))]
    reg=ROOT/'REGISTRATION.json'
    counts=Counter(row['mode'] for row in cards)
    write(reg,dict(job=JOB,created_utc=utc(),source_sha256=SOURCE_SHA,inventory_sha256=digest(INVENTORY),
        questions=len(accepted),rows=len(cards),counts=dict(counts),training_only=True,
        truth_selection_rule='Known unexposed GSM8K train IDs on the train side of the question-hash split',
        source_rows=str(rows),hyperparameters=token_scope(),confirmation_generated=False,
        sha256={str(p):digest(p) for p in paths}))
    print(json.dumps(dict(registration=digest(reg),questions=len(accepted),counts=dict(counts))))


def pack(tokenizer,rows):
    examples=[]
    dropped=Counter()
    for row in rows:
        prompt=tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],
                  tokenize=True,add_generation_prompt=True,enable_thinking=False)
        desired=tokenizer.encode(row['target'],add_special_tokens=False)+[tokenizer.eos_token_id]
        if len(prompt)+len(desired)>MAX_SEQUENCE:
            dropped[row['mode']]+=1
        else:
            examples.append((prompt+desired,[-100]*len(prompt)+desired))
    return examples,dict(dropped)


def train(reg,sha,out,deadline):
    import importlib.metadata
    import torch
    from peft import LoraConfig,get_peft_model
    from transformers import AutoModelForCausalLM,AutoTokenizer

    plan=verify_inputs(reg,sha)
    assert plan['hyperparameters']==token_scope() and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    config=load_config(reg.with_name('run.json')).model
    kwargs=dict(revision=config.revision,local_files_only=True,trust_remote_code=False)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tokenizer=AutoTokenizer.from_pretrained(config.id,**kwargs)
    rows=read_jsonl(plan['source_rows'])
    assert len(rows)==plan['rows']
    examples,dropped=pack(tokenizer,rows)
    assert len(examples)>=1500
    root=new_output(out)
    manifest=dict(status='running',registration_sha256=sha,created_utc=utc(),completed_states=0,
        completed_forks=0,errors=0,training_only=True,confirmation_generated=False,
        questions=plan['questions'],examples=len(examples),dropped_too_long=dropped,training_updates=0)
    write(root/'manifest.json',manifest)
    started=time.perf_counter()
    try:
        base=AutoModelForCausalLM.from_pretrained(config.id,**kwargs,dtype=torch.bfloat16,
                   attn_implementation='sdpa').to('cuda')
        base.config.use_cache=False
        model=get_peft_model(base,LoraConfig(r=RANK,lora_alpha=2*RANK,lora_dropout=.05,
                target_modules=list(TARGETS),bias='none',task_type='CAUSAL_LM')).train()
        params=[p for p in model.parameters() if p.requires_grad]
        assert params and all(p.dtype==torch.float32 for p in params)
        optimizer=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
        group_size=MICROBATCH*ACCUMULATE
        total_updates=math.ceil(len(examples)/group_size)*EPOCHS
        warmup=max(1,round(total_updates*.06))
        seen_tokens=0
        for epoch in range(EPOCHS):
            shuffled=list(examples)
            random.Random(SEED+epoch).shuffle(shuffled)
            for offset in range(0,len(shuffled),group_size):
                check_deadline(deadline)
                group=sorted(shuffled[offset:offset+group_size],key=lambda x:len(x[0]))
                updates=manifest['training_updates']
                scale=min(1.,(updates+1)/warmup)
                if updates>=warmup:
                    progress=(updates-warmup)/max(1,total_updates-warmup)
                    scale=.1+.9*(1+math.cos(math.pi*progress))/2
                optimizer.param_groups[0]['lr']=LR*scale
                optimizer.zero_grad(set_to_none=True)
                whole_loss=0.
                n_batches=math.ceil(len(group)/MICROBATCH)
                for start in range(0,len(group),MICROBATCH):
                    batch=group[start:start+MICROBATCH]
                    width=max(len(ids) for ids,_ in batch)
                    ids=torch.tensor([ids+[tokenizer.eos_token_id]*(width-len(ids)) for ids,_ in batch],device='cuda')
                    labels=torch.tensor([y+[-100]*(width-len(y)) for _,y in batch],device='cuda')
                    mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x,_ in batch],device='cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        loss=model(input_ids=ids,attention_mask=mask,labels=labels).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError('The adapter training loss became non-finite')
                    (loss/n_batches).backward()
                    whole_loss+=float(loss.detach())/n_batches
                    seen_tokens+=sum(len(x) for x,_ in batch)
                torch.nn.utils.clip_grad_norm_(params,1.)
                optimizer.step()
                manifest.update(training_updates=updates+1,loss=whole_loss,training_sequence_tokens=seen_tokens,
                                epoch=epoch+1)
                write(root/'manifest.json',manifest)
                if updates%10==0:
                    print(json.dumps(dict(event='sft_training',update=updates+1,total=total_updates,
                                          loss=whole_loss,epoch=epoch+1)),flush=True)
        adapter=root/'adapter'
        model.save_pretrained(adapter,safe_serialization=True)
        paths=(adapter/'adapter_config.json',adapter/'adapter_model.safetensors')
        manifest.update(status='complete',completed_states=len(examples),
            trainable_parameters=sum(p.numel() for p in params),training_wall_s=time.perf_counter()-started,
            adapter_sha256={p.name:digest(p) for p in paths},
            runtime={p:importlib.metadata.version(p) for p in ('torch','transformers','peft','accelerate')})
    except BaseException as exc:
        manifest.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc']=utc()
        write(root/'manifest.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    if args.prepare:
        prepare()
    else:
        train(args.registration,args.sha256,args.output,args.deadline)
