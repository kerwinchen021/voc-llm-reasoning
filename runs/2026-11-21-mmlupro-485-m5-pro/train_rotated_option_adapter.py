"""Train a rotated-option decoder only on screened author MathQA numeric families."""
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
import freeze_abstention_budget as old
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, MODEL_SHA, hash_file
from short_finalizer_adapter import TraceDataset

LETTERS='ABCDE'
SEED=104077


def permutation(key, rotation):
    order=sorted(range(5),key=lambda i:sha256(f'voc-choice-order/{key}/{i}'.encode()).digest())
    return order[rotation:]+order[:rotation]


def prompt(tok, question, options, order):
    lines=[f'{letter}. {options[i]}' for letter,i in zip(LETTERS,order,strict=True)]
    content='Solve the following question. Answer with the letter of the correct option.\n\n'+question+'\n'+'\n'.join(lines)
    return tok.apply_chat_template([dict(role='user',content=content)],tokenize=True,add_generation_prompt=True,
                                   enable_thinking=False,return_dict=False)


def run(root):
    e=study_dir(root)/'mixed-budget/extra-source/expression-adapter'
    out=e/'option-adapter';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),base=MODEL_SHA,archive=old.MATHQA_SHA,
        author=hash_file(e/'DATA.json'),seed=SEED,steps=240,alpha=.00012,rank=8,layers=8,batch=4,rotations=[0,2],
        scope='Use only the previously screened author examples with verified executable numeric answers. Learn to emit one option letter; rotate the options by two positions for the second view, permute base order by question id. '
        'Split by numeric-masked signature or 0.85 trigram Jaccard components, 4/5 training, 1/5 held families. One seeded LoRA from unmodified pretrained weights. '
        'No target item, target score or formal data in fitting. No checkpoint selection. Compare to untouched pretrained model on held author families in exactly the same two views.'))
    if (out/'TRAINED.json').exists():
        d=read(out/'TRAINED.json');assert d['registration']==reg and d['adapter']==hash_file(out/'adapter/adapters.safetensors')
        return
    assert hash_file(MODEL)==MODEL_SHA and hash_file(old.MATHQA)==old.MATHQA_SHA
    with ZipFile(old.MATHQA) as z: raw=json.loads(z.read('train.json'))
    pool=read(e/'DATA.json')['splits'];ids=sorted(pool['train']+pool['valid'])
    rows={};texts={}
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    labels=[tok.encode(c,add_special_tokens=False) for c in LETTERS]
    assert all(len(x)==1 for x in labels)
    for i in ids:
        row=raw[i];menu=old.numeric_options(row['options'])
        if len(menu)!=5 or len({v[1] for v in menu.values()})!=5:continue
        opts=[v[0] for v in menu.values()];gold=list(menu).index(row['correct'].strip().lower())
        k=str(i);entries=[]
        for shift in (0,2):
            order=permutation(k,shift);context=prompt(tok,row['Problem'],opts,order)
            token=labels[order.index(gold)]
            entries.append(dict(offset=len(context),ids=context+token))
        if max(len(x['ids']) for x in entries)>320:continue
        texts[k]=dict(question=row['Problem']+' Answer choices are ')
        rows[k]=entries
    keys=sorted(rows,key=int);families,fold=groups(keys,texts)
    training=[k for k,f in zip(keys,fold,strict=True) if f];valid=[k for k,f in zip(keys,fold,strict=True) if not f]
    assert set(families[fold==0]).isdisjoint(families[fold!=0])
    seal=register(out/'DATA.json',dict(registration=reg,train=training,validation=valid,families=len(set(families.tolist())),
        base_author_rows=len(ids),encoded_hash=sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest(),letters=labels))
    import mlx.core as mx
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.utils import load
    tmp=Path(mkdtemp(prefix='train-',dir=out));adapter=tmp/'adapter'
    args=SimpleNamespace(**{**CONFIG_DEFAULTS,'model':str(MODEL.parent),'adapter_path':str(adapter),'data':str(out),
        'seed':SEED,'fine_tune_type':'lora','num_layers':8,'batch_size':4,'iters':240,'val_batches':12,'learning_rate':.00012,
        'max_seq_length':320,'grad_checkpoint':True,'steps_per_report':80,'steps_per_eval':80,'save_every':240,
        'lora_parameters':{'rank':8,'dropout':0.,'scale':12.},'mask_prompt':True})
    np.random.seed(SEED);mx.random.seed(SEED);start=perf_counter()
    model,_=load(str(MODEL.parent));model.set_dtype(mx.float16);mx.eval(model.parameters())
    train_model(args,model,TraceDataset([row for k in training for row in rows[k]]),TraceDataset([row for k in valid for row in rows[k]]))
    adapter.rename(out/'adapter');tmp.rmdir()
    atomic(out/'TRAINED.json',dict(registration=reg,data=seal,base=MODEL_SHA,adapter=hash_file(out/'adapter/adapters.safetensors'),
        config=hash_file(out/'adapter/adapter_config.json'),seconds=perf_counter()-start,train=len(training),validation=len(valid)))
    print(read(out/'TRAINED.json'))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
