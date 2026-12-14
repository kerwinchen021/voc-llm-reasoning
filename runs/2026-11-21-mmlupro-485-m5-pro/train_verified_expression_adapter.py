"""Train the first MathQA short decoder that emits a checked numerical expression."""
from fractions import Fraction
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
import freeze_abstention_budget as prior
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, MODEL_SHA, hash_file
from short_finalizer_adapter import TraceDataset
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.arithmetic_program import evaluate_program

SEED=103931
MAX_OUTPUT=64
PREFIX='Solve this word problem by writing one arithmetic expression using the numerical quantities. Use parentheses where needed. Return the expression only.\n\n'


def prompt(tok,question):
    tokens=tok.apply_chat_template([{'role':'user','content':PREFIX+question}],tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_dict=False)
    result=list(tokens)+list(tok.encode('answer = ',add_special_tokens=False))
    assert result and all(isinstance(token,int) for token in result)
    return result


def expression(row):
    numbers=[m[0].replace(',','') for m in prior.program.NUMBER.finditer(row['Problem'])]
    expressions=[]
    ops={'add':'+','subtract':'-','multiply':'*','divide':'/','power':'**'}
    for ins in row['linear_formula'].strip('| ').split('|'):
        kind,args=prior.program.OPERATION.fullmatch(ins.strip()).groups()
        terms=[]
        for arg in args.split(','):
            arg=arg.strip()
            if arg.startswith('n'):terms.append(numbers[int(arg[1:])])
            elif arg.startswith('#'):terms.append(expressions[int(arg[1:])])
            else:terms.append(arg.removeprefix('const_').replace('_','.'))
        # Bound expansion before duplicating long intermediate strings.
        if any(len(t)>600 for t in terms):return None
        if kind in ops:expr='('+terms[0]+' '+ops[kind]+' '+terms[1]+')'
        elif kind=='inverse':expr='(1 / '+terms[0]+')'
        elif kind=='negate':expr='(-('+terms[0]+'))'
        else:raise ValueError(kind)
        expressions.append(expr)
    return expressions[-1]


def run(root):
    p=study_dir(root);out=p/'mixed-budget/extra-source/expression-adapter';out.mkdir(exist_ok=True)
    cfg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),base=MODEL_SHA,archive=prior.MATHQA_SHA,
        previous=hash_file(p/'mixed-budget/extra-source/TRANSFER.json'),seed=SEED,steps=240,batch=4,lr=.00012,layers=8,
        scope='Only original author train programs in the verified bank. Exclude all 896 archived prompts by numeric-masked signature and >=.85 trigram overlap, retaining the earlier protected formal prompts via the inherited bank. De-duplicate author masked templates. Render source formula as one expression on the literal quantities and re-execute with bounded Fraction arithmetic; retain only correct offered results with a nontrivial binary operation and <=64 output tokens including end. Hold out 1/12 by hashed masked template for token loss; fixed last LoRA checkpoint. No target labels in training. Native Original70 uses its unmodified weights.'))
    if (out/'TRAINED.json').exists():
        result=read(out/'TRAINED.json')
        assert result['registration']==cfg and hash_file(out/'adapter/adapters.safetensors')==result['adapter']
        return
    assert hash_file(MODEL)==MODEL_SHA and hash_file(prior.MATHQA)==prior.MATHQA_SHA
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    with ZipFile(prior.MATHQA) as z:author=json.loads(z.read('train.json'))
    stems=[prior.stem(q['question']) for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())]
    gram=prior.SOURCE.overlap.trigrams;signature=prior.program.source.exposure.signature
    blocked=set(map(signature,stems))
    bank=[i for i in read(p.parent.parent/'FROZEN.json')['program_bank_ids'] if signature(author[i]['Problem']) not in blocked]
    near=prior.SOURCE.overlap.nearest({i:gram(q) for i,q in enumerate(stems)},{i:gram(author[i]['Problem']) for i in bank})
    bank=[i for i in bank if near[i][1]<.85];assert len(bank)==read(p.parent/'AUDIT.json')['bank_size']
    sets={'train':[],'valid':[]};seen=set();end=tok.convert_tokens_to_ids('<|im_end|>')
    for i in bank:
        row=author[i];sig=signature(row['Problem'])
        if sig in seen:continue
        ex=expression(row)
        if not ex:continue
        parsed=evaluate_program('answer = '+ex);opts=prior.numeric_options(row['options'])
        if not parsed['valid'] or parsed['operations']<1 or Fraction(parsed['answer'])!=opts[row['correct'].strip().lower()][1]:continue
        ctx=prompt(tok,row['Problem']);output=tok.encode(ex,add_special_tokens=False)+[end]
        if len(output)>MAX_OUTPUT or len(ctx)+len(output)>320:continue
        seen.add(sig);fold=int.from_bytes(sha256(('expr-adapter/'+sig).encode()).digest()[:4],'big')%12
        sets['valid' if fold==0 else 'train'].append(dict(id=i,offset=len(ctx),ids=ctx+output))
    data=register(out/'DATA.json',dict(registration=cfg,bank_size=len(bank),
        splits={k:[r['id'] for r in v] for k,v in sets.items()},
        token_sha256={k:sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest() for k,v in sets.items()}))
    import mlx.core as mx
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.utils import load
    work=Path(mkdtemp(prefix='training-',dir=out));adapter=work/'adapter'
    args=SimpleNamespace(**{**CONFIG_DEFAULTS,'model':str(MODEL.parent),'data':str(out),'adapter_path':str(adapter),
        'seed':SEED,'fine_tune_type':'lora','num_layers':8,'batch_size':4,'iters':240,'val_batches':12,'learning_rate':.00012,
        'max_seq_length':320,'grad_checkpoint':True,'steps_per_report':40,'steps_per_eval':80,'save_every':240,
        'lora_parameters':{'rank':8,'dropout':0.,'scale':12.},'mask_prompt':True})
    np.random.seed(SEED);tick=perf_counter()
    model,_=load(str(MODEL.parent));model.set_dtype(mx.float16);mx.eval(model.parameters())
    train_model(args,model,TraceDataset(sets['train']),TraceDataset(sets['valid']))
    weight=hash_file(adapter/'adapters.safetensors');adapter.rename(out/'adapter');work.rmdir()
    atomic(out/'TRAINED.json',dict(registration=cfg,data=data,base=MODEL_SHA,adapter=weight,
        config=hash_file(out/'adapter/adapter_config.json'),training_seconds=perf_counter()-tick,
        n={k:len(v) for k,v in sets.items()},updates=240))
    print(weight,flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
