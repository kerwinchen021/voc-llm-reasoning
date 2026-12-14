"""Learn a permutation-invariant score for each proposed number on author families."""
from fractions import Fraction
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter
from zipfile import ZipFile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load
import numpy as np
from transformers import AutoTokenizer
from collect_sciq_word_reviews import register
import freeze_abstention_budget as old
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, MODEL_SHA, hash_file

SEED=104079
LORA=dict(rank=8,dropout=0.,scale=12.)


def contexts(tok, question, options):
    menu=', '.join(sorted(options,key=lambda s:(Fraction(s),s)))
    pre=question+'\nPossible numerical answers: '+menu+'\n'
    return [tok.apply_chat_template([dict(role='user',content=pre+'Is '+value+' the correct numerical answer? Reply Yes or No.')],
             tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False) for value in options]


def batch_input(sets,pad):
    seq=[row for question in sets for row in question]
    width=max(map(len,seq))
    return mx.array([r+[pad]*(width-len(r)) for r in seq]),mx.array([len(r)-1 for r in seq])


def score(model, tokens, last, yes_no):
    # Qwen3 ties output and input embeddings. Select the exact two rows of its output projection.
    assert model.args.tie_word_embeddings
    hidden=model.model(tokens)[mx.arange(tokens.shape[0]),last]
    logits=(hidden @ model.model.embed_tokens.weight[yes_no].T).astype(mx.float32)
    return logits[:,0]-logits[:,1]


def run(root):
    a=study_dir(root)/'mixed-budget/extra-source/expression-adapter/option-adapter'
    out=a/'verifier';out.mkdir(exist_ok=True)
    data=read(a/'DATA.json')
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),data=hash_file(a/'DATA.json'),base=MODEL_SHA,
        previous=hash_file(a/'evaluation/AUDIT.json'),seed=SEED,steps=240,batch_questions=2,lr=.00006,rank=8,layers=8,verifier_dtype="bfloat16",gradient_clip=1.0,
        scope='Same screened 2390 author train questions and 598 disjoint held author families split as rotated-letter decoder. '
        'One shared candidate function; numerically sorted full menu and one proposed number per view. Cross-entropy across five (Yes minus No) logits at the final real prompt token. '
        'No training labels at padding or prompt tokens. All five candidates per update, two questions per step, frozen base model, fixed 240 updates without checkpoint selection. '
        'Answer probabilities equivariant to reordering by construction. Physical scoring on held author and exposed development uses all five requests charged.'))
    if (out/'TRAINED.json').exists():
        assert hash_file(out/'adapter/adapters.safetensors')==read(out/'TRAINED.json')['adapter'];return
    assert hash_file(MODEL)==MODEL_SHA and hash_file(old.MATHQA)==old.MATHQA_SHA
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    class_ids=[tok.encode(c,add_special_tokens=False) for c in ('Yes','No')]
    assert all(len(q)==1 for q in class_ids)
    yn=mx.array([q[0] for q in class_ids])
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    rng=np.random.default_rng(SEED);draws=rng.choice(len(data['train']),size=(240,2),replace=True)
    rows={}
    for i in np.unique(draws):
        k=data['train'][i];q=author[int(k)];menu=old.numeric_options(q['options'])
        rows[int(i)]=(contexts(tok,q['Problem'],[v[0] for v in menu.values()]),list(menu).index(q['correct'].strip().lower()))
    tape=register(out/'TRAINING_INPUTS.json',dict(registration=reg,sampled_questions=len(rows),updates=len(draws),
        draws=sha256(draws.astype('<i8').tobytes()).hexdigest(),
        prompts=sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()))
    mx.random.seed(SEED);model,_=load(str(MODEL.parent));model.set_dtype(mx.bfloat16);mx.eval(model.parameters());model.freeze()
    # Check restricted unembedding against the complete model before updating any weights.
    sample,_=rows[int(draws[0,0])];tokens,last=batch_input([sample],tok.pad_token_id)
    full=model(tokens)[mx.arange(5),last][:,yn].astype(mx.float32)
    actual=score(model,tokens,last,yn);init_error=float(mx.max(mx.abs(actual-(full[:,0]-full[:,1]))))
    assert init_error<=.25
    linear_to_lora_layers(model,8,LORA)
    opt=optim.AdamW(learning_rate=.00006)
    def loss(m,x,last,gold):
        logits=score(m,x,last,yn).reshape(gold.shape[0],5)
        return nn.losses.cross_entropy(logits,gold,reduction='mean')
    value_grad=nn.value_and_grad(model,loss);history=[];tick=perf_counter()
    for step,batch in enumerate(draws,1):
        entries=[rows[int(i)] for i in batch];tokens,last=batch_input([x[0] for x in entries],tok.pad_token_id)
        error,grad=value_grad(model,tokens,last,mx.array([x[1] for x in entries]))
        grad,norm=optim.clip_grad_norm(grad,1.0)
        mx.eval(error,norm)
        if not np.isfinite(float(error)) or not np.isfinite(float(norm)):
            raise FloatingPointError(f"Nonfinite loss or gradient at update {step}")
        opt.update(model,grad);mx.eval(model.parameters(),opt.state)
        history.append(float(error))
        if step%80==0:print(step,float(np.mean(history[-80:])),flush=True)
    assert np.all(np.isfinite(history))
    folder=Path(mkdtemp(prefix='weights-',dir=out))
    mx.save_safetensors(str(folder/'adapters.safetensors'),dict(tree_flatten(model.trainable_parameters())))
    atomic(folder/'adapter_config.json',dict(fine_tune_type='lora',num_layers=8,lora_parameters=LORA))
    folder.rename(out/'adapter')
    atomic(out/'TRAINED.json',dict(registration=reg,inputs=tape,base=MODEL_SHA,adapter=hash_file(out/'adapter/adapters.safetensors'),
        config=hash_file(out/'adapter/adapter_config.json'),seconds=perf_counter()-tick,max_initial_projection_error=init_error,
        mean_loss_by_80=[float(np.mean(v)) for v in np.array_split(history,3)],updates=240,sampled_questions=len(rows)))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
