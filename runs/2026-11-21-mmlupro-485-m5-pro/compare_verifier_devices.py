"""Run gold-free Qwen3 verifier fixtures with native Torch on an explicitly chosen device."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def compare(model_dir,adapter_dir,fixtures,device):
    plan=json.loads(fixtures.read_text())
    weights=adapter_dir/'adapters.safetensors';config=adapter_dir/'adapter_config.json'
    assert digest(model_dir/'model.safetensors')==plan['base'] and digest(weights)==plan['adapter']
    assert digest(config)==plan['config'] and digest(Path(__file__))==plan['runner']
    settings=json.loads(config.read_text())
    model=AutoModelForCausalLM.from_pretrained(str(model_dir),local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').to(device).eval()
    raw=load_file(str(weights));names={k.rsplit('.',1)[0] for k in raw}
    assert set(raw)=={n+'.'+v for n in names for v in ('lora_a','lora_b')}
    def make_hook(a,b,scale):
        def add_update(module,args,result):
            return result+(scale*((args[0]@a)@b)).to(result.dtype)
        return add_update
    for name in names:
        projection=model.get_submodule(name)
        a=raw[name+'.lora_a'].to(device=device,dtype=torch.bfloat16);b=raw[name+'.lora_b'].to(device=device,dtype=torch.bfloat16)
        assert a.shape[0]==projection.in_features and b.shape[1]==projection.out_features
        projection.register_forward_hook(make_hook(a,b,settings['lora_parameters']['scale']))
    rows={};yn=torch.tensor(plan['yes_no'],device=device)
    with torch.inference_mode():
        for k,example in plan['rows'].items():
            seq=example['inputs'];n=len(seq);width=max(map(len,seq));lengths=torch.tensor([len(r) for r in seq],device=device)
            tokens=torch.tensor([r+[plan['pad']]*(width-len(r)) for r in seq],device=device)
            mask=torch.arange(width,device=device)[None,:]<lengths[:,None]
            tick=perf_counter()
            h=model.model(input_ids=tokens,attention_mask=mask,use_cache=False).last_hidden_state[torch.arange(n,device=device),lengths-1]
            logits=(h@model.get_output_embeddings().weight[yn].T).float()
            rank=logits[:,0]-logits[:,1];prob=rank.softmax(dim=0).tolist();two=rank.topk(2).values.tolist();margin=two[0]-two[1]
            best=min((i for i in range(n) if max(prob)-prob[i]<=1e-6),key=lambda i:(Fraction(example['menu'][i]),example['menu'][i]))
            actual=example['mlx']
            rows[k]=dict(choice=best,margin=margin,prob=prob,seconds=perf_counter()-tick,submitted=tokens.numel(),
                max_probability_error=max(abs(x-y) for x,y in zip(prob,actual['prob'],strict=True)),same_choice=best==actual['choice'],
                same_purchase=(margin>=plan['cut'])==(actual['margin']>=plan['cut']))
            assert tokens.numel()==actual['submitted']
    return dict(fixtures=digest(fixtures),adapter=digest(weights),device=device,torch=torch.__version__,weight_pairs=len(names),
        rows=rows,identical_choices=all(r['same_choice'] for r in rows.values()),identical_purchases=all(r['same_purchase'] for r in rows.values()))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('model','adapter','fixtures','out'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--device',choices=('cpu','cuda'),required=True);a=ap.parse_args()
    if a.device=='cpu':torch.set_num_threads(2)
    result=compare(a.model,a.adapter,a.fixtures,a.device)
    tmp=a.out.with_suffix('.next');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(a.out)
    print(result['device'],result['identical_choices'],result['identical_purchases'])
