"""Check exact stopping and per-request generation reproducibility for Torch."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM

from torch_voc_backend import TorchVoCBackend
from voc_baseline.config import SamplingConfig
from voc_baseline.inference import PROMPT


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self,ids,skip_special_tokens=True):
        return "".join(chr(token) for token in ids if not skip_special_tokens or token>2)


class ScriptCache:
    def __init__(self,scripts):
        self.scripts = scripts

    def batch_select_indices(self,indices):
        self.scripts = [self.scripts[index] for index in indices.tolist()]


class ScriptModel:
    """Choose scripted tokens while allowing completed cache rows to be removed."""

    def __init__(self,scripts):
        self.scripts = scripts

    def __call__(self,input_ids,attention_mask,position_ids,past_key_values=None,**_):
        if past_key_values is None:
            cache = ScriptCache([self.scripts[row[-1].item()].copy() for row in input_ids])
        else:
            cache = past_key_values
        logits = torch.full((len(cache.scripts),1,128),-100.,device=input_ids.device)
        for index,script in enumerate(cache.scripts):
            logits[index,0,script.pop(0)] = 0.
        assert attention_mask.shape[0] == position_ids.shape[0] == len(cache.scripts)
        return SimpleNamespace(logits=logits,past_key_values=cache)


def backend_for(model,device):
    backend = TorchVoCBackend.__new__(TorchVoCBackend)
    backend.model,backend.torch,backend.device = model,torch,device
    backend.tokenizer = Tokenizer()
    backend.context_limit,backend.think_end,backend.eos_ids = 64,2,[1]
    backend.sampling = SamplingConfig(temperature=0.)
    return backend


def scripted(device):
    box = list(map(ord,r"\boxed{5}"))
    model = ScriptModel({30:box+[1],31:[2,91,1],33:[ord("}"),ord("7"),1],34:[65,1]})
    backend = backend_for(model,device)
    first,eof,limited = backend.generate_to_box([
        ([12,30],16,1,None),([31],16,2,None),([34],1,3,None),
    ])
    assert first.token_ids == box and first.finish_reason == "box"
    assert eof.token_ids == [2,91,1] and eof.finish_reason == "eos"
    assert limited.token_ids == [65] and limited.finish_reason == "length"
    assert backend.generate([12,31],3,4,reasoning=True).finish_reason == "think_end"
    assert backend.generate([12,31],3,4,reasoning=False).token_ids == [2,91,1]
    joined = backend.generate_to_box([([33],3,5,None)],leading=r"\boxed{17")[0]
    assert joined.token_ids == [ord("}")] and joined.finish_reason == "box"


def real_batches(device):
    torch.manual_seed(348)
    config = Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
        tie_word_embeddings=True)
    backend = backend_for(Qwen3ForCausalLM(config).to(device).eval(),device)
    greedy = SamplingConfig(temperature=0.)
    sampled = SamplingConfig(temperature=.65,top_p=.87,top_k=16)
    requests = [([20,10,22],5,123,False,greedy),([13],2,111,True,sampled),
                ([18,19],6,517,False,sampled),([16,17,20,21],3,27,True,greedy)]
    mixed = backend.generate_many(requests)
    single = [backend.generate_many([row])[0] for row in requests]
    reordered = backend.generate_many(list(reversed(requests)))[::-1]
    for batch in (single,reordered):
        assert [(r.token_ids,r.finish_reason) for r in mixed] == [(r.token_ids,r.finish_reason) for r in batch]
    for request,reply in zip(requests,mixed,strict=True):
        assert 0 < len(reply.token_ids) <= request[1] and reply.elapsed_s > 0


def tokenizer_paths(model):
    backend = TorchVoCBackend.__new__(TorchVoCBackend)
    backend.tokenizer = AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
    for question in ("What is two plus three?","A value is −7. Give the numerical value.","Compute x=1/3."):
        for thinking in (False,True):
            text = PROMPT.format(question=question) if thinking else question
            rendered = backend.tokenizer.apply_chat_template([{"role":"user","content":text}],
                tokenize=False, add_generation_prompt=True,enable_thinking=thinking)
            expected = backend.encode(rendered)+(backend.encode("<think>\n") if thinking else [])
            actual = backend.prepare(question) if thinking else backend.prepare_control(question)
            assert actual == expected and actual and all(type(token) is int for token in actual)


def run(device,output,model):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires CUDA for the selected device.")
    torch.set_num_threads(2)
    scripted(device)
    real_batches(device)
    if model is not None:
        tokenizer_paths(model)
    result = dict(device=device,torch=str(torch.__version__),mocked_stops_verified=True,
                  tiny_model_padding_and_cache_verified=True,sampling_ids_and_finish_reproducible=True,
                  production_tokenizer_paths_checked=model is not None,
                  scope="Scripted stop conditions and a randomly initialized small Qwen3. "
                        "Separate from fixed-weight model and full policy checks.")
    if output is not None:
        path = output.with_suffix(".next")
        path.write_text(json.dumps(result,indent=2)+"\n")
        path.replace(output)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--tokenizer-model",type=Path)
    args = parser.parse_args()
    run(args.device,args.output,args.tokenizer_model)
