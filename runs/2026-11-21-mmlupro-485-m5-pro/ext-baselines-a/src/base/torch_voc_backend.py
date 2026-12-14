"""Batched Torch Qwen adapter with exact request budgets and numeric-box stopping."""

from functools import lru_cache
from time import perf_counter

from stochastic_voc.short_path import complete_box
from voc_baseline.inference import Generation, HFBackend, PROMPT


class TorchVoCBackend(HFBackend):
    def __init__(self, config, sampling):
        super().__init__(config,sampling)
        self.context_limit = min(8192,self.context_limit)
        self.metadata.update(backend="torch_voc",context_limit=self.context_limit,
                             exact_box_stopping=True, prefix_caching=False,max_num_seqs=16)

    def prompt_ids(self,text,thinking):
        return list(self.tokenizer.apply_chat_template(
            [{"role":"user","content":text}],tokenize=True,add_generation_prompt=True,
            enable_thinking=thinking,return_dict=False))

    def prepare(self,question):
        return self.prompt_ids(PROMPT.format(question=question),True)+self.encode("<think>\n")

    def prepare_control(self,text):
        return self.prompt_ids(text,False)

    @lru_cache(maxsize=8192)
    def closing_token(self, token):
        return "}" in self.tokenizer.decode([token],skip_special_tokens=True)

    def select_token(self, logits, sampling, rng):
        torch = self.torch
        scores = logits.float()/sampling.temperature
        if sampling.top_k:
            values,ids = torch.topk(scores,min(scores.numel(),sampling.top_k))
        else:
            values,ids = torch.sort(scores,descending=True)
        weights = values.softmax(dim=-1)
        kept = weights.cumsum(dim=-1)-weights < sampling.top_p
        weights = weights.masked_fill(~kept,0.)
        return ids[torch.multinomial(weights,1,generator=rng)][0]

    def _generate(self, requests, box, leading=""):
        if not requests:
            return []
        if len(requests)>16 or any(not prefix or budget<1 or len(prefix)+budget>self.context_limit
                                   for prefix,budget,*_ in requests):
            raise ValueError("A request exceeds the registered batch, token budget or context.")
        torch = self.torch
        tensor = lambda values: torch.tensor(values,dtype=torch.long,device=self.device)
        width = max(len(request[0]) for request in requests)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        prompts = tensor([[pad]*(width-len(request[0]))+list(request[0]) for request in requests])
        mask = tensor([[0]*(width-len(request[0]))+[1]*len(request[0]) for request in requests])
        positions = (mask.cumsum(dim=-1)-1).clamp_min(0)
        options,stops,rngs = [],[],[]
        for request in requests:
            _,_,seed,reasoning,*override = request
            sampling = override[0] if override and override[0] is not None else self.sampling
            options.append(sampling)
            stops.append(set(self.eos_ids+([self.think_end] if reasoning else [])))
            rngs.append(torch.Generator(device=self.device).manual_seed(seed) if sampling.temperature else None)
        active = list(range(len(requests)))
        emitted = [[] for _ in requests]
        result = [None]*len(requests)
        self._synchronize()
        start = perf_counter()
        with torch.inference_mode():
            next_output = self.model(input_ids=prompts,attention_mask=mask,position_ids=positions,
                                     use_cache=True,logits_to_keep=1)
            while active:
                logits = next_output.logits[:,0,:]
                picked = logits.argmax(dim=-1)
                for i,index in enumerate(active):
                    if rngs[index] is not None:
                        picked[i] = self.select_token(logits[i],options[index],rngs[index])
                token_ids = picked.tolist()
                keep = []
                for i,(index,token) in enumerate(zip(active,token_ids,strict=True)):
                    sequence = emitted[index]
                    sequence.append(token)
                    reason = None
                    if box and self.closing_token(token):
                        text = self.tokenizer.decode(sequence,skip_special_tokens=True)
                        if complete_box(leading+text) is not None:
                            reason = "box"
                    if reason is None and token in stops[index]:
                        reason = "think_end" if requests[index][3] and token == self.think_end else "eos"
                    if reason is None and len(sequence) == requests[index][1]:
                        reason = "length"
                    if reason is None:
                        keep.append(i)
                    else:
                        result[index] = Generation(sequence,self.tokenizer.decode(sequence,skip_special_tokens=True),
                                                   reason,perf_counter()-start)
                if not keep:
                    break
                cache = next_output.past_key_values
                index = tensor(keep)
                if len(keep) < len(active):
                    cache.batch_select_indices(index)
                mask = mask.index_select(0,index)
                position = mask.sum(dim=-1,keepdim=True)
                mask = torch.cat((mask,torch.ones_like(position)),dim=-1)
                next_output = self.model(input_ids=picked.index_select(0,index).unsqueeze(1),
                                         attention_mask=mask,position_ids=position,past_key_values=cache,
                                         use_cache=True,logits_to_keep=1)
                active = [active[i] for i in keep]
        self._synchronize()
        return result

    def generate_many(self, requests):
        return self._generate(requests,box=False)

    def generate_to_box(self, requests, leading=""):
        return self._generate([(p,n,s,False,sample) for p,n,s,sample in requests],box=True,leading=leading)

    def generate(self, prefix, max_tokens, seed, *, reasoning, sampling=None):
        return self.generate_many([(prefix,max_tokens,seed,reasoning,sampling)])[0]
