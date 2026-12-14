"""TorchVoCBackend that also records per-token confidence signals.

The decoding loop is copied from torch_voc_backend.TorchVoCBackend._generate. The only
additions compute statistics of the logits that the loop already holds; token choice,
random-number consumption, stopping and budgets are unchanged, so outputs are identical
to the uninstrumented backend for the same seeds.

For every generated token we keep:
  lp   log-probability of the emitted token under the untempered model distribution
  ent  entropy (nats) of the untempered next-token distribution
  gap  logit gap between the top-1 and top-2 tokens
Signals are stored per returned Generation, keyed by its exact token sequence, and looked
up afterwards with take(token_ids).
"""
from time import perf_counter

from torch_voc_backend import TorchVoCBackend
from voc_baseline.inference import Generation
from stochastic_voc.short_path import complete_box


class SignalBackend(TorchVoCBackend):
    def __init__(self, config, sampling):
        super().__init__(config, sampling)
        self.signals = {}
        self.metadata.update(signal_recording="lp,ent,gap per emitted token")

    def take(self, token_ids):
        """Return (and forget) the signals recorded for an exact emitted sequence."""
        return self.signals.pop(tuple(token_ids), None)

    def _generate(self, requests, box, leading=""):
        if not requests:
            return []
        if len(requests) > 16 or any(not prefix or budget < 1 or len(prefix) + budget > self.context_limit
                                     for prefix, budget, *_ in requests):
            raise ValueError("A request exceeds the registered batch, token budget or context.")
        torch = self.torch
        tensor = lambda values: torch.tensor(values, dtype=torch.long, device=self.device)
        width = max(len(request[0]) for request in requests)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        prompts = tensor([[pad] * (width - len(request[0])) + list(request[0]) for request in requests])
        mask = tensor([[0] * (width - len(request[0])) + [1] * len(request[0]) for request in requests])
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        options, stops, rngs = [], [], []
        for request in requests:
            _, _, seed, reasoning, *override = request
            sampling = override[0] if override and override[0] is not None else self.sampling
            options.append(sampling)
            stops.append(set(self.eos_ids + ([self.think_end] if reasoning else [])))
            rngs.append(torch.Generator(device=self.device).manual_seed(seed) if sampling.temperature else None)
        active = list(range(len(requests)))
        emitted = [[] for _ in requests]
        stats = [{"lp": [], "ent": [], "gap": []} for _ in requests]
        result = [None] * len(requests)
        self._synchronize()
        start = perf_counter()
        with torch.inference_mode():
            next_output = self.model(input_ids=prompts, attention_mask=mask, position_ids=positions,
                                     use_cache=True, logits_to_keep=1)
            while active:
                logits = next_output.logits[:, 0, :]
                picked = logits.argmax(dim=-1)
                for i, index in enumerate(active):
                    if rngs[index] is not None:
                        picked[i] = self.select_token(logits[i], options[index], rngs[index])
                # --- instrumentation: reads logits only, no randomness consumed ---
                raw = logits.float()
                logp = raw.log_softmax(dim=-1)
                ent = -(logp.exp() * logp).sum(dim=-1)
                top2 = raw.topk(2, dim=-1).values
                chosen = logp.gather(1, picked.unsqueeze(1)).squeeze(1)
                lp_l, ent_l, gap_l = chosen.tolist(), ent.tolist(), (top2[:, 0] - top2[:, 1]).tolist()
                # ---------------------------------------------------------------
                token_ids = picked.tolist()
                keep = []
                for i, (index, token) in enumerate(zip(active, token_ids, strict=True)):
                    sequence = emitted[index]
                    sequence.append(token)
                    s = stats[index]
                    s["lp"].append(round(lp_l[i], 4)); s["ent"].append(round(ent_l[i], 4)); s["gap"].append(round(gap_l[i], 3))
                    reason = None
                    if box and self.closing_token(token):
                        text = self.tokenizer.decode(sequence, skip_special_tokens=True)
                        if complete_box(leading + text) is not None:
                            reason = "box"
                    if reason is None and token in stops[index]:
                        reason = "think_end" if requests[index][3] and token == self.think_end else "eos"
                    if reason is None and len(sequence) == requests[index][1]:
                        reason = "length"
                    if reason is None:
                        keep.append(i)
                    else:
                        result[index] = Generation(sequence, self.tokenizer.decode(sequence, skip_special_tokens=True),
                                                   reason, perf_counter() - start)
                        self.signals[tuple(sequence)] = stats[index]
                if not keep:
                    break
                cache = next_output.past_key_values
                index = tensor(keep)
                if len(keep) < len(active):
                    cache.batch_select_indices(index)
                mask = mask.index_select(0, index)
                position = mask.sum(dim=-1, keepdim=True)
                mask = torch.cat((mask, torch.ones_like(position)), dim=-1)
                next_output = self.model(input_ids=picked.index_select(0, index).unsqueeze(1),
                                         attention_mask=mask, position_ids=position, past_key_values=cache,
                                         use_cache=True, logits_to_keep=1)
                active = [active[i] for i in keep]
        self._synchronize()
        return result
