"""Use the same MLX generation request before and after the initial answer checkpoint."""

from dataclasses import asdict
from time import perf_counter

import mlx.core as mx
from mlx_lm.generate import BatchGenerator, StopSequences

from stochastic_voc.short_path import complete_box
from voc_baseline.inference import Generation


def greedy(logits):
    return mx.argmax(logits,axis=-1)


def generate_at_checkpoint(backend, requests, first_cap, should_extend):
    """At the checkpoint call should_extend(index, tokens, text) before retiring the request."""
    if not requests:
        return [],dict(checkpoints=0,continued=0,prefill_tokens=0,generated=0)
    if len(requests)>16 or any(not 0<first_cap<cap or len(prompt)+cap>backend.context_limit
                               for prompt,cap in requests):
        raise ValueError("Batch or checkpoint exceeds the pinned backend.")
    began = perf_counter()
    generator = BatchGenerator(backend.model,sampler=greedy,completion_batch_size=16,
                               prefill_batch_size=min(8,len(requests)))
    finishes,elapsed = {},{}
    checked = continued = 0
    try:
        with generator.stats() as stats:
            uids = generator.insert([request[0] for request in requests],
                max_tokens=[request[1] for request in requests],
                stop_sequences=[StopSequences([[item] for item in backend.eos_ids]) for _ in requests])
            tokens = {uid:[] for uid in uids}
            index = {uid:i for i,uid in enumerate(uids)}
            while len(finishes)<len(uids):
                responses = generator.next_generated()
                if not responses:
                    raise RuntimeError("Batch ended before every request finished.")
                retired = []
                for response in responses:
                    uid = response.uid
                    ids = tokens[uid]
                    ids.append(response.token)
                    reason = response.finish_reason
                    at_checkpoint = reason is None and len(ids)==first_cap
                    closing = backend.closing_token(response.token)
                    text = backend.tokenizer.decode(ids,skip_special_tokens=True) if closing or at_checkpoint else None
                    original_reason = reason
                    if closing and complete_box(text) is not None:
                        reason = "box"
                    elif at_checkpoint:
                        checked += 1
                        extend = should_extend(index[uid],tuple(ids),text)
                        continued += int(extend)
                        if not extend:
                            reason = "length"
                    if reason:
                        finishes[uid] = "eos" if reason=="stop" else reason
                        elapsed[uid] = perf_counter()-began
                        if original_reason is None:
                            retired.append(uid)
                if retired:
                    generator.remove(retired)
            mx.synchronize(generator.stream)
    finally:
        generator.close()
    draws = [Generation(tokens[uid],backend.tokenizer.decode(tokens[uid],skip_special_tokens=True),
                        finishes[uid],elapsed[uid]) for uid in uids]
    return draws,dict(checkpoints=checked,continued=continued,prefill_tokens=stats.prompt_tokens,
                      generated=stats.generation_tokens)


def decode(ledger, v60, pairs, states, should_extend, first_cap=384, final_cap=512):
    """Match v60's greedy finalization and put the continuous request in its existing ledger."""
    slots = [i for i,state in enumerate(states) if state.finish_reason!="eos"]
    requests = [(v60.short.complete_state_input(ledger,states[i]),final_cap) for i in slots]

    def choose(i,tokens,text):
        return should_extend(slots[i],tokens,text)

    generated,stats = generate_at_checkpoint(ledger.backend,requests,first_cap,choose)
    ledger.record(requests,generated)
    by_slot = dict(zip(slots,generated,strict=True))
    return [asdict(by_slot[i]) if i in by_slot else None for i in range(len(pairs))],stats
