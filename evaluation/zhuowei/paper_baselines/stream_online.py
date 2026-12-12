"""Measured five-policy deployment and development instrumentation on the v60 answer stream."""
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import torch
from voc_controller import NUDGE, last_boxed

from .deer import ids_hash
from .stream_rules import METHODS, eligible, scores

ROOT = Path(__file__).resolve().parents[3]
MODEL_BUNDLE = ROOT / "results/v68-remaining-baselines/stream_models.json"
THINK_CAP = 64
ANSWER_CAP = 512


@lru_cache(maxsize=1)
def load_bundle():
    return json.loads(MODEL_BUNDLE.read_text())


def boxed_branch(ctl, answer_prefix):
    # Use the same fresh prefill for training targets and deployed stops. Repeated
    # prefix tokens are input costs, including tokens already seen by the main stream.
    out = ctl.model(input_ids=torch.tensor([answer_prefix], device=ctl.device),
                    use_cache=True, logits_to_keep=1)
    answer, emitted = ctl._exit_answer(out.past_key_values, [])
    return answer or None, emitted, len(answer_prefix) + len(ctl.enc(NUDGE))


@torch.inference_mode()
def dev_probe(ctl, trace, depth):
    if not 0 <= depth <= trace["end_depth"]:
        raise ValueError("Exit probe requested outside the observed answer.")
    return boxed_branch(ctl, trace["ctx_ids"] + trace["answer_ids"][:depth])[0]


@torch.inference_mode()
def _run(ctl, question, seed, method=None, model=None):
    tracing = method is None
    ctl._sync()
    start = perf_counter()
    prompt = ctl._prompt_ids(question) + ctl.enc("<think>\n")
    torch.manual_seed(seed)
    sampled = ctl.model.generate(input_ids=torch.tensor([prompt], device=ctl.device), max_new_tokens=THINK_CAP,
                                 do_sample=True, temperature=.6, top_p=.95, top_k=20,
                                 eos_token_id=list(ctl.eos) + [ctl.think_end], pad_token_id=ctl.tok.eos_token_id)
    thought = sampled[0, len(prompt):].tolist()
    closed = thought[-1] == ctl.think_end
    ctx = prompt + thought + ctl.enc("\n\n" if closed else "\n</think>\n\n")
    out = ctl.model(input_ids=torch.tensor([ctx], device=ctl.device), use_cache=True, output_hidden_states=True)
    answer_ids, pieces, features, boundaries, checks = [], [], [], [], []
    log_probs, entropies = [0.], [0.]
    action = "cap"
    controller_seconds = 0.
    threshold = None if tracing else model["thresholds"][method]
    for depth in range(ANSWER_CAP):
        logits = out.logits[0, -1].float()
        best = int(logits.argmax().item())
        if best in ctl.eos:
            action = "natural_end"
            break
        ctl._sync()
        tick = perf_counter()
        newline = bool(pieces and "\n" in pieces[-1])
        if tracing or eligible(method, depth, newline):
            x = ctl._features(out.hidden_states, log_probs, entropies, depth, len(thought))
            if tracing:
                features.append(x.tolist())
                boundaries.append(newline)
            else:
                score = float(scores(model, method, x))
                checks.append({"depth": depth, "newline": newline, "score": score})
                if score >= threshold:
                    action = "stop"
        if action == "stop":
            controller_seconds += perf_counter() - tick
            break
        lp = logits.log_softmax(-1)
        log_probs.append(float(lp[best].item()))
        entropies.append(float(-(lp.exp() * lp).sum().item()))
        piece = ctl.tok.decode([best], skip_special_tokens=True)
        pieces.append(piece)
        controller_seconds += perf_counter() - tick
        answer_ids.append(best)
        if len(answer_ids) < ANSWER_CAP:
            out = ctl.model(input_ids=torch.tensor([[best]], device=ctl.device),
                            past_key_values=out.past_key_values, use_cache=True, output_hidden_states=True)

    text = ctl.tok.decode(answer_ids, skip_special_tokens=True)
    final = None if action == "stop" else last_boxed(text)
    force = not final
    exit_tokens, branch_prefill = 0, 0
    if force:
        final, exit_tokens, branch_prefill = boxed_branch(ctl, ctx + answer_ids)
    ctl._sync()
    elapsed = perf_counter() - start
    if tracing:
        return dict(x=features, newline=boundaries, pieces=pieces, ctx_ids=ctx, answer_ids=answer_ids,
                    full_answer=final, end_depth=len(answer_ids), think_sha=ids_hash(thought))
    tokens = len(thought) + len(answer_ids) + exit_tokens
    prefills = [len(prompt), len(ctx)] + ([branch_prefill] if force else [])
    audit = dict(timing_kind="standalone_online", thinking_cap=THINK_CAP, answer_cap=ANSWER_CAP,
                 exit_cap=ctl.meta["exit_max_tokens"], threshold=threshold, checks=checks,
                 prompt_sha=ids_hash(prompt), answer_prefix_sha=ids_hash(answer_ids), prefill_input_lengths=prefills,
                 branch_prefill_tokens=branch_prefill, readout="fresh_prefix_and_cached_nudge" if force else "last_box",
                 answer_tokens_before_readout=len(answer_ids), exit_prediction=final)
    return dict(answer=final, text=text, action=action, stop_at=len(answer_ids), forced_exit=force,
                generated_tokens=tokens, tokens=tokens, input_tokens=sum(prefills), think_tokens=len(thought),
                answer_tokens=len(answer_ids), exit_tokens=exit_tokens, seconds=elapsed,
                controller_seconds=controller_seconds, p_stop=[], policy_score=[], think_sha=ids_hash(thought),
                paper_audit=audit)


def dev_trace(ctl, question, seed):
    return _run(ctl, question, seed)


def run_method(ctl, question, seed, method):
    if method not in METHODS:
        raise ValueError(f"Unknown deployed stream policy: {method}")
    return _run(ctl, question, seed, method, load_bundle())
