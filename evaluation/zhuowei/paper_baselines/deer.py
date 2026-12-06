"""Online MATH-500 port of the team's native-thinking external-method experiment.

Source: runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/{src/run_external.py,
analysis/eval_external.py} at c80920308ffbae6075c45530bca4c86f3504eb36.
DEER: Yang et al., https://github.com/iie-ycx/DEER .

The local run uses the MATH-500 prompt, paired local seeds, and a completed
free-response box. All sampled tokens, including hesitation lookahead, terminal
markers and unsuccessful trial answers, contribute to the measured cost.
"""

import hashlib
import json
import math
import time

import torch
from transformers import StoppingCriteriaList

from evaluation.zhuowei.grading import extract_answer


METHOD = "deer_lam095"
THINK_CAP = 1024
PROBE_CAP = 24
THRESHOLD = 0.95
WAIT_WORDS = ("Wait", "But wait", "Hmm", "Alternatively", "Let me double",
              "Let me check", "Let me verify", "But let me", "Let me re",
              "Double-check", "Oh wait")
INDUCE = "The final answer is $\\boxed{"
CLOSE_THINK = "\n</think>\n\n"


def ids_hash(ids):
    """Use the same token-list hash as the pinned v68 runner."""
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]


class DeerRule:
    def __init__(self):
        self.tail = ""
        self.candidates = []

    def checkpoint(self, tokens, tokenizer):
        # In the archived replay, a paragraph's start was marked by inspecting
        # its next six tokens. Online we wait until enough of the cue is visible
        # and include those actual generated tokens in the deployment cost.
        t = len(tokens)
        self.tail = (self.tail + tokenizer.decode([tokens[-1]]))[-2:]
        checkpoints = []
        pending = []
        for start in self.candidates:
            cue = tokenizer.decode(tokens[start:t]).lstrip()
            if cue.startswith(WAIT_WORDS):
                checkpoints.append(start)
            elif t - start < 6:
                pending.append(start)
        if t >= 16 and self.tail == "\n\n":
            pending.append(t)
        self.candidates = pending
        # Multiple pending paragraph endings can correspond to blank lines.
        # For exact replay handle every qualifying prefix in chronological order.
        return checkpoints

    def accept(self, readout):
        lp = readout["log_probs"]
        return (readout["answer"] is not None and bool(lp)
                and sum(lp) / len(lp) >= math.log(THRESHOLD))


@torch.inference_mode()
def read_probe(ctl, prefix):
    """Independent greedy branch; discarded branches never modify native KV."""
    inputs = torch.tensor([prefix], device=ctl.device)
    out = ctl.model(input_ids=inputs, use_cache=True, logits_to_keep=1)
    emitted, log_probs = [], []
    answer, text = None, ""
    for step in range(PROBE_CAP):
        logits = out.logits[0, -1].float()
        token = int(logits.argmax().item())
        emitted.append(token)
        log_probs.append(round(float(logits.log_softmax(-1)[token].item()), 4))
        text = ctl.tok.decode(emitted, skip_special_tokens=True)
        answer = extract_answer(INDUCE + text)
        if answer is not None or token in ctl.eos or step + 1 == PROBE_CAP:
            break
        out = ctl.model(input_ids=torch.tensor([[token]], device=ctl.device),
                        past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    return {"answer": answer, "text": INDUCE + text, "tokens": len(emitted),
            "log_probs": log_probs, "input_tokens": len(prefix)}


@torch.inference_mode()
def solve_native(ctl, question, seed, *, rule):
    """Run the external method once with its actual observer and branch costs."""
    ctl._sync()
    started = time.perf_counter()
    prefix = ctl._prompt_ids(question) + ctl.enc("<think>\n")
    readout_suffix = ctl.enc(CLOSE_THINK) + ctl.enc(INDUCE)
    end_ids = set(ctl.eos) | {ctl.think_end}
    emitted = []
    probes = []
    accepted = None
    policy_seconds = 0.0

    def trial(depth):
        data = read_probe(ctl, prefix + emitted[:depth] + readout_suffix)
        data["depth"] = depth
        probes.append(data)
        return data

    def observe(input_ids, scores, **kwargs):
        nonlocal accepted, policy_seconds
        # Transformers on MPS can take one deferred padding step after a stop.
        # It discards this step from generate()'s output. Never probe or bill it.
        if accepted is not None or len(emitted) >= THINK_CAP or (emitted and emitted[-1] in end_ids):
            return True
        token = int(input_ids[0, -1].item())
        if input_ids.shape[1] != len(prefix) + len(emitted) + 1:
            raise RuntimeError("Expected one native token per stopping-rule call")
        emitted.append(token)
        if token in end_ids:
            return False
        t0 = time.perf_counter()
        points = rule.checkpoint(emitted, ctl.tok)
        if isinstance(points, int):
            points = [points]
        for point in points or ():
            p = trial(point)
            if rule.accept(p):
                accepted = p
                break
        policy_seconds += time.perf_counter() - t0
        return accepted is not None

    torch.manual_seed(seed)
    generated = ctl.model.generate(
        input_ids=torch.tensor([prefix], device=ctl.device), max_new_tokens=THINK_CAP,
        do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
        eos_token_id=sorted(end_ids), pad_token_id=ctl.tok.eos_token_id,
        stopping_criteria=StoppingCriteriaList([observe]))
    if generated[0, len(prefix):].tolist() != emitted:
        raise RuntimeError("Native generator and online stopping rule disagree on emitted tokens")
    natural_end = bool(emitted and emitted[-1] in end_ids)
    depth = len(emitted) - int(natural_end)
    if accepted is not None:
        result = accepted
        action = "stop"
    elif probes and probes[-1]["depth"] == depth:
        result = probes[-1]
        action = "natural_end" if natural_end else "cap"
    else:
        result = trial(depth)
        action = "natural_end" if natural_end else "cap"
    ctl._sync()
    wall = time.perf_counter() - started
    probe_tokens = sum(p["tokens"] for p in probes)
    total = len(emitted) + probe_tokens
    first64 = ids_hash(emitted[:64]) if len(emitted) >= 64 or natural_end else None
    audit = {
        "thinking_cap": THINK_CAP, "readout_cap": PROBE_CAP, "prompt_sha": ids_hash(prefix),
        "native_first64_sha": first64, "native_prefix64_length": min(len(emitted),64),
        "native_exit_marker": natural_end, "actual_native_tokens": len(emitted),
        "decision_prefix_tokens": result["depth"], "generated_probe_tokens": probe_tokens,
        "probe_count": len(probes), "probes": probes,
    }
    return {
        "answer": result["answer"], "action": action, "stop_at": result["depth"],
        "text": result["text"], "tokens": total, "generated_tokens": total,
        "input_tokens": len(prefix) + sum(p["input_tokens"] for p in probes),
        "think_tokens": len(emitted), "answer_tokens": probe_tokens - result["tokens"],
        "exit_tokens": result["tokens"], "seconds": wall, "controller_seconds": policy_seconds,
        "forced_exit": True, "think_sha": ids_hash(emitted), "p_stop": [], "policy_score": [],
        "paper_audit": audit,
    }


def solve(ctl, question, seed):
    return solve_native(ctl, question, seed, rule=DeerRule())
