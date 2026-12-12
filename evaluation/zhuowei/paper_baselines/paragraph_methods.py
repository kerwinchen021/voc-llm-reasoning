"""Run the team's HALT-CoT and answer-convergence rules on shared online probes.

Pinned team source: c80920308ffbae6075c45530bca4c86f3504eb36,
ext-baselines-a/src/run_external.py (positions), src/signal_backend.py (entropy)
and analysis/eval_external.py (method rules). The two policies visit the same
paragraph boundaries until one exits. Each elapsed time is a synchronized
measurement from the shared start until that policy's returned answer is ready.
It includes the joint observer, not a separate standalone timing run.
"""

import time

import torch
from transformers import StoppingCriteriaList

from .deer import CLOSE_THINK, INDUCE, PROBE_CAP, THINK_CAP, ids_hash, read_probe


HALT = "halt_entropy002"
CONVERGENCE = "answer_convergence_k10"
METHODS = (HALT, CONVERGENCE)
ENTROPY_THRESHOLD = 0.02
CONSECUTIVE_ANSWERS = 10
MIN_PARAGRAPH_TOKENS = 16


def read_paragraph_probe(ctl, inputs):
    """Use the same greedy readout as DEER and record its first-token entropy."""
    first_entropy = None

    def capture_first_logits(module, args, output):
        nonlocal first_entropy
        if first_entropy is None:
            lp = output.logits[0, -1].float().log_softmax(-1)
            first_entropy = round(float(-(lp.exp() * lp).sum().item()), 4)

    # The side probe has an independent KV cache. The hook neither samples
    # nor changes logits and is removed before native thinking resumes.
    handle = ctl.model.register_forward_hook(capture_first_logits)
    try:
        probe = read_probe(ctl, inputs)
    finally:
        handle.remove()
    if first_entropy is None:
        raise ValueError("The readout produced no first-token distribution.")
    probe["first_token_entropy"] = first_entropy
    return probe


def same_last_ten(probes):
    if len(probes) < CONSECUTIVE_ANSWERS:
        return False
    answers = [p["answer"] for p in probes[-CONSECUTIVE_ANSWERS:]]
    return bool(answers[-1]) and all(a == answers[-1] for a in answers)


@torch.inference_mode()
def run_pair(ctl, question, seed):
    ctl._sync()
    started = time.perf_counter()
    prompt = ctl._prompt_ids(question) + ctl.enc("<think>\n")
    suffix = ctl.enc(CLOSE_THINK) + ctl.enc(INDUCE)
    end_ids = set(ctl.eos) | {ctl.think_end}
    emitted, probes = [], []
    # Snapshot only small counters inside the timed generation. We materialize
    # each result below using the appropriate prefix of both shared lists.
    snapshots = {}
    tail = ""
    observer_seconds = 0.0

    def trial(depth):
        p = read_paragraph_probe(ctl, prompt + emitted[:depth] + suffix)
        p["depth"] = depth
        probes.append(p)
        return p

    def observe(input_ids, scores, **kwargs):
        nonlocal tail, observer_seconds
        # Transformers on MPS may take a deferred padding step after a stop.
        if len(snapshots) == len(METHODS) or len(emitted) >= THINK_CAP or (emitted and emitted[-1] in end_ids):
            return True
        token = int(input_ids[0, -1].item())
        if input_ids.shape[1] != len(prompt) + len(emitted) + 1:
            raise RuntimeError("Expected one native token per stopping-rule call.")
        emitted.append(token)
        if token in end_ids:
            return False
        before = time.perf_counter()
        tail = (tail + ctl.tok.decode([token]))[-2:]
        depth = len(emitted)
        if tail == "\n\n" and MIN_PARAGRAPH_TOKENS <= depth < THINK_CAP:
            probe = trial(depth)
            stop = []
            if HALT not in snapshots and probe["answer"] and probe["first_token_entropy"] < ENTROPY_THRESHOLD:
                stop.append(HALT)
            if CONVERGENCE not in snapshots and same_last_ten(probes):
                stop.append(CONVERGENCE)
            if stop:
                ctl._sync()
                now = time.perf_counter()
                for method in stop:
                    snapshots[method] = (depth, len(probes), "stop", now - started,
                                         observer_seconds + now - before)
        observer_seconds += time.perf_counter() - before
        return len(snapshots) == len(METHODS)

    torch.manual_seed(seed)
    generated = ctl.model.generate(
        input_ids=torch.tensor([prompt], device=ctl.device), max_new_tokens=THINK_CAP,
        do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
        eos_token_id=sorted(end_ids), pad_token_id=ctl.tok.eos_token_id,
        stopping_criteria=StoppingCriteriaList([observe]))
    if generated[0, len(prompt):].tolist() != emitted:
        raise RuntimeError("Observed native tokens differ from the generation output.")
    if len(snapshots) < len(METHODS):
        terminal = bool(emitted and emitted[-1] in end_ids)
        depth = len(emitted) - int(terminal)
        if not probes or probes[-1]["depth"] != depth:
            trial(depth)
        ctl._sync()
        wall = time.perf_counter() - started
        for method in METHODS:
            if method not in snapshots:
                snapshots[method] = (len(emitted), len(probes), "natural_end" if terminal else "cap",
                                     wall, observer_seconds)

    results = {}
    for method, (count, number, action, wall, observer) in snapshots.items():
        native = emitted[:count]
        used = probes[:number]
        final = used[-1]
        probe_tokens = sum(p["tokens"] for p in used)
        total = count + probe_tokens
        terminal = action == "natural_end"
        audit = {
            "timing_kind": "shared_online_prefix", "timing_includes_joint_observer": True,
            "thinking_cap": THINK_CAP, "readout_cap": PROBE_CAP, "prompt_sha": ids_hash(prompt),
            "native_first64_sha": ids_hash(native[:64]) if count >= 64 or terminal else None,
            "native_prefix64_length": min(count, 64), "native_exit_marker": terminal,
            "actual_native_tokens": count, "decision_prefix_tokens": final["depth"],
            "generated_probe_tokens": probe_tokens, "probe_count": number, "probes": used,
        }
        results[method] = {
            "answer": final["answer"], "action": action, "stop_at": final["depth"], "text": final["text"],
            "tokens": total, "generated_tokens": total,
            "input_tokens": len(prompt) + sum(p["input_tokens"] for p in used),
            "think_tokens": count, "answer_tokens": probe_tokens - final["tokens"],
            "exit_tokens": final["tokens"], "seconds": wall, "controller_seconds": observer,
            "forced_exit": True, "think_sha": ids_hash(native), "p_stop": [], "policy_score": [],
            "paper_audit": audit,
        }
    return results
