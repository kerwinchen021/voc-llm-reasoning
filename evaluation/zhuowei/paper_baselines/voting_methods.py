"""NoThinking, four-sample self-consistency and two-sample-window ESC on MATH-500.

Settings follow the team's ext-baselines-a/src/run_external.py and
analysis/eval_external.py at c80920308ffbae6075c45530bca4c86f3504eb36.
For open-ended MATH, a complete, nonempty LaTeX box supplies the prediction.
SC and ESC charge the recorded sequential generation times of the samples used.
"""
from collections import Counter
import hashlib
import json
import re
import time

import torch
from transformers import StoppingCriteriaList

from evaluation.zhuowei.grading import extract_answer
from .deer import ids_hash


NOTHINKING = "no_thinking"
SC = "sc_native4"
ESC = "esc_native_w2"
THINK_CAP = 1024
ANSWER_CAP = 512
PREFILL = "Okay, I think I have finished thinking.\n"
SAMPLING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
BOX = re.compile(r"\\boxed\s*\{")


def boxed_prediction(text):
    return extract_answer(text) if BOX.search(text) else None


def answer_seed(question, seed):
    encoded = json.dumps(["math500-answer", seed, question], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**31)


def _sample(ctl, prefix, seed, cap, end_ids, stop=None):
    torch.manual_seed(seed)
    inputs = torch.tensor([prefix], device=ctl.device)
    criteria = StoppingCriteriaList([stop]) if stop is not None else None
    output = ctl.model.generate(input_ids=inputs, max_new_tokens=cap,
                                eos_token_id=sorted(end_ids), pad_token_id=ctl.tok.eos_token_id,
                                stopping_criteria=criteria, **SAMPLING)
    return output[0, len(prefix):].tolist()


@torch.inference_mode()
def generate_sample(ctl, question, seed, *, nothinking=False):
    """Generate and time one independent sample; preserve paper_audit when storing it."""
    ctl._sync()
    start = time.perf_counter()
    prompt = ctl._prompt_ids(question) + ctl.enc("<think>\n")
    answer_rng = answer_seed(question, seed)
    thought = []
    think_finish = "skipped"
    if nothinking:
        suffix = ctl.enc(PREFILL) + [ctl.think_end] + ctl.enc("\n\n")
    else:
        thought = _sample(ctl, prompt, seed, THINK_CAP, ctl.eos | {ctl.think_end})
        if thought[-1] == ctl.think_end:
            think_finish = "think_end"
        elif thought[-1] in ctl.eos:
            think_finish = "eos"
        else:
            think_finish = "cap"
        suffix = ctl.enc("\n\n" if think_finish == "think_end" else "\n</think>\n\n")
    ctl._sync()
    prepared_at = time.perf_counter()
    answer_prompt = prompt + thought + suffix
    prediction = None
    token_closes = {}

    def box_complete(ids, scores, **kwargs):
        nonlocal prediction
        if prediction is not None:
            return True
        token = int(ids[0, -1].item())
        if token not in token_closes:
            token_closes[token] = "}" in ctl.tok.decode([token], skip_special_tokens=True)
        if token_closes[token]:
            text = ctl.tok.decode(ids[0, len(answer_prompt):].tolist(), skip_special_tokens=True)
            prediction = boxed_prediction(text)
        return prediction is not None

    answer_ids = _sample(ctl, answer_prompt, answer_rng, ANSWER_CAP, ctl.eos, box_complete)
    text = ctl.tok.decode(answer_ids, skip_special_tokens=True)
    prediction = boxed_prediction(text)
    ctl._sync()
    done = time.perf_counter()
    finish = "box" if prediction is not None else "eos" if answer_ids[-1] in ctl.eos else "cap"
    tokens = len(thought) + len(answer_ids)
    input_tokens = len(answer_prompt) + (0 if nothinking else len(prompt))
    audit = {
        "sample_seed": seed, "answer_seed": answer_rng, "nothinking": nothinking,
        "thinking_cap": 0 if nothinking else THINK_CAP, "answer_cap": ANSWER_CAP,
        "thinking_finish": think_finish, "answer_finish": finish, "prompt_sha": ids_hash(prompt),
        "native_first64_sha": ids_hash(thought[:64]) if thought else None,
        "prefill_input_lengths": [len(answer_prompt)] if nothinking else [len(prompt), len(answer_prompt)],
        "thinking_and_setup_seconds": prepared_at-start, "answer_seconds": done-prepared_at,
        "timing": "individually synchronized end-to-end sample",
    }
    return {
        "answer": prediction, "text": text, "action": finish, "stop_at": len(answer_ids),
        "forced_exit": False, "tokens": tokens, "generated_tokens": tokens,
        "input_tokens": input_tokens, "think_tokens": len(thought), "answer_tokens": len(answer_ids),
        "exit_tokens": 0, "think_sha": ids_hash(thought), "seconds": done-start,
        "controller_seconds": 0.0, "p_stop": [], "policy_score": [], "paper_audit": audit,
    }


def vote_samples(records, *, early_stop=False):
    """Vote over ordered, separately recorded native samples for a single question."""
    if len(records) != 4:
        raise ValueError("Supply four native samples in the experiment's fixed seed order")
    if len({(r["problem_id"], r["model_revision"], r["device"]) for r in records}) != 1:
        raise ValueError("Native vote samples must share the same question, model and device")
    seeds = [r["paper_audit"]["sample_seed"] for r in records]
    if len(set(seeds)) != 4 or any(r["paper_audit"]["nothinking"] for r in records):
        raise ValueError("Native voting requires four distinct native sampling seeds")
    predictions = [boxed_prediction(r["final_answer"]) for r in records]
    used = 4
    unanimous = False
    if early_stop:
        for start in (0, 2):
            first, second = predictions[start:start+2]
            if first is not None and first == second:
                used = start+2
                unanimous = True
                break
    selected = records[:used]
    votes = Counter(p for p in predictions[:used] if p is not None)
    winner = votes.most_common(1)[0][0] if votes else None
    sums = {field: sum(r[field] for r in selected) for field in
            ("generated_tokens", "input_tokens", "think_tokens", "answer_tokens", "exit_tokens",
             "controller_seconds", "wall_seconds")}
    audit = {
        "method": ESC if early_stop else SC, "sample_count": used, "sample_seeds": seeds[:used],
        "sample_answers": predictions[:used], "sample_generated_tokens": [r["generated_tokens"] for r in selected],
        "sample_wall_seconds": [r["wall_seconds"] for r in selected], "vote_counts": dict(votes),
        "unanimous_window": unanimous, "timing": "sum of sequential sample times; vote replay excluded",
    }
    return {
        "answer": winner, "text": "\\boxed{" + winner + "}" if winner is not None else "",
        "action": "vote", "stop_at": used, "forced_exit": False, "tokens": sums["generated_tokens"],
        "generated_tokens": sums["generated_tokens"], "input_tokens": sums["input_tokens"],
        "think_tokens": sums["think_tokens"], "answer_tokens": sums["answer_tokens"],
        "exit_tokens": sums["exit_tokens"], "think_sha": ids_hash([r["think_sha"] for r in selected]),
        "seconds": sums["wall_seconds"], "controller_seconds": sums["controller_seconds"],
        "p_stop": [], "policy_score": [], "paper_audit": audit,
    }
