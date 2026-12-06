"""Native ThinkBrake on the local Qwen3 MATH-500 pipeline.

The authors' Eq. (1)-(3) compares the temperature-scaled best-continuation /
</think> log-probability margin at sentence boundaries
(https://aclanthology.org/2026.findings-acl.1095/). The team leaderboard's
native 512 setting supplies tau=0.1 and the 512-token thinking/answer budgets.
Here the observable sentence ends are ASCII sentence punctuation and line
breaks. The math answer is greedy and stops on the first complete nonempty
LaTeX box. Prompt, model, and seeds are the local paired evaluation settings.
"""

import time

import torch
from transformers import LogitsProcessorList, StoppingCriteriaList

from .deer import ids_hash
from .voting_methods import boxed_prediction


METHOD = "thinkbrake"
THINK_CAP = 512
ANSWER_CAP = 512
TEMPERATURE = 0.6
THRESHOLD = 0.1


def sentence_end(piece):
    """Detect a completed sentence or line from the latest decoded token."""
    return "\n" in piece.rstrip(" \t\r")[-1:] or piece.rstrip().endswith((".", "!", "?"))


class MarginGate:
    def __init__(self, ctl, prefix_len):
        self.ctl = ctl
        self.prefix_len = prefix_len
        self.boundaries = {}
        self.checks = []
        self.forced = False
        self.seconds = 0.0

    def __call__(self, input_ids, scores):
        depth = input_ids.shape[1] - self.prefix_len
        if not (0 < depth < THINK_CAP) or self.forced:
            return scores
        previous = int(input_ids[0, -1].item())
        if previous in self.ctl.eos or previous == self.ctl.think_end:
            return scores
        start = time.perf_counter()
        if previous not in self.boundaries:
            self.boundaries[previous] = sentence_end(self.ctl.tok.decode([previous]))
        if self.boundaries[previous]:
            # HF calls user logits processors before temperature and top-k/p
            # warpers. The finite-vocabulary log normalizer cancels exactly.
            top = scores[0].float().topk(2)
            close = self.ctl.think_end
            top_is_close = int(top.indices[0].item()) == close
            best_other = top.values[int(top_is_close)]
            margin = float(((best_other - scores[0, close].float()) / TEMPERATURE).item())
            self.forced = margin <= THRESHOLD
            self.checks.append({"depth": depth, "margin": margin, "close_was_argmax": top_is_close,
                                "force_close": self.forced})
            if self.forced:
                scores = torch.full_like(scores, -float("inf"))
                scores[0, close] = 0.0
        self.seconds += time.perf_counter() - start
        return scores


@torch.inference_mode()
def run_method(ctl, question, seed, method=METHOD):
    if method != METHOD:
        raise ValueError(f"Unknown native ThinkBrake method: {method!r}")
    ctl._sync()
    start = time.perf_counter()
    prompt = ctl._prompt_ids(question) + ctl.enc("<think>\n")
    gate = MarginGate(ctl, len(prompt))
    torch.manual_seed(seed)
    native = ctl.model.generate(
        input_ids=torch.tensor([prompt], device=ctl.device), max_new_tokens=THINK_CAP,
        do_sample=True, temperature=TEMPERATURE, top_p=0.95, top_k=20, logits_processor=LogitsProcessorList([gate]),
        eos_token_id=sorted(set(ctl.eos) | {ctl.think_end}), pad_token_id=ctl.tok.eos_token_id)
    thought = native[0, len(prompt):].tolist()
    closed = thought[-1] == ctl.think_end
    if gate.forced and not closed:
        raise RuntimeError("ThinkBrake forced a closing token that was not in the native output.")
    if gate.forced:
        think_finish = "gate"
    elif closed:
        think_finish = "think_end"
    elif thought[-1] in ctl.eos:
        think_finish = "eos"
    else:
        think_finish = "cap"
    # A gate-forced close is an emitted token and is included in think_tokens.
    # At the hard cap the close directive is supplied as input to the answer.
    suffix = ctl.enc("\n\n" if closed else "\n</think>\n\n")
    answer_prompt = prompt + thought + suffix
    ctl._sync()
    answer_start = time.perf_counter()
    closers = {}
    found = None

    def box_complete(input_ids, scores, **kwargs):
        nonlocal found
        if found is not None:
            return True
        last = int(input_ids[0, -1].item())
        if last not in closers:
            closers[last] = "}" in ctl.tok.decode([last], skip_special_tokens=True)
        if closers[last]:
            text = ctl.tok.decode(input_ids[0, len(answer_prompt):].tolist(), skip_special_tokens=True)
            found = boxed_prediction(text)
        return found is not None

    emitted = ctl.model.generate(
        input_ids=torch.tensor([answer_prompt], device=ctl.device), max_new_tokens=ANSWER_CAP,
        do_sample=False, eos_token_id=sorted(ctl.eos), pad_token_id=ctl.tok.eos_token_id,
        stopping_criteria=StoppingCriteriaList([box_complete]))
    answer_ids = emitted[0, len(answer_prompt):].tolist()
    text = ctl.tok.decode(answer_ids, skip_special_tokens=True)
    prediction = boxed_prediction(text)
    ctl._sync()
    end = time.perf_counter()
    answer_finish = "box" if prediction is not None else "eos" if answer_ids[-1] in ctl.eos else "cap"
    total = len(thought) + len(answer_ids)
    terminal = closed or think_finish == "eos"
    depth = len(thought) - int(terminal)
    shared = thought[:-1] if gate.forced else thought
    prefix_sha = ids_hash(shared[:64]) if len(shared) >= 64 or (terminal and not gate.forced) else None
    audit = {
        "timing_kind": "standalone_online", "thinking_cap": THINK_CAP, "answer_cap": ANSWER_CAP,
        "tau": THRESHOLD, "temperature": TEMPERATURE, "boundary": "token ends with . ! ? or line break",
        "margin_definition": "(best non-close logit minus close logit) / temperature, before top-k and top-p",
        "checks": gate.checks, "boundary_checks": len(gate.checks), "gate_fired": gate.forced,
        "thinking_finish": think_finish, "answer_finish": answer_finish, "decision_prefix_tokens": depth,
        "prompt_sha": ids_hash(prompt), "native_first64_sha": prefix_sha, "native_prefix64_length": min(64,len(shared)),
        "actual_native_tokens": len(thought), "native_exit_marker": terminal, "probe_count": 0,
        "generated_probe_tokens": 0, "prefill_input_lengths": [len(prompt), len(answer_prompt)],
        "thinking_and_setup_seconds": answer_start - start, "answer_seconds": end - answer_start,
    }
    action = "stop" if gate.forced else "natural_end" if terminal else "cap"
    return {
        "answer": prediction, "text": text, "action": action, "stop_at": depth,
        "forced_exit": gate.forced, "think_sha": ids_hash(thought), "generated_tokens": total, "tokens": total,
        "input_tokens": len(prompt) + len(answer_prompt), "think_tokens": len(thought),
        "answer_tokens": len(answer_ids), "exit_tokens": 0, "seconds": end - start,
        "controller_seconds": gate.seconds, "p_stop": [], "policy_score": [], "paper_audit": audit,
    }
