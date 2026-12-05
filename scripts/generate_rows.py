"""Step 1 — base trajectories ("rows") for any chat model: short thinking, then a greedy chain of thought.
For each question and seed:
  prompt   = chat template (enable_thinking=True) of PROMPT.format(question) + "<think>\n"
  thinking = <= THINK sampled tokens (temperature 0.6, top-p 0.95, top-k 20), stops at </think>
  suffix   = "\n\n" if the thinking ended by itself, else "\n</think>\n\n"
  answer   = greedy, <= CAP tokens
  outcome  = last \boxed{} of the answer; if there is none, append the nudge and write <= 16 tokens (repair).
Writes one JSON line per (question, seed) in the format collect_exits.py reads:
  panel, id, seed, prompt, reasoning, answer (token id lists), think_finish, answer_finish, route, correct, cost.
For a model without a thinking mode, pass --think 0 (the answer starts right after the prompt).
Usage: python generate_rows.py --model Qwen/Qwen3-1.7B --cohort ../data/cohort477.jsonl:mmlupro477 \
           --cohort ../data/cohort623.jsonl:tabmwp623 --seeds 103303 103307 103311 103313 --out rows.jsonl [--limit 5]"""
import argparse, json, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "grader"))
from voc_baseline.grading import grade_answer  # noqa: E402

PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
NUDGE = "\n\nFinal numerical answer: \\boxed{"


def brace_cut(s):
    depth = 1
    for j, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return j
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--cohort", action="append", required=True, help="path:panel")
    ap.add_argument("--seeds", type=int, nargs="+", default=[103303, 103307, 103311, 103313])
    ap.add_argument("--think", type=int, default=64); ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).cuda().eval()
    eos = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    think_end = tok.convert_tokens_to_ids("</think>") if "</think>" in tok.get_vocab() else None
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    done = set()
    if os.path.exists(a.out):
        done = {(r["panel"], r["id"], int(r["seed"])) for r in map(json.loads, open(a.out))}
    fo = open(a.out, "a")
    for spec in a.cohort:
        path, panel = spec.rsplit(":", 1)
        qs = [json.loads(l) for l in open(path)]
        if a.limit:
            qs = qs[:a.limit]
        for seed in a.seeds:
            for q in qs:
                if (panel, q["id"], seed) in done:
                    continue
                msgs = [{"role": "user", "content": PROMPT.format(question=q["question"])}]
                if a.think > 0:
                    prompt = list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True, return_dict=False)) + enc("<think>\n")
                    torch.manual_seed(seed)
                    with torch.inference_mode():
                        g = model.generate(input_ids=torch.tensor([prompt], device="cuda"), max_new_tokens=a.think, do_sample=True,
                                           temperature=0.6, top_p=0.95, top_k=20, pad_token_id=tok.eos_token_id,
                                           eos_token_id=eos + ([think_end] if think_end is not None else []))
                    reas = g[0, len(prompt):].tolist()
                    ended = bool(reas) and reas[-1] == think_end
                    ctx = prompt + reas + enc("\n\n" if ended else "\n</think>\n\n")
                    think_finish = "think_end" if ended else "length"
                else:
                    prompt = list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False))
                    reas, ctx, think_finish = [], prompt, "none"
                with torch.inference_mode():
                    g = model.generate(input_ids=torch.tensor([ctx], device="cuda"), max_new_tokens=a.cap, do_sample=False,
                                       eos_token_id=eos, pad_token_id=tok.eos_token_id)
                ans = g[0, len(ctx):].tolist()
                text = tok.decode(ans, skip_special_tokens=True)
                fin = "eos" if ans and ans[-1] in eos else "length"
                i = text.rfind("\\boxed{"); pred = None; extra = 0
                if i >= 0 and brace_cut(text[i + 7:]) is not None:
                    fin, route = "box", "stop"
                    pred = text[i + 7:i + 7 + brace_cut(text[i + 7:])].strip()
                else:  # repair: nudge and write a short boxed answer
                    route = "repair"; body = [t for t in ans if t not in eos]
                    with torch.inference_mode():
                        r = model.generate(input_ids=torch.tensor([ctx + body + enc(NUDGE)], device="cuda"), max_new_tokens=16,
                                           do_sample=False, eos_token_id=eos, pad_token_id=tok.eos_token_id)
                    rt = r[0, len(ctx) + len(body) + len(enc(NUDGE)):].tolist()
                    rs = tok.decode(rt, skip_special_tokens=True); j = brace_cut(rs)
                    pred = rs[:j].strip() if j is not None else None; extra = len(rt)
                ok = bool(pred) and grade_answer("\\boxed{" + pred + "}", q["answer"], q.get("grader", "numeric_v2")).correct
                rec = dict(panel=panel, id=q["id"], seed=seed, prompt=prompt, reasoning=reas, answer=ans, think_finish=think_finish,
                           answer_finish=fin, route=route, correct=ok, cost=len(reas) + len(ans) + extra, pred=pred)
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                print(json.dumps(dict(panel=panel, id=q["id"], seed=seed, ok=ok, cost=rec["cost"])), flush=True)


if __name__ == "__main__":
    main()
