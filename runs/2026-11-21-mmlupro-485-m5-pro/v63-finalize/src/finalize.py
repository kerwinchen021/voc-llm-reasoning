"""v63 finalize: 33% of v63 samples (0.6B, think<=256) exhaust the 256-token answer budget without writing \\boxed{}.
For every finished samples_T*.jsonl in the given stage dirs, append a forced short answer to such samples:
prompt + think + closing + answer_text + '\\n\\nThe final answer is $\\boxed{' -> greedy <= 24 tokens, cut at the closing brace.
Writes forced_T*.jsonl (id, k, forced, forced_tokens); the original files are untouched. Resumable; OOM-adaptive batch.
Usage: python finalize.py MODEL_DIR STAGE_DIR [STAGE_DIR ...]"""
import json, re, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
INDUCE = "\n\nThe final answer is $\\boxed{"


def main():
    model_dir, stages = Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]]
    tok = AutoTokenizer.from_pretrained(model_dir); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16).cuda().eval()
    Q = {json.loads(l)["id"]: json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()}
    for st in stages:
        meta = json.loads((st / "meta.json").read_text())
        for f in sorted(st.glob("samples_T*.jsonl")):
            T = f.name[len("samples_T"):-len(".jsonl")]
            rows = [json.loads(l) for l in f.open()]
            if len(rows) < meta["n"] * meta["K"]: continue          # temperature still being sampled
            out = st / f"forced_T{T}.jsonl"
            done = {(d["id"], d["k"]) for d in map(json.loads, out.open())} if out.exists() else set()
            todo = [r for r in rows if r["boxed"] is None and (r["id"], r["k"]) not in done]
            w = out.open("a"); b, i, t0 = 32, 0, time.time()
            while i < len(todo):
                B = todo[i:i + b]
                texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=Q[r["id"]]["question"])}],
                                                 add_generation_prompt=True, enable_thinking=True, tokenize=False)
                         + r["think"] + ("\n\n" if r["closed"] else "\n</think>\n\n") + r["answer_text"] + INDUCE for r in B]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                try:
                    with torch.inference_mode():
                        g = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
                except torch.OutOfMemoryError:
                    del enc; torch.cuda.empty_cache(); b = max(1, b // 2); time.sleep(10); continue
                for r, row in zip(B, g[:, enc.input_ids.shape[1]:]):
                    s = tok.decode(row, skip_special_tokens=True); depth, cut = 1, None
                    for j, ch in enumerate(s):
                        depth += (ch == "{") - (ch == "}")
                        if depth == 0: cut = j; break
                    ans = s[:cut].strip() if cut is not None else None
                    n = len(tok(s[:cut + 1] if cut is not None else s, add_special_tokens=False).input_ids) + len(tok(INDUCE, add_special_tokens=False).input_ids)
                    w.write(json.dumps(dict(id=r["id"], k=r["k"], forced=ans, forced_tokens=n)) + "\n")
                w.flush(); i += len(B)
                print(json.dumps(dict(stage=st.name, T=T, done=i, total=len(todo), batch=b, s=round(time.time() - t0))), flush=True)
            w.close()
    print("done")


if __name__ == "__main__":
    main()
