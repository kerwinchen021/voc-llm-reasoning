"""v63 stochastic-reasoning samples on GPU (batched HF generate), with saved reasoning and reasoning-conditioned answer scores.

For a fixed hash-chosen subset of the dev cohorts (MMLU-Pro 477 + TabMWP 623): for every temperature T and k < K, one
sample = think (<= THINK tokens, closed with </think> if still open) + answer (<= ANSWER tokens, stopped once \\boxed{...}
closes), top-p 0.95, top-k 20. Then, per (question, T), every distinct boxed answer is scored under every sample's own
reasoning: log P(answer | prompt + think_i + closing + 'The final answer is $\\boxed{'). Resumable; one JSONL per T.
Usage: python sample_job.py MODEL_DIR OUT_DIR [--n 400 --K 8 --temps 0.3 0.6 1.0 --batch 64] [--smoke]"""
import argparse, hashlib, json, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
INDUCE = "The final answer is $\\boxed{"
BOX = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


CLOSING = None


class StopOnBox(StoppingCriteria):
    """Stop a row once its answer contains a closed \\boxed{...}; only rows whose newest token contains '}' are decoded."""
    def __init__(self, tok, start):
        global CLOSING
        self.tok, self.start = tok, start
        if CLOSING is None:
            v = tok.get_vocab(); CLOSING = torch.zeros(max(v.values()) + 1, dtype=torch.bool)
            for t, i in v.items():
                if "}" in tok.convert_tokens_to_string([t]): CLOSING[i] = True
        self.closing = CLOSING
        self.done = None
    def __call__(self, ids, scores, **kw):
        if self.done is None or len(self.done) != ids.shape[0]:
            self.done = torch.zeros(ids.shape[0], dtype=torch.bool)
        last = ids[:, -1].cpu()
        for r in torch.nonzero(self.closing.to(last.device)[last] & ~self.done).flatten().tolist():
            if BOX.search(self.tok.decode(ids[r, self.start:], skip_special_tokens=True)): self.done[r] = True
        return self.done.to(ids.device)


def gen(model, tok, texts, max_new, T, seed, stop_box=False, eos=None):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    torch.manual_seed(seed)
    kw = dict(max_new_tokens=max_new, do_sample=True, temperature=T, top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id,
              return_dict_in_generate=True, output_scores=stop_box)
    if eos is not None: kw["eos_token_id"] = eos
    if stop_box: kw["stopping_criteria"] = StoppingCriteriaList([StopOnBox(tok, enc.input_ids.shape[1])])
    with torch.inference_mode():
        out = model.generate(**enc, **kw)
    new = out.sequences[:, enc.input_ids.shape[1]:]
    lps = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True) if stop_box else None
    return new, lps


def count(row, stops):
    n = 0
    for t in row.tolist():
        n += 1
        if t in stops: break
    return n


def run_batch(model, tok, a, T, batch, think_end, eos_ids):
    out = []
    base = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=q["question"])}], add_generation_prompt=True,
                                    enable_thinking=True, tokenize=False) for q, _ in batch]
    seed = int(hashlib.sha256(f"{T}/{batch[0][0]['id']}/{batch[0][1]}".encode()).hexdigest(), 16) % 2**31
    th, _ = gen(model, tok, base, a.think, T, seed, eos=[think_end] + eos_ids)
    thinks, closed, n1 = [], [], []
    for row in th:
        n = count(row, [think_end] + eos_ids); ids = row[:n].tolist()
        closed.append(think_end in ids); n1.append(n); thinks.append(tok.decode([t for t in ids if t not in eos_ids], skip_special_tokens=False))
    p2 = [b + t + ("\n\n" if c else "\n</think>\n\n") for b, t, c in zip(base, thinks, closed)]
    an, lps = gen(model, tok, p2, a.answer, T, seed + 1, stop_box=True)
    texts = [tok.decode(row[:count(row, eos_ids)], skip_special_tokens=True) for row in an]
    need = [i for i, t in enumerate(texts) if not BOX.search(t)]
    forced = {}
    if need:
        fi = [p2[i] + texts[i] + "\n\nThe final answer is $\\boxed{" for i in need]
        fe = tok(fi, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            fg = model.generate(**fe, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, row in zip(need, fg[:, fe.input_ids.shape[1]:]):
            s2 = tok.decode(row, skip_special_tokens=True); depth, cut = 1, None
            for j, ch in enumerate(s2):
                depth += (ch == "{") - (ch == "}")
                if depth == 0: cut = j; break
            forced[i] = (s2[:cut].strip() if cut is not None else None,
                         len(tok((s2[:cut + 1] if cut is not None else s2), add_special_tokens=False).input_ids) + 12)
    for i, ((q, k), row) in enumerate(zip(batch, an)):
        n = count(row, eos_ids); text = texts[i]; m = BOX.search(text)
        if m:  # cut after the first closed box
            text = text[:m.end()]; n = min(n, len(tok(text, add_special_tokens=False).input_ids))
        lp = lps[i, :n].float().tolist()
        out.append((json.dumps(dict(id=q["id"], k=k, T=T, think=thinks[i], closed=closed[i], answer_text=text,
                                boxed=m.group(1).strip() if m else None, think_tokens=n1[i], answer_tokens=n,
                                forced=forced.get(i, (None, 0))[0], forced_tokens=forced.get(i, (None, 0))[1],
                                answer_lp_mean=sum(lp) / max(1, len(lp)))) + "\n", n1[i] + n + forced.get(i, (None, 0))[1]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--temps", type=float, nargs="+", default=[0.3, 0.6, 1.0]); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--think", type=int, default=256); ap.add_argument("--answer", type=int, default=256); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); a.max_batch = a.batch
    if a.smoke: a.n, a.K, a.temps, a.think, a.answer, a.batch = 3, 2, a.temps[:1], 32, 48, 8
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    think_end = tok.convert_tokens_to_ids("</think>"); eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    qs = [json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()]
    qs = sorted(qs, key=lambda q: hashlib.sha256(("v63-sample/" + q["id"]).encode()).hexdigest())[:a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(model=str(a.model), n=a.n, K=a.K, temps=a.temps, think=a.think, answer=a.answer, ids=[q["id"] for q in qs],
                device=torch.cuda.get_device_name(0)); (a.out / "meta.json").write_text(json.dumps(meta))
    t0 = time.time(); ntok = 0
    for T in a.temps:
        f = a.out / f"samples_T{T}.jsonl"
        done = {(d["id"], d["k"]) for d in map(json.loads, f.open())} if f.exists() else set()
        items = [(q, k) for q in qs for k in range(a.K) if (q["id"], k) not in done]
        w = f.open("a")
        b0, clean = 0, 0
        while b0 < len(items):
            batch = items[b0:b0 + a.batch]
            try:
                done_batch = run_batch(model, tok, a, T, batch, think_end, eos_ids)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); a.batch = max(4, a.batch // 2); clean = 0; print(json.dumps(dict(oom=True, batch=a.batch)), flush=True)
                time.sleep(20); continue
            for line, n in done_batch: w.write(line); ntok += n
            w.flush(); b0 += len(batch); clean += 1
            if clean >= 10 and a.batch < a.max_batch: a.batch = min(a.max_batch, a.batch * 2); clean = 0
            print(json.dumps(dict(T=T, done=b0, total=len(items), batch=a.batch, s=round(time.time() - t0), tok_s=round(ntok / (time.time() - t0)))), flush=True)
        w.close()
        # reasoning-conditioned cross scores
        S = {}
        for d in map(json.loads, f.open()): S.setdefault(d["id"], []).append(d)
        cf = a.out / f"cross_T{T}.jsonl"; cdone = {json.loads(l)["id"] for l in cf.open()} if cf.exists() else set(); cw = cf.open("a")
        for q in qs:
            if q["id"] in cdone or q["id"] not in S: continue
            ss = sorted(S[q["id"]], key=lambda s: s["k"]); cands = sorted({s["boxed"] for s in ss if s["boxed"]})
            base = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=q["question"])}], add_generation_prompt=True,
                                           enable_thinking=True, tokenize=False)
            jobs = []
            for s in ss:
                pre = tok(base + s["think"] + ("\n\n" if s["closed"] else "\n</think>\n\n") + INDUCE, add_special_tokens=False).input_ids
                for c in cands: jobs.append((s["k"], c, pre, tok(c + "}$", add_special_tokens=False).input_ids))
            res = {}
            j0, cb = 0, 32
            while j0 < len(jobs):
                J = jobs[j0:j0 + cb]
                seqs = [x[2] + x[3] for x in J]; L = max(map(len, seqs))
                ids = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in seqs], device=model.device)
                att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device=model.device)
                try:
                    with torch.inference_mode():
                        lg = model(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0)).logits.float().log_softmax(-1)
                except torch.OutOfMemoryError:
                    del ids, att; torch.cuda.empty_cache(); cb = max(1, cb // 2); time.sleep(10); continue
                for r, (k, c, pre, cid) in enumerate(J):
                    st = L - len(cid)
                    tgt = ids[r, st:]; lp = lg[r, st - 1:L - 1].gather(1, tgt[:, None])[:, 0]
                    res.setdefault(str(k), {})[c] = dict(sum=float(lp.sum()), mean=float(lp.mean()), n=int(len(tgt)))
                del lg; j0 += len(J)
            cw.write(json.dumps(dict(id=q["id"], cands=cands, scores=res)) + "\n"); cw.flush()
        cw.close(); print(json.dumps(dict(T=T, cross="done", s=round(time.time() - t0))), flush=True)
    (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
