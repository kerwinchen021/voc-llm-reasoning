"""v66 per-token decisions: for a subset of finished v65 traces (Qwen3-0.6B), the answer the model would give if it stopped
thinking after EVERY token, plus the free per-token state used to decide.
For each trace (question in the first NQ of the v65 order; k=0 at T=0.3 and k=1 at T=0.6):
  * one forward pass over prompt + thinking: residual vectors at layers L/2, 3L/4 after every thinking token (projected to
    64 dims per layer by a label-free PCA fitted on all collected states), token log-prob and entropy of every thinking token;
  * for every t = 1..n: close the thinking after t tokens, write 'The final answer is $\\boxed{' and greedily decode <= 16
    tokens to the matching brace; store the answer, its length and its mean token log-prob.
Thinking ids are re-tokenized from the stored v65 text. Output OUT/traces.jsonl, OUT/states.npy (float16, (rows, 2, 64)).
Usage: python token_job.py MODEL_DIR V65_06B_OUT OUT_DIR [--nq 200] [--smoke]"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
INDUCE = "The final answer is $\\boxed{"


def brace_cut(s):
    depth = 1
    for j, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0: return j
    return None


class StopOnBrace(StoppingCriteria):
    def __init__(self, tok, start, closing):
        self.tok, self.start, self.closing, self.done = tok, start, closing, None
    def __call__(self, ids, scores, **kw):
        if self.done is None or len(self.done) != ids.shape[0]: self.done = torch.zeros(ids.shape[0], dtype=torch.bool)
        last = ids[:, -1].cpu()
        for r in torch.nonzero(self.closing[last] & ~self.done).flatten().tolist():
            if brace_cut(self.tok.decode(ids[r, self.start:], skip_special_tokens=True)) is not None: self.done[r] = True
        return self.done.to(ids.device)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--nq", type=int, default=200); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--sub", type=int, default=96); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    nl = model.config.num_hidden_layers; layers = (nl // 2, (3 * nl) // 4)
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    v = tok.get_vocab(); closing = torch.zeros(max(v.values()) + 1, dtype=torch.bool)
    for t, i in v.items():
        if "}" in tok.convert_tokens_to_string([t]): closing[i] = True
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2, ids_induce = enc("\n</think>\n\n"), enc("\n\n"), enc(INDUCE)
    Q = {json.loads(l)["id"]: json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()}
    meta = json.loads((a.src / "meta.json").read_text()); order = meta["ids"]
    nq = 2 if a.smoke else a.nq; keep = set(order[a.skip:a.skip + nq])
    rows = []
    for f in sorted((a.src / "batches").glob("T*.jsonl")):
        for l in f.open():
            r = json.loads(l)
            if r["id"] in keep and r["k"] in (0, 1): rows.append(r)
    rows.sort(key=lambda r: (order.index(r["id"]), r["k"]))
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(traces=len(rows), layers=layers)), flush=True)
    states, recs, t0 = [], [], time.time()
    for ti, r in enumerate(rows):
        base = enc(tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=Q[r["id"]]["question"])}],
                                           add_generation_prompt=True, enable_thinking=True, tokenize=False))
        th = enc(r["think"]); closed = bool(th) and th[-1] == tok.convert_tokens_to_ids("</think>")
        nc = len(th) - 1 if closed else len(th)
        if a.smoke: nc = min(nc, 40); closed = False
        # free per-token state
        seq = base + th[:nc]
        with torch.inference_mode():
            o = model(input_ids=torch.tensor([seq], device="cuda"), output_hidden_states=True)
            s0 = len(base)
            H = torch.stack([o.hidden_states[l][0, s0:s0 + nc] for l in layers], 1).half().cpu()  # state after token t = row t-1
            lp = o.logits[0, s0 - 1:s0 + nc - 1].float().log_softmax(-1)
            tl = lp.gather(1, torch.tensor(th[:nc], device="cuda")[:, None])[:, 0]
            ent = -(lp.exp() * lp).sum(-1)
            tl, ent = tl.cpu().tolist(), ent.cpu().tolist()
            del o, lp
        # forced answers after every token
        pre = [base + th[:t] + (ids_nl2 if (closed and t == nc) else ids_close) + ids_induce for t in range(1, nc + 1)]
        if closed: pre[-1] = base + th + ids_nl2 + ids_induce
        ans, an, alp = [None] * nc, [0] * nc, [None] * nc
        i, sub = 0, a.sub
        while i < nc:
            part = pre[i:i + sub]; L = max(map(len, part))
            ids = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in part], device="cuda")
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in part], device="cuda")
            try:
                with torch.inference_mode():
                    g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id,
                                       eos_token_id=eos_ids, return_dict_in_generate=True, output_scores=True,
                                       stopping_criteria=StoppingCriteriaList([StopOnBrace(tok, L, closing)]))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); sub = max(8, sub // 2); continue
            new = g.sequences[:, L:]
            sc = torch.stack([s.float().log_softmax(-1).gather(1, new[:, j:j + 1])[:, 0] for j, s in enumerate(g.scores)], 1).cpu()
            for rr in range(len(part)):
                gi = new[rr].tolist(); n = 0
                for tkn in gi:
                    if tkn in eos_ids or tkn == tok.pad_token_id: break
                    n += 1
                text = tok.decode(gi[:n], skip_special_tokens=True); j = brace_cut(text)
                if j is not None:
                    m = n
                    while m > 1 and brace_cut(tok.decode(gi[:m - 1], skip_special_tokens=True)) is not None: m -= 1
                    n = m; ans[i + rr] = text[:j].strip()
                an[i + rr] = n; alp[i + rr] = float(sc[rr, :max(1, n)].mean())
            del g; i += len(part)
        states.append(H)
        recs.append(dict(id=r["id"], k=r["k"], T=r["T"], nc=nc, closed=closed, h0=sum(len(x) for x in states[:-1]), ans=ans, an=an, alp=alp,
                         lp=tl, ent=ent))
        print(json.dumps(dict(trace=ti + 1, total=len(rows), nc=nc, s=round(time.time() - t0))), flush=True)
    S = torch.cat(states).float()  # (N, 2, d)
    P = []
    for li in range(S.shape[1]):
        X = S[:, li]; idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:60000]
        mu = X[idx].mean(0); _, _, V = torch.pca_lowrank((X[idx] - mu).cuda(), q=64, center=False)
        P.append(((X - mu).cuda() @ V).cpu())
    np.save(a.out / "states.npy", torch.stack(P, 1).half().numpy())
    (a.out / "traces.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
