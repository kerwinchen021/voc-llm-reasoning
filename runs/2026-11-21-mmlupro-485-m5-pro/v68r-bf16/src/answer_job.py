"""v68r (12-02): same as v68 but in the model dtype v60 itself used (bfloat16; v68 used float16).
v68 per-token exit INSIDE the answer: for every v60 (prefix 64, answer cap 512) row of the leaderboard development set
(MMLU-Pro 477 + TabMWP 623, seeds 103303/103307/103311/103313; the exact token ids v60 generated on the RTX 5090), the
answer the model would give if it stopped writing after EVERY answer token, plus the free per-token state used to decide.
For each row:
  * one teacher-forced forward pass over prompt + v60 reasoning + v60 finalization suffix + v60 answer tokens:
    residual vectors at layers L/2, 3L/4 after every answer position (state used to decide whether to exit after t answer
    tokens, t = 0..n-1; projected to 64 dims per layer by a label-free PCA fitted on the first rows), log-prob and entropy of
    every answer token;
  * for every t = 0..n-1: append v60's own repair nudge '\\n\\nFinal numerical answer: \\boxed{' after the first t answer
    tokens and greedily decode <= 16 tokens to the matching brace; store the answer, its length and mean token log-prob.
Rows are processed seeds 103303/103307 first (phase A), then 103311/103313. Output OUT/shard_XXX.{jsonl,npy}, OUT/pca.pt, DONE.
Usage: python answer_job.py MODEL_DIR ROWS_JSONL OUT_DIR [--sub 128] [--smoke]"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

NUDGE = "\n\nFinal numerical answer: \\boxed{"
SHARD = 100
PCA_ROWS = 300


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


def as_ids(x):
    return json.loads(x) if isinstance(x, str) else list(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("rows", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--sub", type=int, default=128); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).cuda().eval()
    nl = model.config.num_hidden_layers; layers = (nl // 2, (3 * nl) // 4)
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    v = tok.get_vocab(); closing = torch.zeros(max(v.values()) + 1, dtype=torch.bool)
    for t, i in v.items():
        if "}" in tok.convert_tokens_to_string([t]): closing[i] = True
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2, ids_nudge = enc("\n</think>\n\n"), enc("\n\n"), enc(NUDGE)
    rows = [json.loads(l) for l in a.rows.open()]
    phase = {103303: 0, 103307: 0, 103311: 1, 103313: 1}
    rows.sort(key=lambda r: (phase.get(r["seed"], 2), r["seed"], r["panel"], r["id"]))
    if a.smoke: rows = rows[:3]
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(rows=len(rows), layers=layers)), flush=True)
    pca_path = a.out / "pca.pt"; pca = torch.load(pca_path) if pca_path.exists() else None
    buf, t0 = [], time.time()
    shards = [rows[i:i + SHARD] for i in range(0, len(rows), SHARD)]
    pending = []  # (shard index, recs, raw states) waiting for the PCA

    def project(H):
        return torch.stack([((H[:, li].float() - pca["mu"][li]) @ pca["V"][li]) for li in range(H.shape[1])], 1).half()

    def flush(si, recs, states):
        S = torch.cat([project(H) for H in states]) if states else torch.zeros(0, len(layers), 64)
        np.save(a.out / f"shard_{si:03d}.npy", S.numpy())
        (a.out / f"shard_{si:03d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))

    done_rows = 0
    for si, shard in enumerate(shards):
        if (a.out / f"shard_{si:03d}.jsonl").exists() and pca is not None:
            done_rows += len(shard); print(json.dumps(dict(row=done_rows, total=len(rows), skip=True)), flush=True); continue
        recs, states, h0 = [], [], 0
        for r in shard:
            base, reas, ans = as_ids(r["prompt"]), as_ids(r["reasoning"]), as_ids(r["answer"])
            while ans and ans[-1] in eos_ids: ans = ans[:-1]
            suffix = ids_nl2 if r["think_finish"] == "think_end" else ids_close
            ctx = base + reas + suffix; n = len(ans)
            if a.smoke: n = min(n, 30)
            seq = ctx + ans[:n]; s0 = len(ctx)
            with torch.inference_mode():
                o = model(input_ids=torch.tensor([seq], device="cuda"), output_hidden_states=True)
                H = torch.stack([o.hidden_states[l][0, s0 - 1:s0 - 1 + n] for l in layers], 1).half().cpu()  # row t = after t answer tokens
                lp = o.logits[0, s0 - 1:s0 - 1 + n].float().log_softmax(-1)
                tl = lp.gather(1, torch.tensor(ans[:n], device="cuda")[:, None])[:, 0]
                ent = -(lp.exp() * lp).sum(-1)
                tl, ent = tl.cpu().tolist(), ent.cpu().tolist()
                del o, lp
            pre = [ctx + ans[:t] + ids_nudge for t in range(n)]
            fa, fn, flp = [None] * n, [0] * n, [None] * n
            i, sub = 0, a.sub
            while i < n:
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
                    gi = new[rr].tolist(); m = 0
                    for tkn in gi:
                        if tkn in eos_ids or tkn == tok.pad_token_id: break
                        m += 1
                    text = tok.decode(gi[:m], skip_special_tokens=True); j = brace_cut(text)
                    if j is not None:
                        k = m
                        while k > 1 and brace_cut(tok.decode(gi[:k - 1], skip_special_tokens=True)) is not None: k -= 1
                        m = k; fa[i + rr] = text[:j].strip()
                    fn[i + rr] = m; flp[i + rr] = float(sc[rr, :max(1, m)].mean())
                del g; i += len(part)
            states.append(H)
            recs.append(dict(panel=r["panel"], id=r["id"], seed=r["seed"], n=n, n_full=len(ans), prefix=len(reas), think_finish=r["think_finish"],
                             answer_finish=r["answer_finish"], route=r["route"], v60_correct=r["correct"], v60_cost=r["cost"], h0=h0,
                             ans=fa, an=fn, alp=flp, lp=tl, ent=ent))
            h0 += n; done_rows += 1
            print(json.dumps(dict(row=done_rows, total=len(rows), n=n, s=round(time.time() - t0))), flush=True)
        if pca is None:
            pending.append((si, recs, states)); buf += states
            if len(pending) * SHARD >= PCA_ROWS or si == len(shards) - 1:
                S = torch.cat(buf).float(); mus, Vs = [], []
                for li in range(S.shape[1]):
                    X = S[:, li]; idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:60000]
                    mu = X[idx].mean(0); _, _, V = torch.pca_lowrank((X[idx] - mu).cuda(), q=64, center=False)
                    mus.append(mu); Vs.append(V.cpu())
                pca = dict(mu=mus, V=Vs, layers=layers); torch.save(pca, pca_path)
                for psi, precs, pst in pending: flush(psi, precs, pst)
                pending, buf = [], []
        else:
            flush(si, recs, states)
    (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
