"""v65 anytime reasoning: one thinking trace per (question, k), checked every EVERY tokens, so a controller can be simulated
offline with incremental token costs (stop now / keep thinking on the same trace / start a new trace / check again).

Per question: trace k=0 at T=0.3, traces k=1..K-1 at T=0.6 (the sample-count-dependent temperature of Law 2); top-p 0.95,
top-k 20, thinking <= THINK tokens (stops at </think>).
  checks   : at every multiple of EVERY below the end of thinking, and at the end itself, close the thinking and greedily
             write a short answer after 'The final answer is $\\boxed{' (<= 24 tokens, cut at the matching brace). Stored:
             answer, its tokens, token log-prob mean/min (for confidence baselines), and the residual vectors at layers
             L/2 and 3L/4 at the answer's last token (for the hidden-state value probe).
  writeups : at thinking caps WRITEUP (and at the end of thinking if earlier) close the thinking and sample a full answer
             (<= ANSWER tokens, stop at a closed \\boxed{}) at the trace's T, exactly as in v63, with a <= 24-token forced
             short answer when no box appears; residual vectors at the end of the answer, as in v64.
Output: OUT/batches/<tag>.jsonl (one row per trace) + <tag>_check.npy / <tag>_wu.npy (float16, rows referenced by "h").
Resumable per batch (the .jsonl is written last). Usage:
  python anytime_job.py MODEL_DIR OUT_DIR [--n 1100 --K 6 --think 512 --every 32 --writeup 128 256 512 --answer 256
                                           --batch 48 --sub 96] [--smoke]"""
import argparse, hashlib, json, math, re, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
INDUCE = "The final answer is $\\boxed{"
BOX = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
CLOSING = None


def closing_mask(tok):
    global CLOSING
    if CLOSING is None:
        v = tok.get_vocab(); CLOSING = torch.zeros(max(v.values()) + 1, dtype=torch.bool)
        for t, i in v.items():
            if "}" in tok.convert_tokens_to_string([t]): CLOSING[i] = True
    return CLOSING


class StopOnBox(StoppingCriteria):
    """Row done once its new text contains a closed \\boxed{...} (only rows whose newest token contains '}' are decoded)."""
    def __init__(self, tok, start):
        self.tok, self.start, self.closing, self.done = tok, start, closing_mask(tok), None
    def __call__(self, ids, scores, **kw):
        if self.done is None or len(self.done) != ids.shape[0]: self.done = torch.zeros(ids.shape[0], dtype=torch.bool)
        last = ids[:, -1].cpu()
        for r in torch.nonzero(self.closing[last] & ~self.done).flatten().tolist():
            if BOX.search(self.tok.decode(ids[r, self.start:], skip_special_tokens=True)): self.done[r] = True
        return self.done.to(ids.device)


class StopOnBrace(StoppingCriteria):
    """Row done once the brace opened by INDUCE is closed."""
    def __init__(self, tok, start):
        self.tok, self.start, self.closing, self.done = tok, start, closing_mask(tok), None
    def __call__(self, ids, scores, **kw):
        if self.done is None or len(self.done) != ids.shape[0]: self.done = torch.zeros(ids.shape[0], dtype=torch.bool)
        last = ids[:, -1].cpu()
        for r in torch.nonzero(self.closing[last] & ~self.done).flatten().tolist():
            if brace_cut(self.tok.decode(ids[r, self.start:], skip_special_tokens=True)) is not None: self.done[r] = True
        return self.done.to(ids.device)


def brace_cut(s):
    depth = 1
    for j, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0: return j
    return None


def pad(lists, pad_id):
    L = max(map(len, lists))
    ids = torch.tensor([[pad_id] * (L - len(x)) + x for x in lists], device="cuda")
    att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in lists], device="cuda")
    return ids, att


def generate(model, tok, lists, max_new, T, seed, eos, stop=None):
    ids, att = pad(lists, tok.pad_token_id)
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=eos)
    if T is None: kw.update(do_sample=False)
    else:
        torch.manual_seed(seed); kw.update(do_sample=True, temperature=T, top_p=0.95, top_k=20)
    if stop is not None: kw["stopping_criteria"] = StoppingCriteriaList([stop(tok, ids.shape[1])])
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=att, **kw)
    return [row.tolist() for row in out[:, ids.shape[1]:]]


def chunked(fn, items, size, *a):
    """Apply fn to items in chunks of `size`, halving the chunk on CUDA OOM. Returns the concatenated results."""
    out, i = [], 0
    while i < len(items):
        part = items[i:i + size]
        try:
            res = fn(part, *a)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); size = max(1, size // 2); print(json.dumps(dict(oom=True, size=size)), flush=True)
            time.sleep(5); continue
        out.extend(res); i += len(part)
    return out


def strip_eos(ids, eos_ids):
    n = 0
    for t in ids:
        if t in eos_ids: break
        n += 1
    return ids[:n]


def cut_to_text_end(tok, ids, end):
    """Smallest prefix of ids whose decoded text reaches character `end`."""
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid], skip_special_tokens=True)) >= end: hi = mid
        else: lo = mid + 1
    return ids[:lo]


def short_answers(model, tok, prefixes, eos_ids, sub):
    """Greedy <= 24-token answers after prefixes ending with INDUCE. Returns [(ids_cut, text or None)]."""
    def fn(part):
        gen = generate(model, tok, part, 24, None, 0, eos_ids, StopOnBrace)
        res = []
        for g in gen:
            g = strip_eos(g, eos_ids); s = tok.decode(g, skip_special_tokens=True); j = brace_cut(s)
            if j is None: res.append((g, None)); continue
            res.append((cut_to_text_end(tok, g, j + 1) if g else g, s[:j].strip()))
        return res
    return chunked(fn, prefixes, sub)


def states(model, seqs, n_ans, layers, sub):
    """Residual vectors at the last token (layers) and, when n_ans is given, mean/min log-prob of the last n_ans tokens."""
    def fn(part):
        lists = [p[0] for p in part]; ns = [p[1] for p in part]
        ids, att = pad(lists, 0)
        keep = (max(ns) + 1) if ns[0] is not None else 1
        with torch.inference_mode():
            o = model(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0),
                      output_hidden_states=True, logits_to_keep=keep)
        H = torch.stack([o.hidden_states[l][:, -1] for l in layers], 1).float().cpu().numpy().astype(np.float16)
        res = []
        if ns[0] is not None:
            lp = o.logits.float().log_softmax(-1)  # (B, keep, V): position j predicts token at L-keep+j+1
            for r, n in enumerate(ns):
                if n == 0: res.append((H[r], None, None)); continue
                tgt = ids[r, ids.shape[1] - n:]
                v = lp[r, keep - n - 1:keep - 1].gather(1, tgt[:, None])[:, 0]
                res.append((H[r], float(v.mean()), float(v.min())))
            del lp
        else:
            res = [(H[r], None, None) for r in range(len(lists))]
        del o
        return res
    return chunked(fn, list(zip(seqs, n_ans)), sub)


def run_batch(model, tok, a, T, batch, ids_close, ids_nl2, ids_induce, ids_forced, think_end, eos_ids, layers):
    base = [tok(tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=q["question"])}],
                                        add_generation_prompt=True, enable_thinking=True, tokenize=False),
                add_special_tokens=False).input_ids for q, _ in batch]
    seed = int(hashlib.sha256(f"v65/{T}/{batch[0][0]['id']}/{batch[0][1]}".encode()).hexdigest(), 16) % 2**31
    gens = chunked(lambda part: generate(model, tok, part, a.think, T, seed, [think_end] + eos_ids), base, len(base))
    traces = []
    for b, g in zip(base, gens):
        n, closed = 0, False
        for t in g:
            n += 1
            if t == think_end: closed = True; break
            if t in eos_ids: n -= 1; break
        th = g[:n]; nc = n - 1 if closed else n
        traces.append(dict(base=b, th=th, nc=nc, closed=closed))
    # checks
    cps, cin = [], []
    for i, tr in enumerate(traces):
        pts = sorted(set([c for c in range(a.every, tr["nc"], a.every)] + [tr["nc"]]))
        for c in pts:
            end = c == tr["nc"]
            if end and tr["closed"]: pre = tr["base"] + tr["th"] + ids_nl2
            else: pre = tr["base"] + tr["th"][:c] + ids_close
            cps.append((i, c, end)); cin.append(pre + ids_induce)
    sa = short_answers(model, tok, cin, eos_ids, a.sub)
    cst = states(model, [p + g for p, (g, _) in zip(cin, sa)], [len(g) for g, _ in sa], layers, a.hsub)
    # writeups
    wps, win = [], []
    for i, tr in enumerate(traces):
        effs = sorted(set(min(w, tr["nc"]) for w in a.writeup))
        for e in effs:
            if e == tr["nc"] and tr["closed"]: pre = tr["base"] + tr["th"] + ids_nl2
            else: pre = tr["base"] + tr["th"][:e] + ids_close
            wps.append((i, e)); win.append(pre)
    def wfn(part):
        return generate(model, tok, part, a.answer, T, seed + 1, eos_ids, StopOnBox)
    wg = chunked(wfn, win, a.wsub)
    wres, need = [], []
    for j, (pre, g) in enumerate(zip(win, wg)):
        g = strip_eos(g, eos_ids); s = tok.decode(g, skip_special_tokens=True); m = BOX.search(s)
        if m: g = cut_to_text_end(tok, g, m.end()); wres.append(dict(ids=g, text=s[:m.end()], boxed=m.group(1).strip(), forced=None, fids=[]))
        else: wres.append(dict(ids=g, text=s, boxed=None, forced=None, fids=[])); need.append(j)
    if need:
        fa = short_answers(model, tok, [win[j] + wres[j]["ids"] + ids_forced for j in need], eos_ids, a.sub)
        for j, (fg, ft) in zip(need, fa):
            wres[j]["forced"], wres[j]["fids"] = ft, ids_forced + fg
    wst = states(model, [pre + r["ids"] + r["fids"] for pre, r in zip(win, wres)], [None] * len(win), layers, a.hsub)
    # rows
    CH = np.stack([h for h, _, _ in cst]) if cst else np.zeros((0, 2, model.config.hidden_size), np.float16)
    WU = np.stack([h for h, _, _ in wst]) if wst else np.zeros((0, 2, model.config.hidden_size), np.float16)
    rows = [dict(id=q["id"], k=k, T=T, think_tokens=len(traces[i]["th"]), think_content=traces[i]["nc"],
                 closed=traces[i]["closed"], think=tok.decode(traces[i]["th"], skip_special_tokens=False), checks=[], writeups=[])
            for i, (q, k) in enumerate(batch)]
    for h, ((i, c, end), (g, txt), (_, lpm, lpn)) in enumerate(zip(cps, sa, cst)):
        rows[i]["checks"].append(dict(c=c, end=end, ans=txt, n=len(g), lp_mean=lpm, lp_min=lpn, h=h))
    for h, ((i, e), r) in enumerate(zip(wps, wres)):
        rows[i]["writeups"].append(dict(eff=e, caps=[w for w in a.writeup if min(w, traces[i]["nc"]) == e], text=r["text"],
                                        boxed=r["boxed"], n=len(r["ids"]), forced=r["forced"], forced_n=len(r["fids"]), h=h))
    return rows, CH, WU, sum(len(t["th"]) for t in traces) + sum(len(g) for g, _ in sa) + sum(len(r["ids"]) + len(r["fids"]) for r in wres)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=1100); ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--think", type=int, default=512); ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--writeup", type=int, nargs="+", default=[128, 256, 512]); ap.add_argument("--answer", type=int, default=256)
    ap.add_argument("--batch", type=int, default=48); ap.add_argument("--sub", type=int, default=96)
    ap.add_argument("--wsub", type=int, default=72); ap.add_argument("--hsub", type=int, default=24); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: a.n, a.K, a.think, a.every, a.writeup, a.answer, a.batch, a.sub, a.wsub, a.hsub = 4, 2, 64, 32, [32, 64], 48, 4, 8, 8, 4
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    nl = model.config.num_hidden_layers; layers = (nl // 2, (3 * nl) // 4)
    think_end = tok.convert_tokens_to_ids("</think>")
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2, ids_induce, ids_forced = enc("\n</think>\n\n"), enc("\n\n"), enc(INDUCE), enc("\n\n" + INDUCE)
    qs = [json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()]
    qs = sorted(qs, key=lambda q: hashlib.sha256(("v63-sample/" + q["id"]).encode()).hexdigest())[:a.n]
    bd = a.out / "batches"; bd.mkdir(parents=True, exist_ok=True)
    groups = [(0.3, [(q, 0) for q in qs])] + [(0.6, [(q, k) for k in range(1, a.K) for q in qs])]
    total = sum(math.ceil(len(it) / a.batch) for _, it in groups)
    meta = dict(model=str(a.model), n=a.n, K=a.K, think=a.think, every=a.every, writeup=a.writeup, answer=a.answer, batch=a.batch,
                layers=layers, close_tokens=len(ids_close), nl2_tokens=len(ids_nl2), induce_tokens=len(ids_induce),
                forced_prefix_tokens=len(ids_forced), batches=total, ids=[q["id"] for q in qs], device=torch.cuda.get_device_name(0))
    (a.out / "meta.json").write_text(json.dumps(meta))
    t0, ntok, done = time.time(), 0, 0
    for T, items in groups:
        for b0 in range(0, len(items), a.batch):
            tag = f"T{T}_{b0 // a.batch:05d}"
            if (bd / f"{tag}.jsonl").exists(): done += 1; continue
            rows, CH, WU, n = run_batch(model, tok, a, T, items[b0:b0 + a.batch], ids_close, ids_nl2, ids_induce, ids_forced,
                                        think_end, eos_ids, layers)
            np.save(bd / f"{tag}_check.npy", CH); np.save(bd / f"{tag}_wu.npy", WU)
            (bd / f"{tag}.tmp").write_text("".join(json.dumps(r) + "\n" for r in rows)); (bd / f"{tag}.tmp").rename(bd / f"{tag}.jsonl")
            done += 1; ntok += n
            print(json.dumps(dict(T=T, batch=tag, done=done, total=total, checks=len(CH), writeups=len(WU), s=round(time.time() - t0),
                                  tok_s=round(ntok / max(1e-9, time.time() - t0)))), flush=True)
    (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
