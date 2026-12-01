"""v67 stop-thinking-then-write-up: on finished v65 traces, the FULL answer (as in v63/v65 write-ups) the model would write
if it stopped thinking after c tokens, for every c in {EVERY, 2*EVERY, ..., end of thinking}.
For each trace (questions SKIP..SKIP+NQ-1 of the v65 order; k=0 at T=0.3 and k=1 at T=0.6):
  close the thinking after c tokens and sample the answer (<= ANSWER tokens, stop at a closed \\boxed{}) at the trace's T
  (seed fixed per (trace, c)); a <= 24-token forced short answer when no box appears; residual vectors (L/2, 3L/4) at the
  end of the answer. Thinking ids are re-tokenized from the stored v65 text.
Output: OUT/writeups.jsonl (one row per trace: id, k, T, nc, points=[{c, text, boxed, n, forced, forced_n, h}]) + OUT/hidden.npy.
Usage: python writeup_job.py MODEL_DIR V65_MODEL_OUT OUT_DIR [--nq 300 --skip 0 --every 32 --answer 256 --wsub 64] [--smoke]"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import anytime_job as aj

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--nq", type=int, default=300); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--answer", type=int, default=256); ap.add_argument("--wsub", type=int, default=64); ap.add_argument("--sub", type=int, default=96)
    ap.add_argument("--hsub", type=int, default=24); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: a.nq, a.answer = 2, 48
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    nl = model.config.num_hidden_layers; layers = (nl // 2, (3 * nl) // 4)
    think_end = tok.convert_tokens_to_ids("</think>")
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2, ids_forced = enc("\n</think>\n\n"), enc("\n\n"), enc("\n\n" + aj.INDUCE)
    Q = {json.loads(l)["id"]: json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()}
    order = json.loads((a.src / "meta.json").read_text())["ids"]; keep = set(order[a.skip:a.skip + a.nq])
    rows = []
    for f in sorted((a.src / "batches").glob("T*.jsonl")):
        for l in f.open():
            r = json.loads(l)
            if r["id"] in keep and r["k"] in (0, 1): rows.append(r)
    rows.sort(key=lambda r: (order.index(r["id"]), r["k"]))
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(traces=len(rows), layers=layers)), flush=True)
    H, recs, t0 = [], [], time.time()
    for i0 in range(0, len(rows), 8):   # 8 traces at a time -> ~130 write-ups per batch
        part = rows[i0:i0 + 8]; win, meta = [], []
        for r in part:
            base = enc(tok.apply_chat_template([{"role": "user", "content": aj.PROMPT.format(question=Q[r["id"]]["question"])}],
                                               add_generation_prompt=True, enable_thinking=True, tokenize=False))
            th = enc(r["think"]); closed = bool(th) and th[-1] == think_end; nc = len(th) - 1 if closed else len(th)
            if a.smoke: nc = min(nc, 64); closed = False
            pts = sorted(set([c for c in range(a.every, nc, a.every)] + [nc]))
            for c in pts:
                pre = base + th + ids_nl2 if (closed and c == nc) else base + th[:c] + ids_close
                win.append(pre); meta.append((r, c, nc, closed))
        seed = int(hashlib.sha256(f"v67/{part[0]['id']}/{part[0]['k']}".encode()).hexdigest(), 16) % 2**31
        # sample per temperature group (both T=0.3 and T=0.6 traces can share a chunk; keep them separate)
        res = [None] * len(win)
        for TT in sorted({m[0]["T"] for m in meta}):
            idx = [j for j, m in enumerate(meta) if m[0]["T"] == TT]
            gens = aj.chunked(lambda p: aj.generate(model, tok, p, a.answer, TT, seed, eos_ids, aj.StopOnBox), [win[j] for j in idx], a.wsub)
            for j, g in zip(idx, gens): res[j] = g
        out = []
        need = []
        for j, (pre, g) in enumerate(zip(win, res)):
            g = aj.strip_eos(g, eos_ids); s = tok.decode(g, skip_special_tokens=True); m = aj.BOX.search(s)
            if m: g = aj.cut_to_text_end(tok, g, m.end()); out.append(dict(ids=g, text=s[:m.end()], boxed=m.group(1).strip(), forced=None, fids=[]))
            else: out.append(dict(ids=g, text=s, boxed=None, forced=None, fids=[])); need.append(j)
        if need:
            fa = aj.short_answers(model, tok, [win[j] + out[j]["ids"] + ids_forced for j in need], eos_ids, a.sub)
            for j, (fg, ft) in zip(need, fa): out[j]["forced"], out[j]["fids"] = ft, ids_forced + fg
        st = aj.states(model, [w + o["ids"] + o["fids"] for w, o in zip(win, out)], [None] * len(win), layers, a.hsub)
        by = {}
        for (r, c, nc, closed), o in zip(meta, out):
            key = (r["id"], r["k"])
            if key not in by: by[key] = dict(id=r["id"], k=r["k"], T=r["T"], nc=nc, closed=closed, points=[])
            by[key]["points"].append(dict(c=c, text=o["text"], boxed=o["boxed"], n=len(o["ids"]), forced=o["forced"], forced_n=len(o["fids"]), h=-1))
        # rebuild h offsets cleanly in insertion order
        base_off = sum(len(x) for x in H); hs = []
        for v in by.values():
            for p in v["points"]: p["h"] = base_off + len(hs); hs.append(None)
        H.append(np.stack([h for h, _, _ in st])); recs.extend(by.values())
        print(json.dumps(dict(trace=min(i0 + 8, len(rows)), total=len(rows), writeups=len(win), s=round(time.time() - t0))), flush=True)
    np.save(a.out / "hidden.npy", np.concatenate(H))
    (a.out / "writeups.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
