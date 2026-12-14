"""v65b: free per-step signals on the v65 traces (prefill only, no generation, zero extra tokens at deployment).
For every v65 trace: one forward pass over prompt + thinking. At every STRIDE thinking tokens (and at the end of thinking)
take the residual vectors at layers L/2 and 3L/4 of the last thinking token -- the state *before* any answer is written --
plus the log-prob and entropy of every thinking token, aggregated over the STRIDE window that ends there.
Thinking ids are re-tokenized from the stored text (positions can differ from generation by about one token).
Output per v65 batch: OUT/<batch>_pre.npy (float16, rows = (trace, position) in order) + OUT/<batch>_pre.jsonl.
Usage: python prefix_job.py MODEL_DIR V65_MODEL_OUT OUT_DIR [STRIDE]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")


def main():
    model_dir, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16).cuda().eval()
    Q = {json.loads(l)["id"]: json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()}
    nl = model.config.num_hidden_layers; layers = (nl // 2, (3 * nl) // 4)
    out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    files = sorted((src / "batches").glob("*.jsonl"))
    for fi, f in enumerate(files):
        tag = f.name[:-len(".jsonl")]
        if (out / f"{tag}_pre.jsonl").exists(): continue
        rows = [json.loads(l) for l in f.open()]
        items = []
        for r in rows:
            base = tok(tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=Q[r["id"]]["question"])}],
                                               add_generation_prompt=True, enable_thinking=True, tokenize=False),
                       add_special_tokens=False).input_ids
            items.append((base, tok(r["think"], add_special_tokens=False).input_ids))
        H, recs, i, b = [], [], 0, 8
        while i < len(items):
            part = items[i:i + b]; seqs = [x + y for x, y in part]; L = max(map(len, seqs))
            ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in seqs], device="cuda")
            att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device="cuda")
            try:
                got = []
                with torch.inference_mode():
                    o = model(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), output_hidden_states=True)
                    for r_, (base, th) in enumerate(part):
                        n = len(th); start = L - n  # position of the first thinking token
                        lp = o.logits[r_, start - 1:L - 1].float().log_softmax(-1)
                        tl = lp.gather(1, ids[r_, start:L][:, None])[:, 0]
                        ent = -(lp.exp() * lp).sum(-1)
                        pos = list(range(stride, n + 1, stride))
                        if not pos or pos[-1] != n: pos.append(n)
                        hv = torch.stack([o.hidden_states[l][r_, [start + c - 1 for c in pos]] for l in layers], 1)
                        prev, lpm, lpn, em = 0, [], [], []
                        for c in pos:
                            lpm.append(float(tl[prev:c].mean())); lpn.append(float(tl[prev:c].min())); em.append(float(ent[prev:c].mean())); prev = c
                        got.append((hv.float().cpu().numpy().astype(np.float16), dict(n=n, pos=pos, lp_mean=lpm, lp_min=lpn, ent=em)))
                        del lp, tl, ent
                del o
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); b = max(1, b // 2); time.sleep(5); continue
            for (hv, rec), r in zip(got, rows[i:i + len(part)]):
                rec.update(id=r["id"], k=r["k"], h0=sum(len(x) for x in H)); H.append(hv); recs.append(rec)
            i += len(part)
        np.save(out / f"{tag}_pre.npy", np.concatenate(H))
        (out / f"{tag}_pre.tmp").write_text("".join(json.dumps(x) + "\n" for x in recs)); (out / f"{tag}_pre.tmp").rename(out / f"{tag}_pre.jsonl")
        print(json.dumps(dict(batch=tag, done=fi + 1, total=len(files), layers=layers, s=round(time.time() - t0))), flush=True)
    (out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
