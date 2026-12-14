"""Precision check (12-02): regenerate v60's answers greedily from v60's own 64-token thinking prefix, in bfloat16 and in
float16 (batched, left padding, stop when \\boxed{...} closes, cap 512), and compare with the tokens v60 recorded on the RTX 5090
(v60 ran in bfloat16). Rows: seed 103303 (1,100 questions). Output OUT/regen_{dtype}.jsonl.
Usage: python regen.py MODEL_DIR ROWS_JSONL OUT_DIR [--bs 32] [--smoke]"""
import argparse, json, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

BOX = re.compile(r"\\boxed\s*\{")


def box_close(s):
    m = BOX.search(s)
    if not m: return None
    depth = 1
    for j in range(m.end(), len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0: return j + 1
    return None


def boxed(s):
    m = BOX.search(s)
    if not m: return None
    depth = 1
    for j in range(m.end(), len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0: return s[m.end():j].strip()
    return None


class StopOnBox(StoppingCriteria):
    def __init__(self, tok, start, closing): self.tok, self.start, self.closing, self.done = tok, start, closing, None
    def __call__(self, ids, scores, **kw):
        if self.done is None or len(self.done) != ids.shape[0]: self.done = torch.zeros(ids.shape[0], dtype=torch.bool)
        for r in range(ids.shape[0]):
            if not self.done[r] and int(ids[r, -1]) in self.closing and box_close(self.tok.decode(ids[r, self.start:], skip_special_tokens=True)) is not None:
                self.done[r] = True
        return self.done.to(ids.device)


def as_ids(x): return json.loads(x) if isinstance(x, str) else list(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("rows", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    closing = {i for t, i in tok.get_vocab().items() if "}" in tok.convert_tokens_to_string([t])}
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2 = enc("\n</think>\n\n"), enc("\n\n")
    rows = [json.loads(l) for l in a.rows.open()]
    rows = sorted([r for r in rows if r["seed"] == 103303], key=lambda r: (r["panel"], r["id"]))
    if a.smoke: rows = rows[:8]
    a.out.mkdir(parents=True, exist_ok=True)
    for dt in ("bfloat16", "float16"):
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, dt)).cuda().eval()
        f = (a.out / f"regen_{dt}.jsonl").open("w"); t0 = time.time()
        jobs = []
        for r in rows:
            suffix = ids_nl2 if r["think_finish"] == "think_end" else ids_close
            ctx = as_ids(r["prompt"]) + as_ids(r["reasoning"]) + suffix
            ans = as_ids(r["answer"])
            while ans and ans[-1] in eos_ids: ans = ans[:-1]
            jobs.append((r, ctx, ans))
        jobs.sort(key=lambda j: len(j[1]))
        for i in range(0, len(jobs), a.bs):
            part = jobs[i:i + a.bs]; L = max(len(j[1]) for j in part)
            ids = torch.tensor([[tok.pad_token_id] * (L - len(j[1])) + j[1] for j in part], device="cuda")
            att = torch.tensor([[0] * (L - len(j[1])) + [1] * len(j[1]) for j in part], device="cuda")
            with torch.inference_mode():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id,
                                   eos_token_id=eos_ids, stopping_criteria=StoppingCriteriaList([StopOnBox(tok, L, closing)]))
            for rr, (r, ctx, ans) in enumerate(part):
                gi = g[rr, L:].tolist(); n = 0
                for tk in gi:
                    if tk in eos_ids or tk == tok.pad_token_id: break
                    n += 1
                text = tok.decode(gi[:n], skip_special_tokens=True)
                same = 0
                while same < min(n, len(ans)) and gi[same] == ans[same]: same += 1
                f.write(json.dumps(dict(panel=r["panel"], id=r["id"], seed=r["seed"], n=n, n_v60=len(ans), common_prefix=same,
                                        exact=gi[:len(ans)] == ans, ans=boxed(text), v60_ans=boxed(tok.decode(ans, skip_special_tokens=True)))) + "\n")
            print(json.dumps(dict(dtype=dt, done=min(i + a.bs, len(jobs)), total=len(jobs), s=round(time.time() - t0))), flush=True)
        f.close(); del model; torch.cuda.empty_cache()
    (a.out / "REGEN_DONE").write_text("ok")


if __name__ == "__main__":
    main()
