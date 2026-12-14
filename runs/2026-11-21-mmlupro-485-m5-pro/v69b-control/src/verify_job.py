"""v69: Original70-style VERIFY at answer tokens of the v60 rows (leaderboard development set, Qwen3-0.6B).
VERIFY = run the original rational-arithmetic checker (arith_verify.verification, copied verbatim from Original70) on the
answer written so far; append its feedback line exactly as Original70 does
("\\nArithmetic check: {claim}; valid={valid}; left side={computed_left}. Reconsider this step if needed.\\n")
and let the model keep writing the answer (greedy) until \\boxed{...} closes or v60's answer cap (512 tokens in total) is hit;
if no box, append v60's repair nudge and write <= 16 tokens.
The checker itself generates no tokens. Events per row: the first position where each new INVALID claim becomes the last
checkable claim (at most 3 per row) and the first position with a VALID claim (at most 1 per row); positions are line ends.
Output OUT/events_XXX.jsonl (one line per event) and DONE.
Usage: python verify_job.py MODEL_DIR ROWS_JSONL OUT_DIR [--bs 24] [--smoke]"""
import argparse, json, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from arith_verify import verification

NUDGE = "\n\nFinal numerical answer: \\boxed{"
FEED = "\nArithmetic check: {claim}; valid={valid}; left side={left}. Reconsider this step if needed.\n"
BOX = re.compile(r"\\boxed\s*\{")


def box_close(s):
    """Index just after the first complete \\boxed{...} in s, else None."""
    m = BOX.search(s)
    if not m: return None
    depth = 1
    for j in range(m.end(), len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0: return j + 1
    return None


def boxed_content(s):
    m = BOX.search(s)
    if not m: return None
    depth = 1
    for j in range(m.end(), len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0: return s[m.end():j].strip()
    return None


class StopOnBox(StoppingCriteria):
    def __init__(self, tok, start): self.tok, self.start, self.done = tok, start, None
    def __call__(self, ids, scores, **kw):
        if self.done is None or len(self.done) != ids.shape[0]: self.done = torch.zeros(ids.shape[0], dtype=torch.bool)
        for r in range(ids.shape[0]):
            if not self.done[r] and int(ids[r, -1]) in self.closing_ids:
                if box_close(self.tok.decode(ids[r, self.start:], skip_special_tokens=True)) is not None: self.done[r] = True
        return self.done.to(ids.device)


def as_ids(x): return json.loads(x) if isinstance(x, str) else list(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("rows", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--bs", type=int, default=24); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nofeed", action="store_true", help="control: same positions, no checker feedback (plain greedy continuation)"); a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    closing = {i for t, i in tok.get_vocab().items() if "}" in tok.convert_tokens_to_string([t])}
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2, ids_nudge = enc("\n</think>\n\n"), enc("\n\n"), enc(NUDGE)
    rows = [json.loads(l) for l in a.rows.open()]
    phase = {103303: 0, 103307: 0, 103311: 1, 103313: 1}
    rows.sort(key=lambda r: (phase.get(r["seed"], 2), r["seed"], r["panel"], r["id"]))
    if a.smoke: rows = rows[:6]
    a.out.mkdir(parents=True, exist_ok=True)
    # 1) events (CPU): decode the answer incrementally; check at line ends
    events = []
    for ri, r in enumerate(rows):
        ans = as_ids(r["answer"])
        while ans and ans[-1] in eos_ids: ans = ans[:-1]
        seen, n_inv, n_val = set(), 0, 0
        for t in range(1, len(ans) + 1):
            if "\n" not in tok.decode(ans[t - 1:t]) and t != len(ans): continue
            v = verification(tok.decode(ans[:t], skip_special_tokens=True))
            if not v or v["claim"] in seen: continue
            seen.add(v["claim"])
            if not v["valid"] and n_inv < 3: n_inv += 1; events.append((ri, t, v))
            elif v["valid"] and n_val < 1: n_val += 1; events.append((ri, t, v))
        if (ri + 1) % 500 == 0: print(json.dumps(dict(scan=ri + 1, events=len(events))), flush=True)
    print(json.dumps(dict(rows=len(rows), events=len(events))), flush=True)
    # 2) continuation after the feedback (GPU), batched by similar length
    jobs = []
    for ri, t, v in events:
        r = rows[ri]; ans = as_ids(r["answer"])
        while ans and ans[-1] in eos_ids: ans = ans[:-1]
        suffix = ids_nl2 if r["think_finish"] == "think_end" else ids_close
        ctx = as_ids(r["prompt"]) + as_ids(r["reasoning"]) + suffix
        fb = [] if a.nofeed else enc(FEED.format(claim=v["claim"], valid=v["valid"], left=v["computed_left"]))
        jobs.append(dict(ri=ri, t=t, v=v, ids=ctx + ans[:t] + fb, budget=max(16, 512 - t)))
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i]["budget"], len(jobs[i]["ids"])))
    outf = (a.out / "events.jsonl").open("w"); t0 = time.time(); done = 0
    i = 0; bs = a.bs
    while i < len(order):
        part = [jobs[k] for k in order[i:i + bs]]; L = max(len(j["ids"]) for j in part); B = max(j["budget"] for j in part)
        ids = torch.tensor([[tok.pad_token_id] * (L - len(j["ids"])) + j["ids"] for j in part], device="cuda")
        att = torch.tensor([[0] * (L - len(j["ids"])) + [1] * len(j["ids"]) for j in part], device="cuda")
        stop = StopOnBox(tok, L); stop.closing_ids = closing
        try:
            with torch.inference_mode():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=B, do_sample=False, pad_token_id=tok.pad_token_id,
                                   eos_token_id=eos_ids, stopping_criteria=StoppingCriteriaList([stop]))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); bs = max(4, bs // 2); continue
        nudges = []
        for rr, j in enumerate(part):
            gi = g[rr, L:].tolist(); n = 0
            for tk in gi:
                if tk in eos_ids or tk == tok.pad_token_id: break
                n += 1
            n = min(n, j["budget"]); text = tok.decode(gi[:n], skip_special_tokens=True); cut = box_close(text)
            if cut is not None:  # trim tokens after the closing brace
                m = n
                while m > 1 and box_close(tok.decode(gi[:m - 1], skip_special_tokens=True)) is not None: m -= 1
                n = m; text = tok.decode(gi[:n], skip_special_tokens=True)
            j.update(n=n, text=text, finish="box" if cut is not None else ("eos" if n < len(gi) and gi[n] in eos_ids else "length"), ans=boxed_content(text))
            if j["ans"] is None: nudges.append((j, j["ids"] + gi[:n] + ids_nudge))
        for j, pre in nudges:  # v60's repair nudge when no box
            with torch.inference_mode():
                g2 = model.generate(input_ids=torch.tensor([pre], device="cuda"), max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids)
            gi = g2[0, len(pre):].tolist(); m = 0
            for tk in gi:
                if tk in eos_ids: break
                m += 1
            txt = tok.decode(gi[:m], skip_special_tokens=True); k = txt.find("}")
            j.update(repair_n=m, ans=txt[:k].strip() if k >= 0 else txt.strip())
        for j in part:
            r = rows[j["ri"]]
            outf.write(json.dumps(dict(panel=r["panel"], id=r["id"], seed=r["seed"], t=j["t"], claim=j["v"]["claim"], valid=j["v"]["valid"],
                                       n=j["n"], repair_n=j.get("repair_n", 0), finish=j["finish"], ans=j["ans"], text=j["text"][-400:])) + "\n")
        outf.flush(); done += len(part); i += len(part)
        print(json.dumps(dict(event=done, total=len(jobs), s=round(time.time() - t0))), flush=True)
    outf.close(); (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
