"""v70 (fast): same data as verify_sample_job.py, but every decision point of a row reuses ONE forward pass over the whole
v60 row (prompt + reasoning + suffix + answer). For a point t the K samples attend only to the first ctx+t cached positions
(2-D attention mask with the later answer positions switched off, RoPE positions ctx+t+j), then the nudge
'\\n\\nFinal numerical answer: \\boxed{' and <= 16 sampled tokens (temperature T, plain sampling). Cuts the prefill cost by ~100x.
--check N: run greedy (argmax) on the first N rows and compare with v68's greedy forced exits (v68_check.jsonl) -> agreement.
Output OUT/shard_XXX.jsonl (100 rows each): n, nl (newline map), pts, s_ans (K answers per point; None = no closing brace),
s_n (tokens to the brace), s_lp (mean untempered log-prob of the sampled tokens), DONE."""
import argparse, copy, json, time, hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NUDGE = "\n\nFinal numerical answer: \\boxed{"
SHARD = 100


def brace_cut(s):
    depth = 1
    for j, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0: return j
    return None


def as_ids(x): return json.loads(x) if isinstance(x, str) else list(x)


def expand_cache(cache, B):
    if hasattr(cache, "layers"):
        for lay in cache.layers:
            lay.keys = lay.keys.expand(B, -1, -1, -1).contiguous(); lay.values = lay.values.expand(B, -1, -1, -1).contiguous()
    else:  # older Cache layout
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i].expand(B, -1, -1, -1).contiguous()
            cache.value_cache[i] = cache.value_cache[i].expand(B, -1, -1, -1).contiguous()
    return cache


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("rows", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--every", type=int, default=8); ap.add_argument("--bpts", type=int, default=24)
    ap.add_argument("--temp", type=float, default=0.7); ap.add_argument("--check", type=int, default=0); ap.add_argument("--check_file", type=Path)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in tok.get_vocab() else [])
    v = tok.get_vocab(); closing = torch.zeros(max(v.values()) + 1, dtype=torch.bool)
    for t, i in v.items():
        if "}" in tok.convert_tokens_to_string([t]): closing[i] = True
    closing = closing.cuda(); eos_t = torch.tensor(eos_ids, device="cuda")
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_close, ids_nl2, ids_nudge = enc("\n</think>\n\n"), enc("\n\n"), enc(NUDGE)
    rows = [json.loads(l) for l in a.rows.open()]
    phase = {103303: 0, 103307: 0, 103311: 1, 103313: 1}
    rows.sort(key=lambda r: (phase.get(r["seed"], 2), r["seed"], r["panel"], r["id"]))  # same order as v68
    greedy = a.check > 0
    if greedy: rows = rows[:a.check]
    K = 1 if greedy else a.k
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(rows=len(rows), k=K, every=a.every, temp=a.temp, greedy=greedy)), flush=True)
    t0, done_rows, recs_all = time.time(), 0, []
    for si in range(0, len(rows), SHARD):
        shard = rows[si:si + SHARD]; fn_out = a.out / f"shard_{si // SHARD:03d}.jsonl"
        if fn_out.exists() and not greedy:
            done_rows += len(shard); print(json.dumps(dict(row=done_rows, total=len(rows), skip=True)), flush=True); continue
        recs = []
        for r in shard:
            base, reas, ans = as_ids(r["prompt"]), as_ids(r["reasoning"]), as_ids(r["answer"])
            while ans and ans[-1] in eos_ids: ans = ans[:-1]
            suffix = ids_nl2 if r["think_finish"] == "think_end" else ids_close
            ctx = base + reas + suffix; n = len(ans); C = len(ctx)
            nl = [int("\n" in tok.decode([x])) for x in ans]
            pts = list(range(n)) if greedy else sorted(set(range(0, n, a.every)) | {t for t in range(1, n) if nl[t - 1]})
            seed = int(hashlib.sha256(f"v70/{r['panel']}/{r['id']}/{r['seed']}".encode()).hexdigest(), 16) % (2 ** 31)
            g = torch.Generator(device="cuda").manual_seed(seed)
            L = C + n
            with torch.inference_mode():
                base_out = model(input_ids=torch.tensor([ctx + ans], device="cuda"), use_cache=True)
            S_ans, S_n, S_lp = {}, {}, {}
            for ci in range(0, len(pts), a.bpts):
                part = pts[ci:ci + a.bpts]; P = len(part); B = P * K
                tt = torch.tensor(part, device="cuda").repeat_interleave(K)  # (B,)
                cache = expand_cache(copy.deepcopy(base_out.past_key_values), B)
                keep = (torch.arange(L, device="cuda")[None, :] < (C + tt)[:, None]).long()  # (B, L)
                nud = torch.tensor(ids_nudge, device="cuda")[None, :].expand(B, -1)
                m = nud.shape[1]
                mask = torch.cat([keep, torch.ones(B, m, dtype=torch.long, device="cuda")], 1)
                pos = (C + tt)[:, None] + torch.arange(m, device="cuda")[None, :]
                gen = torch.zeros(B, 16, dtype=torch.long, device="cuda"); lps = torch.zeros(B, 16, device="cuda")
                done = torch.zeros(B, dtype=torch.bool, device="cuda")
                with torch.inference_mode():
                    o = model(input_ids=nud, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
                    nxt_pos = pos[:, -1] + 1
                    for j in range(16):
                        logits = o.logits[:, -1].float(); lp_all = logits.log_softmax(-1)
                        if greedy: x = logits.argmax(-1)
                        else: x = torch.multinomial((logits / a.temp).softmax(-1), 1, generator=g)[:, 0]
                        gen[:, j] = x; lps[:, j] = lp_all.gather(1, x[:, None])[:, 0]
                        done |= closing[x] | torch.isin(x, eos_t)
                        if bool(done.all()) or j == 15: break
                        mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device="cuda")], 1)
                        o = model(input_ids=x[:, None], attention_mask=mask, position_ids=nxt_pos[:, None], past_key_values=cache, use_cache=True)
                        nxt_pos = nxt_pos + 1
                gen_c, lps_c = gen.cpu().tolist(), lps.cpu()
                del cache, o
                for pj, t in enumerate(part):
                    aa, nn_, ll = [], [], []
                    for kk in range(K):
                        rr = pj * K + kk; gi = gen_c[rr]; mm = 0
                        for tkn in gi[:j + 1]:
                            if tkn in eos_ids: break
                            mm += 1
                        text = tok.decode(gi[:mm], skip_special_tokens=True); jj = brace_cut(text); val = None
                        if jj is not None:
                            kq = mm
                            while kq > 1 and brace_cut(tok.decode(gi[:kq - 1], skip_special_tokens=True)) is not None: kq -= 1
                            mm = kq; val = text[:jj].strip()
                        aa.append(val); nn_.append(mm); ll.append(round(float(lps_c[rr, :max(1, mm)].mean()), 4))
                    S_ans[t], S_n[t], S_lp[t] = aa, nn_, ll
            del base_out
            recs.append(dict(panel=r["panel"], id=r["id"], seed=r["seed"], n=n, nl=nl, pts=pts,
                             s_ans=[S_ans[t] for t in pts], s_n=[S_n[t] for t in pts], s_lp=[S_lp[t] for t in pts]))
            done_rows += 1
            print(json.dumps(dict(row=done_rows, total=len(rows), n=n, pts=len(pts), s=round(time.time() - t0))), flush=True)
        if greedy: recs_all += recs
        else: fn_out.write_text("".join(json.dumps(x) + "\n" for x in recs))
    if greedy:
        ref = {(x["id"], x["seed"]): x["ans"] for x in map(json.loads, a.check_file.open())}
        agree = tot = 0
        for x in recs_all:
            rv = ref.get((x["id"], x["seed"]))
            if rv is None: continue
            for t, s in zip(x["pts"], x["s_ans"]):
                if t < len(rv): agree += int(s[0] == rv[t]); tot += 1
        rate = agree / max(1, tot); print(json.dumps(dict(check_agree=rate, points=tot)), flush=True)
        (a.out / "CHECK").write_text(f"{rate:.4f} {tot}\n")
        if rate < 0.85: raise SystemExit(f"check failed: greedy agreement with v68 {rate:.3f}")
    (a.out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
