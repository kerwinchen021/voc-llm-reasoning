"""Build every-32-token anytime checkpoints over archived Original70 trajectories."""
import numpy as np
from anytime_lib import load, option_values, match, frac, read_answer, HEDGE, CUES

STEP = 32
OUT_TOKENS = 8  # charge for emitting the boxed option when stopping early


def segments(r):
    segs = [("prefix", r["prefix_tokens"], r["prefix_text"])]
    if r["cont_tokens"]:
        segs.append(("cont", r["cont_tokens"], r["cont_text"]))
    segs.append(("answer", r["answer_tokens"], r["answer_text"]))
    return segs


def bills(r):
    """Submitted input of each call in order, from the archived totals."""
    answer_in = r["submitted"] - r["prompt_tokens"] - (r["entry_input"] or 0)
    calls = {"prefix": r["prompt_tokens"], "answer": answer_in}
    if r["cont_tokens"]:
        calls["cont"] = r["entry_input"]
    return calls


def build(r):
    opts = option_values(r["options"])
    gold = match(frac(r["gold"]), opts)
    segs, calls = segments(r), bills(r)
    total_gen = sum(n for _, n, _ in segs)
    assert total_gen == r["generated"], (r["id"], total_gen, r["generated"])
    rows, done, text, submitted = [], 0, "", 0
    history = []
    for si, (name, n, seg_text) in enumerate(segs):
        submitted += calls[name]
        marks = list(range(STEP, n, STEP)) + [n]
        for m in marks:
            cut = seg_text[: int(round(len(seg_text) * m / n))] if n else ""
            so_far = text + "\n" + cut
            idx, kind = read_answer(so_far, opts)
            history.append(idx)
            stable = 0
            for h in reversed(history):
                if h == idx and idx is not None:
                    stable += 1
                else:
                    break
            window = so_far[-400:]
            mentions = [match(v, opts) for _, v in __import__("anytime_lib").numbers(so_far)]
            mentions = [x for x in mentions if x is not None]
            t = done + m
            final = (si == len(segs) - 1 and m == n)
            rows.append(dict(
                t=t, seg=name, seg_frac=m / max(n, 1), final=final,
                ans=idx, kind=kind, correct_now=int(idx is not None and idx == gold),
                stable=stable, distinct=len(set(mentions)), n_mentions=len(mentions),
                hedge=len(HEDGE.findall(window)), cue=int(bool(CUES.search(window))),
                boxed_any=int("\\boxed" in so_far),
                gen_stop=t + (0 if final else OUT_TOKENS), sub_stop=submitted,
            ))
        done += n
        text += "\n" + seg_text
    return dict(gold=gold, rows=rows, total_gen=total_gen, total_sub=r["submitted"])
