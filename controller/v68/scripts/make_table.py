"""Print the evaluation table (Markdown) from a train_eval.py output.
Rows: reference (Original70 or base), no early exit, fixed caps, our controller in three modes (fixed lambda) and the
cross-fitted selections. All numbers are out-of-fold (question-level 2-fold cross-fitting).
Usage: python make_table.py TRAIN_EVAL_OUT.json [--model "Qwen3-0.6B"]"""
import argparse, json

MODES = [("Ours · accuracy-first (λ=0.05)", "PG-greedy|0.05"), ("Ours · balanced (λ=0.2)", "PG-greedy|0.2"),
         ("Ours · token-first (λ=0.4)", "PG-greedy|0.4"),
         ("Ours · selected: ≥ ref + 0.5 pp, fewest tokens", "SEL:PG-greedy@Original70")]
RULES = [("No early exit (base CoT)", "v60-no-early-exit"), ("Fixed cap 128", "fixed-cap|128"), ("Fixed cap 256", "fixed-cap|256"),
         ("Fixed cap 320", "fixed-cap|320")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", default="Qwen3-0.6B")
    a = ap.parse_args()
    try:
        with open(a.out) as f:
            S = json.load(f)["summary"]
    except FileNotFoundError:
        ap.error(f"file not found: {a.out} (the OUT_JSON written by train_eval.py)")
    except (json.JSONDecodeError, KeyError, TypeError):
        ap.error(f"{a.out} is not a train_eval.py output (needs a top-level 'summary' object)")
    if not S:
        ap.error(f"{a.out}: 'summary' is empty")
    # Older evaluation exports also recorded the full trajectory under v60-ref.
    if "v60-no-early-exit" not in S and "v60-ref" in S:
        S["v60-no-early-exit"] = S["v60-ref"]
    any_ = next(iter(S.values()))
    print(f"### {a.model} — {any_['n']} rows (out-of-fold)\n")
    print("| Method | Accuracy (%) | Avg tokens | Δ acc vs ref (pp) | Token saving vs ref | Cells won |")
    print("|---|---:|---:|---:|---:|---:|")
    print(f"| Reference | {any_['o70_acc']:.2f} | {any_['o70_tok']:.0f} | 0.00 | 0.0% | — |")
    for name, key in RULES + MODES:
        if key not in S:
            continue
        s = S[key]
        print(f"| {name} | {s['acc']:.2f} | {s['tok']:.0f} | {s['delta']:+.2f} | {s['saving']:.1f}% | {s['cells']:g}/{s['ncells']} |")
    print("\nCells won = (dataset × seed) cells where accuracy is ≥ 0.1 pp above the reference AND tokens are ≥ 50% lower.")


if __name__ == "__main__":
    main()
