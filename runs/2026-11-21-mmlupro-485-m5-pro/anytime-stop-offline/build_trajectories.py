"""Extract archived Original70 trajectories into one table of anytime checkpoints.

Run from the run directory:  python3 anytime-stop-offline/build_trajectories.py .
Reads only archived batches and cohort files; writes anytime-stop-offline/trajectories.jsonl.

For every (question, seed) Original70 trajectory we record the three generated segments
(256-token prefix, optional intervention continuation, final answer) with their exact token
counts and submitted-input bills, plus the text needed to read an answer at checkpoints.
Positions inside a segment are mapped to text by character proportion because the Qwen
tokenizer is not available in this environment; segment boundaries are exact.
"""
from fractions import Fraction
from pathlib import Path
import glob
import hashlib
import json
import re
import sys

PANELS = [
    # name, batch glob, cohort, role
    ("mmlupro847", "mmlupro-cap512-independent-847/batches/*.json",
     "mmlupro-cap512-independent-847/cohort847.jsonl", "independent-exposed"),
    ("mmlu179", "mmlupro-prompt-batch-independent-fresh/batches/mmlu-original-fresh-numeric-v1/*.json",
     "mmlupro-prompt-batch-independent-fresh/mmlu-original-fresh-numeric-v1/cohort179.jsonl", "independent-exposed"),
    ("tabmwp223", "mmlupro-prompt-batch-independent-fresh/batches/tabmwp-fresh-numeric-v1/*.json",
     "mmlupro-prompt-batch-independent-fresh/tabmwp-fresh-numeric-v1/cohort223.jsonl", "independent-exposed"),
    ("mmlupro477", "mmlupro-477-route-confirmation/batches/*.json",
     "mmlupro-477-route-confirmation/cohort477.jsonl", "development"),
    ("mathbench257", "mathbench-v60-confirmation/batches/*.json",
     "mathbench-v60-confirmation/cohort257.jsonl", "independent-exposed"),
]

NUM = re.compile(r"\\frac\{(-?\d+)\}\{(\d+)\}|(-?\d[\d,]*(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?")


def to_fraction(text):
    text = text.replace(",", "").strip().rstrip("%")
    try:
        if "/" in text:
            a, b = text.split("/", 1)
            return Fraction(a.strip()) / Fraction(b.strip())
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def options_of(question):
    tail = question.rsplit("Answer choices are ", 1)
    if len(tail) != 2:
        return None
    body = tail[1].split(". Give the numerical value", 1)[0]
    return [o.strip() for o in body.split(", ")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(run):
    run = Path(run).resolve()
    out = run / "anytime-stop-offline" / "trajectories.jsonl"
    sources = {}
    n = 0
    with out.open("w") as sink:
        for name, pattern, cohort, role in PANELS:
            bank = {q["id"]: q for q in map(json.loads, (run / cohort).read_text().splitlines())}
            files = sorted(glob.glob(str(run / pattern)))
            sources[name] = dict(cohort=cohort, cohort_sha256=sha(run / cohort), batches=len(files), role=role)
            for f in files:
                batch = json.loads(Path(f).read_text())
                for row in batch["arms"]["original70"]["rows"]:
                    q = bank[row["problem_id"]]
                    opts = options_of(q["question"])
                    if not opts:
                        continue
                    raw, st = row["raw"], row["original_state"]
                    cont = raw.get("continuation") or None
                    ans = raw["answer"]
                    entry_input = None
                    if cont:
                        ctx = raw["intervention_prefix_token_ids"]
                        entry_input = len(ctx) - len(cont["token_ids"])
                    rec = dict(
                        panel=name, role=role, id=q["id"], seed=int(row["seed"]),
                        options=opts, gold=q["answer"], category=q.get("category"),
                        question=q["question"],
                        action=raw["action"], correct=bool(row["correct"]),
                        prediction=raw.get("prediction"),
                        prompt_tokens=len(st["prompt"]), prefix_tokens=len(st["reasoning"]),
                        prefix_text=st["text"], prefix_finish=st.get("finish_reason"),
                        cont_tokens=len(cont["token_ids"]) if cont else 0,
                        cont_text=cont["text"] if cont else "",
                        cont_finish=cont["finish_reason"] if cont else None,
                        entry_input=entry_input,
                        answer_tokens=len(ans["token_ids"]), answer_text=ans["text"],
                        answer_finish=ans.get("finish_reason"),
                        generated=int(row["full_generated_tokens"]),
                        submitted=int(row["input_tokens_submitted"]),
                        batch=Path(f).name, seconds_answer=ans.get("elapsed_s"),
                    )
                    sink.write(json.dumps(rec) + "\n")
                    n += 1
    (run / "anytime-stop-offline" / "SOURCES.json").write_text(json.dumps(
        dict(trajectories=n, panels=sources, code_sha256=sha(__file__)), indent=1))
    print(n, {k: v["batches"] for k, v in sources.items()})


if __name__ == "__main__":
    main(sys.argv[1])
