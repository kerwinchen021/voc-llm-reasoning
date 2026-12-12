"""Write a question-only JSONL (no answers) for chosen MATH-500 IDs, for smoke tests and development runs.

The frozen 50-question holdout and the 100 archived questions are refused unless --allow-reserved is given; for the
holdout itself use evaluation/zhuowei/select_math500.py --questions-out, which also verifies the selection.

  python inference/make_questions.py --ids inference/smoke3_ids.txt --out outputs/smoke3_questions.jsonl
  python inference/make_questions.py --pick 3 --ids-out inference/smoke3_ids.txt --out outputs/smoke3_questions.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation" / "zhuowei"
sys.path.insert(0, str(EVAL))
from select_math500 import load_rows, problem_id  # noqa: E402

RESERVED_FILES = (EVAL / "holdout50/selected_ids.txt", EVAL / "archive/initial50/selected_ids.txt",
                  EVAL / "archive/hard50/selected_ids.txt")


def reserved_ids():
    ids = set()
    for path in RESERVED_FILES:
        ids.update(path.read_text(encoding="utf-8").split())
    return ids


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-jsonl", help="local copy of the pinned MATH-500 test split (default: download)")
    ap.add_argument("--ids", help="file with one problem_id per line")
    ap.add_argument("--pick", type=positive, help="instead of --ids: take the first N unreserved questions in dataset order")
    ap.add_argument("--ids-out", help="with --pick: also write the chosen IDs here")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-reserved", action="store_true", help="allow holdout/archived IDs (do not use for tuning)")
    a = ap.parse_args()
    if bool(a.ids) == bool(a.pick):
        ap.error("give exactly one of --ids or --pick")

    rows = load_rows(a.dataset_jsonl)
    by_id = {problem_id(r): r for r in rows}
    reserved = reserved_ids()
    if a.pick:
        ids = [i for i in by_id if i not in reserved][:a.pick]
        if a.ids_out:
            Path(a.ids_out).write_text("\n".join(ids) + "\n", encoding="utf-8")
    else:
        ids = Path(a.ids).read_text(encoding="utf-8").split()
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise SystemExit("Unknown IDs: %s" % unknown)
    clash = [i for i in ids if i in reserved]
    if clash and not a.allow_reserved:
        raise SystemExit("Refusing reserved holdout/archived IDs: %s" % clash)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i in ids:
            r = by_id[i]
            f.write(json.dumps({"problem_id": i, "problem": r["problem"], "subject": r["subject"],
                                "level": r["level"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"questions": len(ids), "out": a.out}))


if __name__ == "__main__":
    main()
