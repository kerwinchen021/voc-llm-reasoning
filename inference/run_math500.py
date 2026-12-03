"""Run the v68 controller and its matched baselines, writing rows for evaluation/zhuowei/score_runs.py.

Every method uses the same frozen Qwen3-0.6B, prompt, thinking stage, seeds and hardware. Only the exit rule differs:

  voc_accuracy_first / voc_balanced / voc_token_first   v68 controller (lambda 0.05 / 0.2 / 0.4), cap 512
  no_early_exit                                         controller off, cap 512
  fixed_cap_<N>                                         controller off, forced exit after N answer tokens

Rows are written question by question (all seeds and methods of one question before the next), so a partial file is
still paired. Re-running with the same --out resumes: finished (method, problem_id, seed) rows are skipped.

Example (smoke test on 3 questions outside the holdout):
  python inference/run_math500.py --questions outputs/smoke3_questions.jsonl \\
      --methods voc_balanced no_early_exit fixed_cap_256 --out outputs/smoke3_runs.jsonl
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V68 = ROOT / "controller" / "v68"
VOC_MODES = {"voc_accuracy_first": "accuracy_first", "voc_balanced": "balanced", "voc_token_first": "token_first"}
DEFAULT_SEEDS = (103303, 103307)
FULL_CAP = 512


def parse_method(name):
    """Return (mode or None, cap) for a method name; raise ValueError for unknown names."""
    if name in VOC_MODES:
        return VOC_MODES[name], FULL_CAP
    if name == "no_early_exit":
        return None, FULL_CAP
    match = re.fullmatch(r"fixed_cap_(\d+)", name)
    if match and 0 < int(match[1]) <= FULL_CAP:
        return None, int(match[1])
    raise ValueError("Unknown method %r (use %s, no_early_exit or fixed_cap_<N> with N <= %d)"
                     % (name, ", ".join(VOC_MODES), FULL_CAP))


def file_sha(path, n=12):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def code_version():
    """Git commit of this checkout, marked +dirty when the runner or controller code has local changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "inference", "controller/v68/scripts",
                                "controller/v68/model"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def policy_version(method, weights_sha, code):
    mode, cap = parse_method(method)
    if mode:
        return "v68-%s-cap%d|weights:%s|code:%s" % (mode, cap, weights_sha, code)
    return "v68-pipeline-no-controller-cap%d|code:%s" % (cap, code)


def to_record(question_id, method, seed, result, model_revision, version, device):
    """Convert one Controller.solve() result into a score_runs.py row (extra fields are kept for auditing)."""
    answer = result["answer"]
    actions = ["CONTINUE x%d" % result["stop_at"], "STOP" if result["action"] == "stop" else result["action"].upper()]
    wall = float(result["seconds"])
    return {
        "problem_id": question_id,
        "method": method,
        "seed": seed,
        "final_answer": "" if answer is None else "\\boxed{" + answer + "}",
        "generated_tokens": int(result["generated_tokens"]),
        "input_tokens": int(result["input_tokens"]),
        "wall_seconds": wall,
        "controller_seconds": min(float(result["controller_seconds"]), wall),
        "tool_calls": 0,
        "tool_seconds": 0.0,
        "actions": actions,
        "model_revision": model_revision,
        "policy_version": version,
        # audit fields (ignored by the scorer)
        "action": result["action"],
        "stop_at": result["stop_at"],
        "think_tokens": result["think_tokens"],
        "answer_tokens": result["answer_tokens"],
        "exit_tokens": result["exit_tokens"],
        "device": device,
        "text": result["text"],
    }


def read_questions(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                q = json.loads(line)
                rows.append((q.get("problem_id") or q["id"], q.get("problem") or q["question"]))
    ids = [i for i, _ in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs in " + str(path))
    return rows[:limit] if limit else rows


def done_keys(path):
    """Keys of finished rows. A last line without a newline (killed mid-write) is cut off so it is redone."""
    keys = set()
    if Path(path).exists():
        data = Path(path).read_bytes()
        if data and not data.endswith(b"\n"):
            keep = data[:data.rfind(b"\n") + 1]
            Path(path).write_bytes(keep)
            print("dropped an incomplete last line in %s" % path, file=sys.stderr)
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    keys.add((r["method"], r["problem_id"], r["seed"]))
    return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="JSONL with problem_id/problem (or id/question) per line")
    ap.add_argument("--out", required=True, help="output JSONL (appended; reruns resume)")
    ap.add_argument("--methods", nargs="+", default=["voc_balanced", "no_early_exit", "fixed_cap_256"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--weights", default=str(V68 / "model"))
    ap.add_argument("--revision", default=None, help="model revision (default: the one in voc_v68_controller.json)")
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    ap.add_argument("--dtype", default="auto", help="auto (float16; float32 on cpu), float16, bfloat16 or float32")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    args = ap.parse_args()

    for m in args.methods:
        parse_method(m)
    questions = read_questions(args.questions, args.limit)
    meta = json.loads((Path(args.weights) / "voc_v68_controller.json").read_text())
    revision = args.revision or meta["revision"]
    weights_sha = file_sha(Path(args.weights) / "voc_v68_controller.npz")
    code = code_version()
    versions = {m: policy_version(m, weights_sha, code) for m in args.methods}
    done = done_keys(args.out)
    todo = [(q, s, m) for q, _ in questions for s in args.seeds for m in args.methods if (m, q, s) not in done]
    print("questions=%d seeds=%s methods=%s -> %d runs to do (%d already in %s)"
          % (len(questions), args.seeds, args.methods, len(todo), len(done), args.out), file=sys.stderr)
    if not todo:
        return

    sys.path.insert(0, str(V68 / "scripts"))
    from voc_controller import Controller  # imports torch; kept local so to_record() is testable without it

    ctl = Controller(args.model, args.weights, "balanced", args.device, revision=revision, dtype=args.dtype)
    where = "%s/%s" % (ctl.device, str(ctl.dtype).replace("torch.", ""))
    text = dict(questions)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    with open(args.out, "a", encoding="utf-8") as out:
        for k, (qid, seed, method) in enumerate(todo, 1):
            mode, cap = parse_method(method)
            if mode:
                ctl.set_mode(mode)
            result = ctl.solve(text[qid], seed=seed, cap=cap, controller=mode is not None)
            row = to_record(qid, method, seed, result, revision, versions[method], where)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print("[%d/%d %.0fs] %s seed=%d %-18s %-11s gen=%4d answer=%s"
                  % (k, len(todo), time.perf_counter() - t_start, qid, seed, method, result["action"],
                     row["generated_tokens"], row["final_answer"]), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
