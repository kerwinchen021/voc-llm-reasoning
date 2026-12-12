"""Run the v68 controller and its matched baselines, writing rows for evaluation/zhuowei/score_runs.py.

Every method uses the same frozen Qwen3-0.6B, prompt, thinking stage, seeds and hardware. Only the exit rule differs:

  voc_accuracy_first / voc_balanced / voc_token_first   v68 controller (lambda 0.05 / 0.2 / 0.4), cap 512
  no_early_exit                                         controller off, cap 512
  fixed_cap_<N>                                         controller off, forced exit after N answer tokens
  confidence_w16_p90                                    stop if trailing 16 answer tokens have geometric mean p >= 0.90

Rows are written question by question (all seeds and methods of one question before the next), so a partial file is
still paired. Re-running with the same --out resumes: finished (method, problem_id, seed) rows are skipped, and the
run refuses to continue if the existing rows came from a different model, policy/code version, device or dtype.

Safety rails:
  * The frozen holdout and the archived MATH-500 questions are refused unless --holdout is given (holdout only).
    With --holdout, answers are not printed while running.
  * One runner per output file (a lock file next to --out).
  * Methods of one (question, seed) must share the same thinking sample (think_sha); a mismatch is reported.

Example (smoke test on 3 questions outside the holdout):
  python inference/run_math500.py --questions outputs/smoke3_questions.jsonl \\
      --methods voc_balanced voc_token_first no_early_exit fixed_cap_256 --out outputs/smoke3_runs.jsonl
"""

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V68 = ROOT / "controller" / "v68"
EVAL = ROOT / "evaluation" / "zhuowei"
HOLDOUT_FILE = EVAL / "holdout50" / "selected_ids.txt"
ARCHIVE_FILES = (EVAL / "archive" / "initial50" / "selected_ids.txt", EVAL / "archive" / "hard50" / "selected_ids.txt")
VOC_MODES = {"voc_accuracy_first": "accuracy_first", "voc_balanced": "balanced", "voc_token_first": "token_first"}
CONFIDENCE_METHOD = "confidence_w16_p90"
DEFAULT_SEEDS = (103303, 103307)
FULL_CAP = 512
WEIGHT_FILES = ("voc_v68_controller.npz", "voc_v68_controller.json", "pca.pt")
CODE_PATHS = ("inference/run_math500.py", "controller/v68/scripts/voc_controller.py")


def parse_method(name):
    """Return (mode or None, cap) for a method name; raise ValueError for unknown names."""
    if name in VOC_MODES:
        return VOC_MODES[name], FULL_CAP
    if name in ("no_early_exit", CONFIDENCE_METHOD):
        return None, FULL_CAP
    match = re.fullmatch(r"fixed_cap_(\d+)", name)
    if match and 0 < int(match[1]) <= FULL_CAP:
        return None, int(match[1])
    raise ValueError("Unknown method %r (use %s, %s, no_early_exit or fixed_cap_<N> with N <= %d)"
                     % (name, ", ".join(VOC_MODES), CONFIDENCE_METHOD, FULL_CAP))


def sha_files(paths, n=12):
    """Hash of the names and contents of the given files (order-sensitive)."""
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).name.encode() + b"\0")
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:n]


def model_revision(model, revision):
    """The revision string to record. A local directory ignores `revision`, so its weights are hashed instead."""
    path = Path(model)
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.suffix in (".json", ".safetensors", ".bin", ".txt", ".model"))
        return "local:%s" % sha_files(files)
    return "%s@%s" % (model, revision)


def code_version():
    """Git commit; with uncommitted changes to the runner code, '+dirty-' and a hash of the diff are appended."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        diff = subprocess.run(["git", "diff", "HEAD", "--"] + list(CODE_PATHS), cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
        return head + ("+dirty-" + hashlib.sha256(diff.encode()).hexdigest()[:8] if diff else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def policy_version(method, weights_sha, dtype, code):
    """Identifies everything that can change a method's outputs apart from the model and the hardware."""
    mode, cap = parse_method(method)
    rule = method if method == CONFIDENCE_METHOD else ("v68-%s" % mode if mode else "no-controller")
    return "%s-cap%d|weights:%s|dtype:%s|code:%s" % (rule, cap, weights_sha, dtype, code)


def to_record(question_id, method, seed, result, revision, version, device, env):
    """Convert one Controller.solve() result into a score_runs.py row (extra fields are kept for auditing)."""
    answer = result["answer"]
    last = "STOP" if result["action"] == "stop" else result["action"].upper()
    actions = ["CONTINUE x%d" % result["stop_at"], last] + (["FORCED_EXIT"] if result["forced_exit"] and last != "STOP" else [])
    return {
        "problem_id": question_id,
        "method": method,
        "seed": seed,
        "final_answer": "" if answer is None else "\\boxed{" + answer + "}",
        "generated_tokens": int(result["generated_tokens"]),
        "input_tokens": int(result["input_tokens"]),
        "wall_seconds": float(result["seconds"]),
        "controller_seconds": float(result["controller_seconds"]),
        "tool_calls": 0,
        "tool_seconds": 0.0,
        "actions": actions,
        "model_revision": revision,
        "policy_version": version,
        # audit fields (ignored by the scorer)
        "action": result["action"],
        "stop_at": result["stop_at"],
        "forced_exit": result["forced_exit"],
        "think_tokens": result["think_tokens"],
        "answer_tokens": result["answer_tokens"],
        "exit_tokens": result["exit_tokens"],
        "think_sha": result["think_sha"],
        "device": device,
        "env": env,
        "p_stop": result["p_stop"],
        "policy_score": result["policy_score"],
        "text": result["text"],
    }


def read_ids(path):
    return set(Path(path).read_text(encoding="utf-8").split())


def check_reserved(question_ids, holdout):
    """Refuse archived questions always, and holdout questions unless `holdout` is set."""
    archived = set().union(*(read_ids(f) for f in ARCHIVE_FILES))
    held = read_ids(HOLDOUT_FILE)
    bad = sorted(set(question_ids) & archived)
    if bad:
        raise SystemExit("Refusing archived MATH-500 questions (historical study): %s" % bad[:3])
    if not holdout and set(question_ids) & held:
        raise SystemExit("Questions include the frozen holdout. Pass --holdout only for the single final run.")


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


def load_existing(path):
    """Rows already in `path`. A last line without a newline (killed mid-write) is cut off so it is redone."""
    if not Path(path).exists():
        return []
    data = Path(path).read_bytes()
    if data and not data.endswith(b"\n"):
        Path(path).write_bytes(data[:data.rfind(b"\n") + 1])
        print("dropped an incomplete last line in %s" % path, file=sys.stderr)
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_compatible(existing, revision, versions, where):
    """Refuse to append to rows produced by another model, policy/code version, device or dtype."""
    for r in existing:
        expected = versions.get(r["method"], r["policy_version"])
        if (r["model_revision"], r["policy_version"], r["device"]) != (revision, expected, where):
            raise SystemExit("Existing row %s/%s/%s was made with model=%s policy=%s device=%s; this run is model=%s "
                             "policy=%s device=%s. Use a new --out." % (r["method"], r["problem_id"], r["seed"],
                             r["model_revision"], r["policy_version"], r["device"], revision, expected, where))


def lock(path):
    """Exclusive lock next to `path`; returns the open handle (keep it alive)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    handle = open(str(path) + ".lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SystemExit("Another runner is writing %s" % path)
    return handle


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="JSONL with problem_id/problem (or id/question) per line")
    ap.add_argument("--out", required=True, help="output JSONL (appended; reruns resume)")
    ap.add_argument("--methods", nargs="+", default=["voc_balanced", "voc_token_first", "no_early_exit"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--weights", default=str(V68 / "model"))
    ap.add_argument("--revision", default=None, help="model revision (default: the one in voc_v68_controller.json)")
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"],
                    help="auto = float16 (training setting)")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--holdout", action="store_true", help="allow the frozen holdout (final run only); hides answers")
    args = ap.parse_args()

    for m in args.methods:
        parse_method(m)
    questions = read_questions(args.questions, args.limit)
    check_reserved([q for q, _ in questions], args.holdout)

    sys.path.insert(0, str(V68 / "scripts"))
    import voc_controller  # imports torch; kept local so the helpers above are testable without it

    meta = json.loads((Path(args.weights) / "voc_v68_controller.json").read_text())
    revision = model_revision(args.model, args.revision or meta["revision"])
    device = voc_controller.pick_device(args.device)
    dtype = str(voc_controller.pick_dtype(args.dtype, device)).replace("torch.", "")
    where = "%s/%s" % (device, dtype)
    weights_sha = sha_files([Path(args.weights) / f for f in WEIGHT_FILES])
    code = code_version()
    versions = {m: policy_version(m, weights_sha, dtype, code) for m in args.methods}

    handle = lock(args.out)
    try:
        existing = load_existing(args.out)
        check_compatible(existing, revision, versions, where)
        done = {(r["method"], r["problem_id"], r["seed"]) for r in existing}
        think = {(r["problem_id"], r["seed"]): r["think_sha"] for r in existing}
        todo = [(q, s, m) for q, _ in questions for s in args.seeds for m in args.methods if (m, q, s) not in done]
        print("questions=%d seeds=%s methods=%s -> %d runs to do (%d already in %s)"
              % (len(questions), args.seeds, args.methods, len(todo), len(done), args.out), file=sys.stderr)
        if not todo:
            return
        ctl = voc_controller.Controller(args.model, args.weights, "balanced", device,
                                        revision=args.revision or meta["revision"], dtype=dtype)
        text = dict(questions)
        ctl.solve(text[todo[0][0]], seed=0, cap=4)              # warm-up, so the first timed run is not penalised
        mismatches = 0
        t_start = time.perf_counter()
        with open(args.out, "a", encoding="utf-8") as out:
            for k, (qid, seed, method) in enumerate(todo, 1):
                mode, cap = parse_method(method)
                if mode:
                    ctl.set_mode(mode)
                if method == CONFIDENCE_METHOD:
                    result = ctl.solve(text[qid], seed=seed, cap=cap, controller=False, confidence_stop=True)
                else:
                    result = ctl.solve(text[qid], seed=seed, cap=cap, controller=mode is not None)
                row = to_record(qid, method, seed, result, revision, versions[method], where, ctl.env)
                if think.setdefault((qid, seed), row["think_sha"]) != row["think_sha"]:
                    mismatches += 1
                    print("WARNING: %s seed=%d %s got a different thinking sample than the other methods (sampling "
                          "is not deterministic on this device)" % (qid, seed, method), file=sys.stderr)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                shown = "(hidden)" if args.holdout else row["final_answer"]
                print("[%d/%d %.0fs] %s seed=%d %-18s %-11s gen=%4d answer=%s"
                      % (k, len(todo), time.perf_counter() - t_start, qid, seed, method, result["action"],
                         row["generated_tokens"], shown), file=sys.stderr, flush=True)
        if mismatches:
            print("WARNING: %d runs had unpaired thinking samples" % mismatches, file=sys.stderr)
    finally:
        handle.close()


if __name__ == "__main__":
    main()
