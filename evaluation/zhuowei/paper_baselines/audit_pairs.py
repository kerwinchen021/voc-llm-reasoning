"""Audit completed paired MATH-500 paper-method runs without loading a model."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/v68-paper-baselines"
ARCHIVE = ROOT / "results/v68-math500-20261203"
NATIVE = ("deer_lam095", "dynasor_i64_k3")
REFS = ("voc_token_first", "no_early_exit")
SEEDS = (103303, 103307)
DIGEST = re.compile(r"[0-9a-f]{16}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value, lo=0, hi=None):
    return type(value) is int and value >= lo and (hi is None or value <= hi)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(r):
    return r["problem_id"], r["seed"], r["method"]


def audit_native(r):
    a = r["paper_audit"]
    probes = a["probes"]
    n, depth = a["actual_native_tokens"], a["decision_prefix_tokens"]
    require(a["thinking_cap"] == 1024 and a["readout_cap"] == 24, "unexpected reasoning or trial-answer cap")
    require(count(n, 1, 1024) and n == r["think_tokens"], "invalid native token count")
    require(type(a["native_exit_marker"]) is bool and a["native_exit_marker"] == (r["action"] == "natural_end"), "action and terminal marker differ")
    require(count(depth, 0, n) and depth == r["stop_at"], "decision depth differs from stop_at")
    require(a["native_prefix64_length"] == min(64, n), "incorrect native prefix length")
    require(DIGEST.fullmatch(a["prompt_sha"]), "invalid native prompt hash")
    prefix_sha = a.get("native_first64_sha")
    require(prefix_sha is None or DIGEST.fullmatch(prefix_sha), "invalid native prefix hash")
    require(bool(probes) and a["probe_count"] == len(probes), "incorrect probe count")
    require(r["forced_exit"] is True and r["actions"][-1] == r["action"].upper(), "invalid native action record")
    require(probes[-1]["depth"] == depth, "final trial answer from a different depth")
    if r["action"] == "natural_end":
        require(depth == n-1, "terminal marker must be excluded from final readout depth")
    if r["action"] == "cap":
        require(n == depth == 1024, "reasoning cap finish before the actual cap")
    pred = probes[-1]["answer"]
    require(r["final_answer"] == ("" if pred is None else "\\boxed{" + pred + "}"), "reported answer differs from selected trial answer")
    require(r["exit_tokens"] == probes[-1]["tokens"], "incorrect selected readout cost")
    for p in probes:
        m = p["tokens"]
        require(count(m, 1, 24) and len(p["log_probs"]) == m, "invalid generated trial tokens or log-probability count")
        require(all(math.isfinite(v) and v <= 0 for v in p["log_probs"]), "invalid trial token log probability")
        require(count(p["depth"], 0, n) and count(p["input_tokens"], p["depth"] + 1), "trial input/depth out of range")
        require(p["answer"] is None or (isinstance(p["answer"], str) and p["answer"].strip()), "invalid extracted trial answer")
    costs = sum(p["tokens"] for p in probes)
    require(costs == a["generated_probe_tokens"] == r["generated_tokens"]-n, "intermediate/readout probe costs differ from generated total")
    require(r["answer_tokens"] == costs-r["exit_tokens"], "non-final probe cost mismatch")
    native_prompt_length = r["input_tokens"]-sum(p["input_tokens"] for p in probes)
    fixed_inputs = {p["input_tokens"]-p["depth"] for p in probes}
    require(native_prompt_length > 0 and len(fixed_inputs) == 1 and min(fixed_inputs) > native_prompt_length,
            "fresh prefill input costs inconsistent with common prompt and readout suffix")
    depths = [p["depth"] for p in probes]
    require(all(x < y for x, y in zip(depths, depths[1:])), "repeated or unordered trial depths")
    if r["method"] == "dynasor_i64_k3":
        require(depths == [*range(64, depth, 64), depth], "missing or unexpected 64-token checkpoint")
        accepted = []
        for i in range(2, len(probes)):
            answers = [p["answer"] for p in probes[i-2:i+1]]
            if answers[0] and len(set(answers)) == 1 and depths[i] % 64 == 0 and depths[i] < 1024:
                accepted.append(i)
        require(accepted == ([len(probes)-1] if r["action"] == "stop" else []), "three-probe agreement and STOP differ")
        if r["action"] == "stop":
            require(depth == n, "Dynasor STOP has unaccounted native tokens")
    else:
        # The last probe is compulsory on a cap or natural end. It need not fail the gate.
        gated = probes if r["action"] == "stop" else probes[:-1]
        require(all(p["depth"] >= 16 for p in gated), "DEER hesitation trial before minimum depth")
        accepted = [i for i,p in enumerate(gated) if p["answer"] is not None
                    and sum(p["log_probs"])/len(p["log_probs"]) >= math.log(0.95)]
        require(accepted == ([len(gated)-1] if r["action"] == "stop" else []), "DEER confidence gate and STOP differ")
        if r["action"] == "stop":
            require(1 <= n-depth <= 6, "DEER lookahead outside six-token trigger window")


def audit_row(r):
    require(r["model_revision"] == "local:816d2349460f" and r["device"] == "mps/float16", "unexpected model or device")
    require(all(count(r[k]) for k in ("think_tokens","answer_tokens","exit_tokens","generated_tokens","input_tokens","stop_at")),
            "invalid token count")
    require(r["generated_tokens"] == r["think_tokens"]+r["answer_tokens"]+r["exit_tokens"], "phase totals differ from generated total")
    require(r["generated_tokens"] > 0 and r["input_tokens"] > 0, "empty inference measurement")
    require(math.isfinite(r["wall_seconds"]) and r["wall_seconds"] > 0
            and 0 <= r["controller_seconds"] <= r["wall_seconds"], "invalid time measurement")
    require(r["tool_calls"] == r["tool_seconds"] == 0, "unexpected tool use")
    require(r["action"] in ("stop","natural_end","cap") and DIGEST.fullmatch(r["think_sha"]), "invalid ending or native hash")
    if r["method"] in NATIVE:
        audit_native(r)
    else:
        require(r["think_tokens"] <= 64 and r["stop_at"] == r["answer_tokens"] <= 512 and r["exit_tokens"] <= 16,
                "archived token/stop range invalid")
        if r["action"] == "cap":
            require(r["stop_at"] == 512, "archived cap below 512")
        if r["action"] == "stop":
            require(r["method"] == "voc_token_first" and r["forced_exit"] and r["stop_at"] < 512, "invalid archived STOP")


def prefix(row):
    if not row:
        return None, None
    if row["method"] in NATIVE:
        a = row.get("paper_audit") or {}
        return a.get("native_prefix64_length"), a.get("native_first64_sha")
    return row.get("think_tokens"), row.get("think_sha")


def compare_prefixes(pairs, rows, method, reference):
    counts = Counter()
    exceptions = []
    for q,s in pairs:
        left, right = rows.get((q,s,method)), rows.get((q,s,reference))
        n,h = prefix(left)
        k,g = prefix(right)
        if not left or not right:
            status = "missing_row"
        elif not h or not g or n is None or k is None:
            status = "missing_hash"
        elif n != k:
            status = "different_lengths"
        else:
            status = "matched_hash" if h == g else "mismatched_hash"
        counts[status] += 1
        if status != "matched_hash":
            exceptions.append(dict(problem_id=q, seed=s, status=status, lengths=[n,k], hashes=[h,g]))
    return {"counts": {k: counts[k] for k in ("matched_hash","mismatched_hash","missing_hash","different_lengths","missing_row")},
            "exceptions": exceptions}


def audit(study, smoke):
    split = "dev" if smoke else "holdout"
    ids = (study/"ids.txt").read_text().splitlines()
    planned = ((read_jsonl(ARCHIVE/"dev/questions.jsonl")[0]["problem_id"],) if smoke else
               (ROOT/"evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines())
    seeds = SEEDS[:1] if smoke else SEEDS
    require(len(ids) == len(set(ids)) == len(planned) and set(ids) == set(planned), "question IDs differ from frozen study selection")
    pairs = [(q,s) for q in sorted(ids) for s in seeds]
    all_rows = read_jsonl(study/"runs.jsonl")
    archived = {key(r):r for r in read_jsonl(ARCHIVE/split/"runs.jsonl") if r["method"] in REFS}
    counted = Counter(key(r) for r in all_rows)
    observed = {key(r):r for r in all_rows}
    expected = {(q,s,m) for q,s in pairs for m in (*NATIVE,*REFS) if not smoke or m in NATIVE or (q,s,m) in archived}
    errors = ["duplicate: "+repr(k) for k,v in sorted(counted.items()) if v>1]
    errors += ["missing: "+repr(k) for k in sorted(expected-observed.keys())]
    errors += ["unexpected: "+repr(k) for k in sorted(observed.keys()-expected)]
    for k,r in sorted(observed.items()):
        try:
            audit_row(r)
            if k[2] in REFS:
                require(r == archived.get(k), "reference row changed from its archived solve")
        except (ValueError, KeyError, TypeError, IndexError) as err:
            errors.append(f"{k}: {err}")
    envs = {json.dumps(r["env"],sort_keys=True) for r in all_rows}
    if len(envs) != 1:
        errors.append("Different or missing runtime environments")
    for m in (*REFS,*NATIVE):
        if len({r["policy_version"] for r in all_rows if r["method"] == m}) > 1:
            errors.append("More than one policy version for " + m)
    for q,s in pairs:
        p = [observed[q,s,m].get("paper_audit",{}).get("prompt_sha") for m in NATIVE if (q,s,m) in observed]
        if len(set(p)) > 1:
            errors.append(f"{(q,s)}: native prompt hashes differ")
    comparisons = [(n,r) for n in NATIVE for r in REFS]+[(NATIVE[0],NATIVE[1])]
    return dict(coverage_valid=not errors, questions=len(ids), seeds=list(seeds), question_seed_pairs=len(pairs),
                attempts=len(all_rows), counts_by_method=dict(sorted(Counter(r["method"] for r in all_rows).items())),
                runs_sha256=sha256((study/"runs.jsonl").read_bytes()).hexdigest(),
                errors=errors, prefix_comparisons={f"{m}_vs_{r}":compare_prefixes(pairs,observed,m,r) for m,r in comparisons},
                interpretation="Pairing uses problem ID and seed. Same-length matching hashes support a shared initial native prefix only. A different length, absent hash or absent row prevents this hash comparison.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Audit the one-question development smoke split.")
    parser.add_argument("--study-dir", type=Path, help="Directory containing runs.jsonl and ids.txt.")
    args = parser.parse_args()
    study = args.study_dir or (STUDY/"smoke" if args.smoke else STUDY)
    report = audit(study,args.smoke)
    path = study/"audit.json"
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    staging.replace(path)
    print(f"{path}: {report['attempts']} solves, {report['question_seed_pairs']} pairs, {len(report['errors'])} errors")
    raise SystemExit(0 if report["coverage_valid"] else 1)


if __name__ == "__main__":
    main()
