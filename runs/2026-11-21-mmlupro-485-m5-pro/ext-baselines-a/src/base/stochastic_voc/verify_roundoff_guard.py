"""Keep a reported scalar when an arithmetic correction only changes rounding noise."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re

from stochastic_voc import evidence_restart_confirm as mixed
from stochastic_voc import evidence_restart_scale_confirm as scale
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_grounded_answer import check_grounded
from voc_baseline.data import load_problems
from voc_baseline.grading import extract_answer, numeric_value
from voc_controller.pipeline import read_jsonl, settings


RELATIVE_LIMIT = Fraction(1, 10**12)
ROUNDED_DECIMAL = re.compile(r"\d+\.\d{12,}\b")
ROOT = Path("outputs/stochastic-verify-roundoff-guard-replay-v1")


def preserve_scalar(text, proof):
    """Require explicit long decimals and a sub-picounit relative correction."""
    if proof["reason"] != "arithmetic":
        return None
    witness = proof["witness"]
    left, _ = witness["claim"].split(" = ", 1)
    if not ROUNDED_DECIMAL.search(left):
        return None
    direct = short.complete_box(text)
    if not direct:
        return None
    claimed = Fraction(witness["claimed_right"])
    computed = Fraction(witness["computed_left"])
    distance = abs(computed - claimed)
    scale = min(Fraction(1), max(abs(computed), abs(claimed)))
    if distance <= RELATIVE_LIMIT * scale and numeric_value(extract_answer(direct)) == claimed:
        return direct
    return None


def review(problem, row):
    if row["route"] != "verify":
        return None
    raw = (row.get("answer") or row["state"])["text"]
    proof = check_grounded(problem.question, raw)
    assert proof and proof["text"] == row["accepted"]
    return preserve_scalar(raw, proof)


def summarize(plan, directory):
    manifest_file = directory / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    assert manifest["status"] == "complete" and not manifest["errors"]
    config, _ = settings(plan.with_name("controller.json"))
    bank = {p.id: p for p in load_problems(config.data)[0]}
    batches = directory / "batches.jsonl"
    counts = {"all": Counter()}
    edited = []
    for block in read_jsonl(batches):
        for row, baseline in zip(block["arms"]["candidate"]["rows"], block["arms"]["original70"]["rows"], strict=True):
            assert row["problem_id"] == baseline["problem_id"] and row["seed"] == baseline["seed"]
            q = bank[row["problem_id"]]
            kept = review(q, row)
            old = row["correct"]
            after = short.score(q, kept) if kept else old
            for k in ("all", str(row["seed"])):
                stat = counts.setdefault(k, Counter())
                stat.update(states=1, original70=int(baseline["correct"]), frozen_before=int(old),
                            roundoff_guard=int(after), restored=int(after and not old),
                            harmed=int(old and not after), triggered=int(kept is not None),
                            output_tokens=row["output_tokens"])
            if kept:
                edited.append(dict(problem_id=q.id, seed=row["seed"], prior_correct=old, after_correct=after))
    assert counts["all"]["states"] == manifest["states"] == 2*len(bank)
    return {"questions": len(bank), "counts": dict(counts), "edits": edited,
            "hashes": {str(p): digest(p) for p in (plan, batches, manifest_file)}}


def main():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    result = {"created_utc": utc(),
              "role": "Post-hoc replay of archived generated text. The 384-question outcomes exposed the rounding "
                      "failure. The policy receives only the existing text and arithmetic witness.",
              "generation_budget_effect": "The guard only changes the emitted scalar. It creates no generation requests.",
              "intervals": {"mixed224": summarize(mixed.REG,mixed.TEST_OUT),
                            "allarith384": summarize(scale.REGISTRATION,scale.OUTPUT)},
              "implementation_sha256": digest(Path(__file__))}
    ROOT.mkdir()
    write(ROOT / "AUDIT.json", result)
    print(json.dumps({k:v["counts"] for k,v in result["intervals"].items()}, indent=2))


if __name__ == "__main__":
    main()
