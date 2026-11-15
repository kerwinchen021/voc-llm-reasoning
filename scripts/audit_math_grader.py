"""Check fixed gold surfaces and discriminating grading cases before inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path

from voc_baseline.grading import grade_answer


def audit(source: Path, destination: Path):
    from math_verify import LatexExtractionConfig, parse

    if destination.exists():
        raise ValueError("Preserve the original grading audit")
    logging.getLogger("math_verify").setLevel(logging.ERROR)
    cases = [
        (r"\boxed{\frac{1}{2}}", "0.5", True),
        (r"\boxed{\sqrt{8}/2}", r"\sqrt{2}", True),
        (r"\boxed{(3,-1)}", "(3,-1)", True),
        (r"\boxed{(3,-1)}", "(-1,3)", False),
        (r"\boxed{[0,1]}", "(0,1)", False),
        (r"\boxed{\{1,3\}}", r"\{3,1\}", True),
        (r"\boxed{\frac{1}{2}", "0.5", False),
        ("First I considered 7, but cannot answer.", "7", False),
        (r"\boxed{4}. Actually, \boxed{5}", "4", False),
        (r"\boxed{4}. Actually, \boxed{5}", "5", True),
        (r"\boxed{2x}", "x+x", True),
        (r"\boxed{2x}", "x", False),
    ]
    results = []
    for final, gold, expected in cases:
        grade = grade_answer(final, gold, "math")
        results.append(dict(final=final, gold=gold, expected=expected, actual=grade.correct, status=grade.status))
    if not all(r["expected"] == r["actual"] for r in results):
        raise ValueError("Discriminating grading checks failed: " + json.dumps(results))
    rows = json.loads(source.read_text())
    missing, unparsed = [], []
    for row in rows:
        answer = row["answer"]
        if answer is None:
            missing.append(row["id"])
        elif not parse(f"${answer}$", extraction_config=[LatexExtractionConfig()], fallback_mode="no_fallback"):
            unparsed.append(row["id"])
    report = dict(
        captured_utc=datetime.now(timezone.utc).isoformat(), status="pre_inference_grader_audit",
        model_outcomes_used=False,
        versions={name: version(name) for name in ("math-verify", "latex2sympy2_extended", "antlr4-python3-runtime", "sympy", "mpmath")},
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        grader_source_sha256=hashlib.sha256(Path("voc_baseline/grading.py").read_bytes()).hexdigest(),
        rows=len(rows), missing_boxed_gold=missing, symbolically_unparsed_gold=unparsed,
        discriminating_cases=results,
        interpretation="All synthetic checks must pass. Parsing a gold surface does not prove it is the correct mathematical answer. Exact-text fallback may support textual gold; unresolved items require explicit pre-outcome handling, not silent removal after scoring.",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    args = p.parse_args()
    r = audit(args.source, args.destination)
    print(json.dumps(dict(status=r["status"], rows=r["rows"], missing=len(r["missing_boxed_gold"]), unparsed=len(r["symbolically_unparsed_gold"]), checks=len(r["discriminating_cases"])), indent=2))
