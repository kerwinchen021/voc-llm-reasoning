"""Compare a prompt-only numeric readout with archived complete development policies."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc

PANELS = ("mmlu-author-dev-blind-fusion-replication", "mmlu-author-unused-direct-fallback")
THRESHOLDS = (None, 0., .05, .1, .2, .4, .8, 1.6)


def measure(backend, problem):
    offered = options(problem.question)
    context = backend.prepare_control(problem.question) + backend.encode("\n\nFinal answer: " + r"\boxed{")
    suffixes = [backend.encode(value + "}") for value in offered]
    record = readout(backend, scorer_for(backend), context, suffixes, offered)
    answer = r"\boxed{" + offered[record["choice"]] + "}"
    correct = grade_answer(answer, problem.answer, problem.grader).correct
    return dict(record, answer=answer, correct=int(correct))


def evaluate(study, backend, old):
    manifest = read(study/"metal"/"manifest.json")
    roster = study/"cohort.jsonl"
    assert manifest["status"] == "complete"
    problems, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
    scores = {}
    for problem in problems:
        start = perf_counter()
        scores[problem.id] = measure(backend, problem)
        scores[problem.id]["seconds"] = perf_counter() - start
    assert len(scores) == len(problems) == 96
    table = {}
    for threshold in (*THRESHOLDS, "alone"):
        by_seed = {}
        for name, digest in manifest["receipts"].items():
            block = checked_batch(study/"metal"/"batches"/name, digest)
            arms = block["arms"]
            base = arms["fusion112"] if old else arms["direct_box_fallback"]["base"]
            control = arms["original70"]
            s = by_seed.setdefault(str(block["seed"]), Counter())
            s.update(n=len(block["ids"]), control_correct=sum(r["correct"] for r in control["rows"]),
                     control_generated=control["generated"], control_total=control["generated"] + control["submitted"])
            if threshold != "alone":
                s.update(generated=base["generated"], submitted=base["submitted"])
            for key, row in zip(block["ids"], base["rows"], strict=True):
                assert key == row["id"]
                rec = scores[key]
                adopt = threshold == "alone" or (threshold is not None and rec["margin"] >= threshold)
                hit = rec["correct"] if adopt else row["correct"]
                s.update(correct=hit, adopted=int(adopt), fixes=int(hit > row["correct"]), losses=int(hit < row["correct"]))
                if threshold is not None:
                    s.update(generated=rec["generated"], submitted=rec["submitted"])
        for s in by_seed.values():
            assert s["n"] == 96
            s["total"] = s["submitted"] + s["generated"]
        table[str(threshold)] = by_seed
    return dict(table=table, measured=scores, roster_sha256=portable_voc.hash_file(roster),
                source_receipts=manifest["receipts"])


def run(root, model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _, plan, _, _, binding = inputs(root, model)
    backend, _, _ = v60.gate.backend_for(REG, plan)
    old = evaluate(root/PANELS[0], backend, True)
    def key(t):
        s = old["table"][str(t)].values()
        return (min(v["correct"] - v["control_correct"] for v in s),
                sum(v["correct"] for v in s), -sum(v["total"] for v in s))
    picked = max((t for t in THRESHOLDS if all(v["generated"]*2 <= v["control_generated"]
                 for v in old["table"][str(t)].values())), key=key)
    fresh = evaluate(root/PANELS[1], backend, False)
    assert old["measured"].keys().isdisjoint(fresh["measured"])
    out = root/PANELS[1]/"metal"/"PROMPT_OPTION_MARGIN.json"
    atomic(out, dict(development=True, model=binding["files"], runner_sha256=portable_voc.hash_file(Path(__file__)),
        selection="Choose highest worst-seed gain on panel one under both generation budgets; break ties by hits then total cost.",
        selected=picked, old=old, fresh=fresh, scope="Each distinct question was scored once on Metal. The prompt score is deterministic and fully charged per seed whenever used. Candidate and control base batches are archived physical runs. Times in measured are the extra component only. Both panels previously exposed for development."))
    for panel in (old, fresh):
        print({t:[v["correct"] for v in s.values()] for t,s in panel["table"].items()}, flush=True)
    print("selected",picked,flush=True)


if __name__ == "__main__":
    run(*(Path(x).resolve() for x in sys.argv[1:]))
