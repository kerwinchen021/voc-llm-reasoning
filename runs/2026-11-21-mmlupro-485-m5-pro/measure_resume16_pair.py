"""Measure a balanced two-option decision on archived short reasoning, on 32 training questions."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind, register
from combine_native_rotation_evidence import centered, evidence
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_rotated_short_options import block_logits
from stage_range_training import ROOT, lines
from voc_baseline.grading import grade_answer


def measure(b, q, early, cap, extended, bias):
    n = early["native"]
    seq = n["state"]["reasoning"]
    if cap:
        seq = seq[:-1] + [extended["ordinary"]] + extended["suffix"][:cap["kept"]-1]
    ro = cap["readout"] if cap else n["readout"]
    incumbent = cap["choice"] if cap else early["i"]
    ranking = centered(ro["scores"]) + evidence(early["entry"], bias)
    ranking[incumbent] = -np.inf
    rival = int(ranking.argmax())
    vals = options(q["question"])
    notes = b.tokenizer.decode(seq, skip_special_tokens=True)
    tokens = [b.encode(" "+letter) for letter in "AB"]
    assert all(len(t)==1 for t in tokens)
    cases = []
    for a, c in [(incumbent,rival),(rival,incumbent)]:
        prompt = (q["question"]+"\n\nPartial reasoning:\n"+notes+
                  "\n\nCompare the following two candidate answers using the question and reasoning. "
                  "Which is better supported? Respond with the letter only."
                  +f"\nA. {vals[a]}\nB. {vals[c]}")
        cases.append((b.prepare_control(prompt)+b.encode("Answer:"), [t[0] for t in tokens], [a,c]))
    scores = block_logits(b, cases)
    votes = [case[2][int(score.argmax())] for case, score in zip(cases, scores, strict=True)]
    # Only overrule the deployed answer when both opposite letter orderings favor the rival.
    choice = rival if votes==[rival,rival] else incumbent
    return dict(incumbent=incumbent, rival=rival, votes=votes, choice=choice, logits=scores.tolist(),
                submitted=sum(len(case[0]) for case in cases), generated=2,
                emit_if_changed=len(b.encode(vals[choice]+"}")) if choice!=incumbent else 0)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _, qmodel, plan, model = bind(root)
    folder = root/ROOT/"range-training-mixed"
    out = folder/"pair-read"
    out.mkdir(exist_ok=True)
    archive = read(folder/"actions/MATRIX.json")
    questions = {q["id"]:q for q in lines(folder/"training.jsonl")}
    bias = np.asarray(model["position_bias"])
    reg = register(out/"REGISTRATION.json", dict(runner=hash_file(Path(__file__)), q=qmodel.sha256,
        source=hash_file(folder/"actions/MATRIX.json"), roster=hash_file(folder/"training.jsonl"),
        rule="All 32 mixed-source training questions, both seeds. Compare incumbent to highest alternative on standardized numeric plus aligned entry scores. Present both orders with original question and actual short reasoning; replace only on unanimous rival. Count both full prompts and letter reads plus replacement numeric emission. Expand only if net correct increases on both seeds."))
    backend = None
    receipts = {}
    by_seed = {}
    for name, digest in sorted(archive["receipts"].items()):
        batch = checked_batch(folder/"actions"/name, digest)
        file = out/name
        if not file.exists():
            if backend is None:
                backend, _, _ = v60.gate.backend_for(REG, plan)
            predictions = {}
            start = perf_counter()
            for e in batch["early"]:
                k = e["id"]
                predictions[k] = measure(backend, questions[k], e, batch["capped"].get(k), batch["extended"].get(k), bias)
            atomic(file, dict(registration=reg, source=digest, rows=predictions, seconds=perf_counter()-start))
        raw = read(file)
        assert raw["registration"] == reg and raw["source"]==digest
        receipts[name] = hash_file(file)
        for e in batch["early"]:
            k, seed = e["id"], str(e["seed"])
            q = questions[k]
            item = raw["rows"][k]
            hit = [int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct) for v in options(q["question"])]
            old, gen, total = archive["matrix"][k][seed][1]
            assert old == hit[item["incumbent"]]
            cand = hit[item["choice"]]
            inc = item["generated"]+item["emit_if_changed"]
            by_seed.setdefault(seed,Counter()).update(n=1, old=old, correct=cand, fixed=int(old<cand), spoiled=int(cand<old),
                changed=int(item["incumbent"]!=item["choice"]), shortlist_has_gold=int(bool(old or hit[item["rival"]])),
                generated_old=gen, generated_new=gen+inc,total_old=total,total_new=total+inc+item["submitted"])
        by_seed[seed]["additional_seconds"] += raw["seconds"]
    assert all(v["n"]==32 for v in by_seed.values())
    eligible = all(v["correct"]>v["old"] for v in by_seed.values())
    atomic(out/"AUDIT.json",dict(registration=reg,training_only=True,independent=False,receipts=receipts,
                                by_seed=by_seed,eligible=eligible))
    print(by_seed, "eligible", eligible)


if __name__=="__main__":
    root = Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
