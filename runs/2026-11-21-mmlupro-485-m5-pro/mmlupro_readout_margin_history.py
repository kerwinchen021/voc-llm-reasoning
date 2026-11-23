"""Audit the cost of a low-margin continuation on the archived development paths."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_near_cap_readout import NAME as SOURCE, prefix_rows
from mmlupro_v60_submitted_audit import read
import portable_voc


THRESHOLD = .20


def add(total, row):
    correct, generated, submitted = row
    total.update(n=1, correct=correct, generated=generated, submitted=submitted)


def report(root):
    source_dir = root / SOURCE
    proof_file = source_dir / "AUDIT.json"
    proof = read(proof_file)
    manifest = read(source_dir / "manifest.json")
    assert (manifest["status"], manifest["states"], manifest["errors"]) == ("complete", 1924, 0)
    assert manifest["registration"] == proof["registration"] and len(proof["batches"]) == 242
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(tokenizer_path) == proof["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    panels = {}
    for cohort in ("477", "485"):
        source, problems, seeds, batches = controls(root, cohort)
        assert source == proof["registration"]["sources"][cohort]
        totals = {seed: defaultdict(Counter) for seed in seeds}
        for name, ids, seed, _, full, baseline in batches:
            relative = f"{cohort}/{name}"
            batch = checked_batch(source_dir / relative, proof["batches"][relative])
            payload = sha256(json.dumps(full["rows"], sort_keys=True).encode()).hexdigest()
            assert (batch["ids"], batch["seed"], batch["source"]) == (ids, seed, payload)
            early = prefix_rows(full["rows"], 432, tokenizer)
            verified = reconcile(full, tokenizer)
            stat = totals[seed]
            for key, prefix, paid, old, long in zip(
                    ids, early, batch["arms"]["432"]["rows"], baseline["rows"], verified, strict=True):
                assert (prefix["id"], prefix["seed"]) == (key, seed)
                assert (old["problem_id"], old["seed"]) == (key, seed)
                assert (paid is not None) == ((prefix["answer"] or {}).get("finish_reason") == "length")
                direct = guarded = long
                if paid is not None:
                    check_receipt(paid, request_budget(prefix, problems[key], tokenizer), problems[key])
                    direct = (paid["correct"], paid["base_out"] + paid["generated"],
                              paid["base_in"] + paid["submitted"])
                    guarded = direct
                    if paid["margin"] < THRESHOLD:
                        stat["extra_continuations"].update(n=1, corrected=int(long[0] > direct[0]),
                                                          regressed=int(long[0] < direct[0]))
                        guarded = (long[0], long[1] + paid["generated"], long[2] + paid["submitted"])
                add(stat["original70"], (old["correct"], old["output_tokens"], old["input_tokens_submitted"]))
                add(stat["fixed512"], long)
                add(stat["direct432"], direct)
                add(stat["guard432"], guarded)
            assert set(batch["arms"]) == {"432", "448"}
        for seed, arms in totals.items():
            expected = proof["by_seed"][str(seed)]["direct_432"]
            assert arms["direct432"]["n"] == int(cohort)
            assert all(arms["direct432"][key] == expected[key] for key in ("correct", "generated", "submitted"))
        panels[cohort] = totals
    target = root / "mmlupro-readout-margin-history-development"
    target.mkdir(exist_ok=True)
    audit = dict(readout_proof_sha256=portable_voc.hash_file(proof_file),
                 runner_sha256=portable_voc.hash_file(Path(__file__)), margin_threshold=THRESHOLD,
                 panels=panels, model_run=False,
                 scope="Archive-only development replay. Guard rule chosen from the separate 32-question probe. "
                       "When the initial readout has low margin, use the archived full result and add the "
                       "already executed readout charges. Assumes exact continuation from the paid prefix. "
                       "Submitted context and wall time for a real separately scheduled resume require fresh measurement.")
    file = target / "AUDIT.json"
    staging = file.with_suffix(".next")
    staging.write_text(json.dumps(audit, indent=2) + "\n")
    staging.replace(file)
    for cohort, by_seed in panels.items():
        for seed, rows in by_seed.items():
            original, direct, guard = (rows[k] for k in ("original70", "direct432", "guard432"))
            print(cohort, seed, "correct", original["correct"], direct["correct"], guard["correct"],
                  "generated savings", round(100*(1-direct["generated"]/original["generated"]), 3),
                  round(100*(1-guard["generated"]/original["generated"]), 3),
                  "changed", dict(rows["extra_continuations"]))


if __name__ == "__main__":
    portable_voc.bridge()
    report(Path(sys.argv[1]).resolve())
