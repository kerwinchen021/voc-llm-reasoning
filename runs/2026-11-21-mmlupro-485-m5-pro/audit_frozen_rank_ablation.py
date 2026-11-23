"""Measure the incremental contribution of short solving on frozen development receipts."""

from collections import Counter
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer
import portable_voc


def run(source, device, model):
    seal_file = source/"REGISTRATION.json"
    seal = read(seal_file)
    rule = BlindFusion(seal)
    roster = source/"cohort.jsonl"
    assert portable_voc.hash_file(roster)==seal["roster_sha256"]
    import json
    bank = {row["id"]:row for row in map(json.loads,roster.read_text().splitlines())}
    manifest_file = device/"manifest.json"
    manifest = read(manifest_file)
    assert manifest["binding"]["source_registration"]==portable_voc.hash_file(seal_file)
    assert manifest["status"] in ("partial","complete") and manifest["errors"]==0
    tokenizer_file = model/"tokenizer.json"
    assert portable_voc.hash_file(tokenizer_file)==manifest["binding"]["files"]["tokenizer.json"]
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    result = {}
    seen = set()
    for group, ids in enumerate(seal["plan"]["groups"]):
        for seed in seal["plan"]["seed"]:
            name = f"{group:03d}-{seed}.json"
            if name not in manifest["receipts"]:
                continue
            block = checked_receipt(device/"batches"/name,manifest["receipts"][name])
            assert (block["ids"],block["seed"],block["binding"])==(ids,seed,manifest["binding"])
            seen.add(name)
            arm = block["arms"]["fusion112"]
            totals = result.setdefault(seed,Counter())
            totals.update(generated=arm["generated"],submitted=arm["submitted"])
            for qid, row in zip(ids,arm["rows"],strict=True):
                assert row["id"]==qid and row["seed"]==seed
                item = bank[qid]
                correct = int(grade_answer(row["answer"],item["answer"],item["grader"]).correct)
                assert correct == row["correct"]
                totals.update(n=1,full_correct=correct,rank_only_correct=correct)
                detail = row.get("fusion")
                if detail is None:
                    continue
                options = detail["options"]
                token_counts = [len(tokenizer.encode(value+"}",add_special_tokens=False).ids) for value in options]
                initial = detail["initial"]
                features, first, gate = rule.first(options,initial["scores"],token_counts)
                short = detail["short"]
                assert gate == (short is not None)
                if short is None:
                    assert first==detail["chosen"]
                    continue
                final = rule.after_short(initial["scores"],features,short)
                assert final==detail["chosen"] and row["answer"]==r"\boxed{"+options[final]+"}"
                rank_hit = int(grade_answer(r"\boxed{"+options[first]+"}",item["answer"],item["grader"]).correct)
                rank_emit = token_counts[first] if first!=initial["choice"] else 0
                totals.update(short_starts=1,short_changed=int(final!=first),short_corrected=int(correct>rank_hit),
                              short_regressed=int(correct<rank_hit), rank_only_correct=rank_hit-correct,
                              short_extra_generated=short["draft_generated"]+short["generated"]+detail["final_generated"]-rank_emit,
                              short_extra_submitted=short["draft_submitted"]+short["submitted"])
    assert seen==set(manifest["receipts"]) and sum(row["n"] for row in result.values())==manifest["states"]
    for stats in result.values():
        assert stats["full_correct"]-stats["rank_only_correct"]==stats["short_corrected"]-stats["short_regressed"]
        stats["rank_only_generated"]=stats["generated"]-stats["short_extra_generated"]
        stats["rank_only_submitted"]=stats["submitted"]-stats["short_extra_submitted"]
    report=dict(by_seed=result,complete=manifest["status"]=="complete",states=manifest["states"],independent=False,
                registration_sha256=portable_voc.hash_file(seal_file),manifest_sha256=portable_voc.hash_file(manifest_file),
                runner_sha256=portable_voc.hash_file(Path(__file__)),
                scope="Freeze the entry route and first-stage option scores. Replay withholding the 112-token "
                      "branch and charge the first-stage selected answer. Wall time for this ablation is unmeasured.")
    atomic(device/"RANK_ONLY_ABLATION.json",report)
    print(result)


if __name__=="__main__":
    run(*(Path(value).resolve() for value in sys.argv[1:]))
