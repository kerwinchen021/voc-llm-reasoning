"""Use one generation budget for cap-512 continuations and independent corrections."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import prefix_features
from mathbench_transfer_fit import features
from mmlupro_blind_restart import CAPS as BLIND_CAPS
from mmlupro_blind_restart_audit import POLICIES as BLIND_MODES, price
from mmlupro_bounded_correction import proposal
from mmlupro_budget_frontier_live import NAME as BASE_NAME
from mmlupro_cap512_continuation import CAPS, LABELS, MODES, NAME as CONTINUE_NAME, account
from mmlupro_cap512_retry_coverage import NAME as RETRY_COVERAGE
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_two_stage_correction import text_evidence
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import read, recover
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-cap512-joint-routing-development"
INDEPENDENT = ("restart_short", *(f"blind_{mode}_{limit}" for limit in BLIND_CAPS for mode in BLIND_MODES))


def decision_features(item, row, capped):
    offered = options(item["question"])
    numbers = [float(numeric_value(v)) for v in offered]
    early = np.r_[features(item), draft_features(row, numbers)]
    if capped:
        return early, None
    text = (row["answer"] or {}).get("text", "")
    proposed = proposal(row["accepted"], offered)
    later = np.r_[early, prefix_features(row,numbers), text_evidence(text,proposed),
                  (row.get("late_readout") or {}).get("margin",0.)]
    return early, later


def load_panel(root, complete_retries=False, matched_retry_receipts=None):
    folders = [root / name for name in (BASE_NAME, CONTINUE_NAME, "mmlupro-477-route-confirmation",
        "mmlupro-bounded-correction-development", "mmlupro-blind-restart-development")]
    paths = [p / ("ACQUISITION.json" if i == 4 else "AUDIT.json") for i, p in enumerate(folders)]
    sweep, continuation, original, short, blind = map(read, paths)
    sealed = dict(zip((str(p.relative_to(root)) for p in paths), map(portable_voc.hash_file, paths), strict=True))
    assert continuation["registration"]["source"] == sealed[str(paths[0].relative_to(root))]
    assert continuation["registration"]["reference"] == sealed[str(paths[2].relative_to(root))]
    assert short["registration"]["source"] == blind["registration"]["source"] == sweep["registration"]["source"]
    assert short["registration"]["model_sha256"] == blind["registration"]["model"] == portable_voc.MODEL_SHA
    assert short["registration"]["frozen_q_sha256"] == blind["registration"]["q"] == portable_voc.Q_SHA
    state = read(folders[1] / "manifest.json")
    assert (state["status"], state["states"], state["decode_calls"], state["errors"]) == ("complete", 954, 302, 0)
    check = (sweep["batches"], continuation["batches"], original["verified_batches"], short["batches"], blind["batches"])
    assert all(set(c) == set(sweep["batches"]) for c in check)
    supplement = None
    if complete_retries:
        folder = root/RETRY_COVERAGE
        acquisition = folder/"ACQUISITION.json"
        supplement = read(acquisition)
        state = read(folder/"manifest.json")
        assert (state["status"],state["states"],state["new_states"],state["errors"]) == ("complete",954,122,0)
        assert supplement["registration"] == state["registration"]
        assert all(sealed[path] == h for path,h in supplement["registration"]["sources"].items())
        assert set(supplement["batches"]) == set(sweep["batches"])
        sealed[str(acquisition.relative_to(root))] = portable_voc.hash_file(acquisition)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    cohort = {x["id"]:x for x in map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines())}
    folds, seeds, baseline, design, raw_design, ledger, available = [], [], [], [], [], [], []
    seen = {}
    for name in sorted(sweep["batches"]):
        files = [p / "batches" / name for p in folders]
        assert list(map(portable_voc.hash_file, files)) == [c[name] for c in check]
        source, resumed, old, restart, solo = map(read, files)
        ids, seed = source["ids"], source["seed"]
        assert all((x["ids"], x["seed"]) == (ids, seed) for x in (resumed, old, restart, solo))
        acquired = None
        if supplement:
            measured = folder/"batches"/name
            assert portable_voc.hash_file(measured) == supplement["batches"][name]
            acquired = read(measured)
            assert (acquired["ids"],acquired["seed"],acquired["source_hashes"]) == (
                ids,seed,[sweep["batches"][name],short["batches"][name],blind["batches"][name]])
        group = sha256(("draft-action-v1|" + name.split("-", 1)[0]).encode()).digest()[0] % 5
        arm = source["arms"]["512"]
        inputs = [recover(x, tokenizer) for x in arm["rows"]]
        assert sum(inputs) == arm["submitted"]
        for i, (qid, row, ref) in enumerate(zip(ids, arm["rows"], old["arms"]["original70"]["rows"], strict=True)):
            assert (qid, seed) == (row["id"], row["seed"]) == (ref["problem_id"], ref["seed"])
            assert (qid, seed) not in seen and seen.get((qid, next(s for s in SEEDS if s != seed)), group) == group
            seen[qid, seed] = group
            baseline.append((ref["correct"], ref["output_tokens"], ref["output_tokens"] + ref["input_tokens_submitted"]))
            folds.append(group)
            seeds.append(seed)
            base = incumbent(row, None, inputs[i])
            capped = (row["answer"] or {}).get("finish_reason") == "length"
            record, choices = [base], [True]
            for limit in CAPS:
                candidate = resumed["trials"][str(limit)][i]
                assert (candidate is not None) == capped
                record.extend(account(row, candidate, inputs[i]))
                choices.extend([capped] * len(MODES))
            short_restart = restart["arms"]["restart_short"][0][i] if not capped else None
            profile = solo["rows"][i] if not capped else None
            if acquired and qid in acquired["blind"]:
                assert short_restart is not None and profile is None and not capped
                profile = acquired["blind"][qid]
            if matched_retry_receipts is not None and short_restart is not None and profile is not None:
                matched_retry_receipts[qid,seed] = (short_restart,profile["profiles"]["224"])
            choices.append(short_restart is not None)
            record.append((short_restart["correct"], base[1]+short_restart["generated"],
                           base[2]+short_restart["submitted"]) if short_restart else base)
            for limit in BLIND_CAPS:
                for mode in BLIND_MODES:
                    choices.append(profile is not None)
                    record.append(price(profile["profiles"][str(limit)], base, mode) if profile else base)
            ledger.append(record)
            available.append(choices)
            early, later = decision_features(cohort[qid],row,capped)
            raw_design.append(early)
            design.append(later)
    assert len(seen) == 954 and set(folds) == set(range(5))
    later_width = len(next(row for row in design if row is not None))
    design = [row if row is not None else np.r_[early,np.zeros(later_width-len(early))]
              for row,early in zip(design,raw_design,strict=True)]
    arrays = list(map(np.asarray, (design,raw_design,ledger,available,baseline,folds,seeds)))
    return sealed, len(sweep["batches"]), arrays, tuple(seen)


def run(root):
    started = perf_counter()
    sealed, batches, (design, _, ledger, available, baseline, folds, seeds), _ = load_panel(root)
    result = stage_replay((*LABELS, *INDEPENDENT), {"at_available_checkpoint":design},
                          *ledger.transpose(2, 0, 1), available, baseline, folds, seeds)
    target = root / NAME
    target.mkdir(exist_ok=True)
    tmp = target / "AUDIT.next"
    tmp.write_text(json.dumps(dict(states=len(folds), batches=batches, sources=sealed,
        runner_sha256=portable_voc.hash_file(Path(__file__)), seconds=perf_counter()-started, result=result,
        scope="A held-batch replay with the complete fixed-512 cost as incumbent. Capped drafts may resume "
        "instead of their original recovery. Only finished drafts may use independent restarts; their old "
        "traces saw no original draft or accepted answer and are reused only where physically recorded. "
        "Attempts pay all input and output. The cap decision sees only its raw draft. No new end-to-end "
        "time estimate or independent holdout inference."),indent=2)+"\n")
    tmp.replace(target / "AUDIT.json")
    print(json.dumps(result["nested"], indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
