"""Decompose frozen development gains and their sensitivity to physical batch membership."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_option_rank_transfer import source_cases, target_cases
from mmlupro_rank_across_legacy_panels import legacy_cases
from mmlupro_blind_option_fusion import attach, outcome
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    directory = root/"mmlu-author-dev-blind-fusion-cross-source"
    reference = directory/"AUDIT.json"
    reproduction = read(reference)["experiments"]["112"]
    protocol = root/"mmlu-author-dev-blind-fusion-replication"/"REGISTRATION.json"
    rule = BlindFusion(read(protocol))
    data = root/"mmlu-author-dev-cap432-live"
    captured = root/"mmlupro-blind-option-vectors"/"AUDIT.json"
    observations = read(captured)["cases"]
    archive = read(data/"AUDIT.json")
    cases, _, _ = target_cases(root,Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json"))))
    ranked = {}
    for row in cases:
        key = f'{row["id"]}/{row["seed"]}'
        result = reproduction["target_picks"][key]
        evidence = observations[key]
        features, first, trigger = rule.first(evidence["options"],row["score"],row["count"])
        final = rule.after_short(row["score"],features,evidence["profiles"]["112"]) if trigger else first
        assert final == result["option"] and trigger == (result["action"]=="112")
        raw = row["old"]
        ranked[key] = dict(first=int(first==row["target"]),final=int(final==row["target"]),trigger=int(trigger),
            switch=int(final!=first),extra_generated=result["output"]+(row["count"][final] if final!=raw else 0),
            extra_submitted=result["input"],rank_only_generated=row["count"][first] if first!=raw else 0)
    seeds = (103303,103307)
    grid, details = [], {seed:Counter() for seed in seeds}
    names = set()
    for group in range(12):
        both, same_ids = [], None
        for seed in seeds:
            name = f"{group:03d}-{seed}.json"
            block = checked_receipt(data/"batches"/name,archive["batches"][name])
            names.add(name)
            assert block["seed"]==seed and len(block["ids"])==8
            if same_ids is not None:
                assert same_ids==block["ids"]
            same_ids = block["ids"]
            original, native = (block["arms"][name] for name in ("original70","native432"))
            point = Counter(n=8, original_generated=original["generated"], full_generated=native["generated"],
                rank_generated=native["generated"], original_submitted=original["submitted"], full_submitted=native["submitted"])
            for key, old, raw in zip(block["ids"],original["rows"],native["rows"],strict=True):
                assert key == old["problem_id"] == raw["id"]
                case = ranked.get(f"{key}/{seed}")
                first = raw["correct"] if case is None else case["first"]
                final = raw["correct"] if case is None else case["final"]
                point.update(original_correct=old["correct"],raw_correct=raw["correct"],rank_correct=first,
                             full_correct=final, corrected=int(final>old["correct"]),regressed=int(final<old["correct"]))
                if case:
                    point.update(short_starts=case["trigger"],short_changes=case["switch"],
                        full_generated=case["extra_generated"],rank_generated=case["rank_only_generated"],
                        full_submitted=case["extra_submitted"])
            details[seed].update(point)
            both.append(point)
        grid.append(both)
    assert names == set(archive["batches"])
    count = len(grid)
    draws = np.random.default_rng(103313).multinomial(count,[1/count]*count,size=20000)
    report = {}
    joint_pass = np.ones(len(draws),dtype=bool)
    for i, seed in enumerate(seeds):
        totals = details[seed]
        target = reproduction["target"][str(seed)]
        assert (totals["full_correct"],totals["full_generated"],totals["full_submitted"]) == (
                target["correct"],target["generated"],target["submitted"])
        gains = np.array([g[i]["full_correct"]-g[i]["original_correct"] for g in grid])
        slack = np.array([g[i]["original_generated"]-2*g[i]["full_generated"] for g in grid])
        accel = draws @ slack >= 0
        acc = draws @ gains
        joint_pass &= (acc*1000>=totals["n"]) & accel
        leave_gains = gains.sum()-gains
        leave_budget = slack.sum()-slack
        report[seed] = dict(totals=totals, net_accuracy_gain_by_batch=gains.tolist(),
            min_max_gain_after_omitting_one_batch=[int(leave_gains.min()),int(leave_gains.max())],
            left_out_batches_passing_both=np.flatnonzero((leave_gains*1000>=totals["n"]-8)&(leave_budget>=0)).tolist(),
            paired_accuracy_delta_pp_ci95=np.quantile(100*acc/totals["n"],[.025,.975]).tolist(),
            short_solve_net_correct=totals["full_correct"]-totals["rank_correct"],
            short_solve_incremental_generated=totals["full_generated"]-totals["rank_generated"])
    result=dict(independent=False,subjects=96,batch_size=8,batches=count,seeds=list(seeds),
        both_seed_gate_resample_fraction=float(joint_pass.mean()),by_seed=report,
        source_sha256={str(path.relative_to(root)):portable_voc.hash_file(path) for path in
                       (reference,protocol,captured,data/"AUDIT.json")},
        scope="Exposed development replay. Compare identical fitted weights with the 112-token stage disabled. "
              "Use the same paired physical batch draws for both seeds. Intervals and resampled pass "
              "frequencies describe sensitivity on this panel after configuration selection.")
    fitted = read(protocol)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    held = {}
    for name, other, loader, score_file in (
        ("477","485",source_cases,captured),
        ("485","477",legacy_cases,root/"mmlupro-legacy485-blind-option-vectors"/"AUDIT.json"),
    ):
        rows, costs, _ = loader(root,tokenizer)
        records = read(score_file)["cases"]
        model = BlindFusion(dict(fitted,rule={other:fitted["rule"][other]}))
        rank_picks, paid_picks = [], []
        for row in rows:
            record = records[f'{row["id"]}/{row["seed"]}']
            attach(row,record)
            features, first, start = model.first(record["options"],row["score"],row["count"])
            rank_picks.append((first,0,0,"first"))
            if start:
                early, draft = record["profiles"]["112"], record["draft"]["112"]
                pick = model.after_short(row["score"],features,early)
                paid_picks.append((pick,early["generated"]+draft["draft_generated"],
                                   early["submitted"]+draft["draft_submitted"],"112"))
            else:
                paid_picks.append(rank_picks[-1])
        full, ablated = (outcome(rows,costs,choices) for choices in (paid_picks,rank_picks))
        assert {str(k):v for k,v in full.items()} == reproduction["source_holdouts"][name]
        held[name] = {seed:dict(complete=full[seed],rank_only=ablated[seed],
            short_net_correct=full[seed]["correct"]-ablated[seed]["correct"],
            short_extra_generated=full[seed]["generated"]-ablated[seed]["generated"]) for seed in full}
        result["source_sha256"][str(score_file.relative_to(root))] = portable_voc.hash_file(score_file)
    result["held_source_ablation"] = held
    result["runner_sha256"] = portable_voc.hash_file(Path(__file__))
    atomic(directory/"BATCH_SENSITIVITY.json",result)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
