"""Measure a candidate-by-candidate validity probe on the frozen development panel."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from mmlupro_balanced_readout_development import label_logits
from mmlupro_bounded_correction import proposal
from mmlupro_budget_frontier_live import NAME as SWEEP
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import REG, options
import portable_voc


NAME = "mmlupro-cap512-absolute-verifier-development"
TEMPL = "Question:\n{}\n\nProposed numerical answer: {}\nDoes this value answer the question correctly? Answer Yes or No.\nVerdict:"
ALTERNATIVES = ("restart_short", "blind_readout_224")


def candidate_values(row, offered, restart, blind):
    incumbent = proposal(row["accepted"], offered)
    if incumbent is None or (row["answer"] or {}).get("finish_reason") in (None, "length"):
        return None
    values = {"fixed_512":incumbent}
    if restart is not None:
        values["restart_short"] = restart["choice"]
    if blind is not None:
        profile = blind["profiles"]["224"]
        values["blind_readout_224"] = profile["direct_choice"] or profile["readout"]["choice"]
    assert set(values.values()).issubset(offered)
    return values


def measure(backend, letter_tokens, bank, batch, short, blind):
    observations, requests, destinations = [], [], []
    for i, (qid, row, retry, alternate) in enumerate(zip(batch["ids"], batch["arms"]["512"]["rows"],
            short["arms"]["restart_short"][0], blind["rows"], strict=True)):
        problem = bank[qid]
        offered = options(problem.question)
        values = candidate_values(row, offered, retry, alternate)
        observations.append(None if values is None else {"choices":values,"verdicts":{}})
        if values is None:
            continue
        question = stem(problem.question)
        assert question != problem.question
        for value in dict.fromkeys(values.values()):
            requests.append(backend.prepare_control(TEMPL.format(question, value)))
            destinations.append((i, value))
    started = perf_counter()
    for lo in range(0, len(requests), 8):
        subset = requests[lo:lo+8]
        scores = label_logits(backend, subset, letter_tokens)
        assert scores.shape == (len(subset), 2) and np.isfinite(scores).all()
        for (i, value), (yes, no), prompt in zip(destinations[lo:lo+8], scores, subset, strict=True):
            observations[i]["verdicts"][value] = dict(logit_delta=float(yes-no), submitted=len(prompt), generated=1)
    return observations, perf_counter() - started


def area(pairs):
    if not pairs:
        return None
    score, hit = np.asarray(pairs).T
    hit = hit.astype(bool)
    good, bad = int(hit.sum()), int((~hit).sum())
    if not (good and bad):
        return None
    return float((rankdata(score)[hit].sum() - good*(good+1)/2) / (good*bad))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    origin, restarts, blinded = (root / folder for folder in (
        SWEEP, "mmlupro-bounded-correction-development", "mmlupro-blind-restart-development"))
    source = [origin/"AUDIT.json", restarts/"AUDIT.json", blinded/"ACQUISITION.json"]
    control, short, blind = map(read, source)
    stamp = portable_voc.hash_file(REG)
    assert all(item["registration"]["registration"] == stamp for item in (control, short, blind))
    assert control["registration"]["model"] == blind["registration"]["model"] == short["registration"]["model_sha256"] == portable_voc.MODEL_SHA
    assert control["registration"]["q"] == blind["registration"]["q"] == short["registration"]["frozen_q_sha256"] == portable_voc.Q_SHA
    assert all(set(item["batches"]) == set(control["batches"]) for item in (short, blind))
    target = root/NAME
    (target/"batches").mkdir(exist_ok=True, parents=True)
    with (target/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = target/"manifest.json"
        protocol = dict(registration=stamp, model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA,
            runner=portable_voc.hash_file(Path(__file__)), prompt=TEMPL,
            sources={str(p.relative_to(root)):portable_voc.hash_file(p) for p in source})
        state = dict(registration=protocol, status="running", states=0, target=954, errors=0,
                     verdicts=0, started=utc())
        if manifest.exists():
            old = read(manifest)
            assert old["registration"] == protocol
            state["started"] = old["started"]
        atomic(manifest,state)
        try:
            plan = portable_voc.verify_inputs(REG, stamp)
            backend, q, bank = v60.gate.backend_for(REG, plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            tokens = [backend.encode(" " + value) for value in ("Yes","No")]
            assert all(len(v) == 1 for v in tokens) and tokens[0] != tokens[1]
            letter_tokens = [v[0] for v in tokens]
            evidence, diagnostics, observed, hashes = defaultdict(list), defaultdict(Counter), set(), {}
            per_arm = defaultdict(lambda: defaultdict(Counter))
            for name in sorted(control["batches"]):
                paths = [p/"batches"/name for p in (origin, restarts, blinded)]
                expected = [item["batches"][name] for item in (control, short, blind)]
                assert list(map(portable_voc.hash_file, paths)) == expected
                batch, restart, solo = map(read, paths)
                ids, seed = batch["ids"], batch["seed"]
                assert all((x["ids"], x["seed"]) == (ids,seed) for x in (restart,solo))
                saved = target/"batches"/name
                if not saved.exists():
                    rows, wall = measure(backend,letter_tokens,bank,batch,restart,solo)
                    atomic(saved,dict(seed=seed,ids=ids,source_hashes=expected,rows=rows,seconds=wall))
                note = read(saved)
                assert (note["seed"], note["ids"], note["source_hashes"]) == (seed,ids,expected)
                diagnostics[seed]["seconds"] += note["seconds"]
                for qid, row, case, retry, alt in zip(ids,batch["arms"]["512"]["rows"],note["rows"],
                        restart["arms"]["restart_short"][0],solo["rows"],strict=True):
                    assert (qid,seed) not in observed and (row["id"],row["seed"]) == (qid,seed)
                    observed.add((qid,seed))
                    offered = options(bank[qid].question)
                    values = candidate_values(row, offered, retry, alt)
                    assert (case is None) == (values is None)
                    if case is None:
                        continue
                    assert case["choices"] == values and set(case["verdicts"]) == set(values.values())
                    first = case["verdicts"][values["fixed_512"]]
                    old_hit = int(row["correct"])
                    assert old_hit == v60.short.score(bank[qid],r"\boxed{"+values["fixed_512"]+"}")
                    evidence[seed].append((first["logit_delta"],old_hit))
                    count = diagnostics[seed]
                    count.update(covered=1, primary_generated=first["generated"], primary_submitted=first["submitted"],
                        verdicts=len(case["verdicts"]), submitted=sum(x["submitted"] for x in case["verdicts"].values()))
                    for arm in ALTERNATIVES:
                        if arm not in values or values[arm] == values["fixed_512"]:
                            continue
                        candidate = case["verdicts"][values[arm]]
                        hit = int(v60.short.score(bank[qid],r"\boxed{"+values[arm]+"}"))
                        accepted = candidate["logit_delta"] > first["logit_delta"]
                        per_arm[seed][arm].update(disputes=1, gains=int(hit>old_hit), losses=int(hit<old_hit),
                            accepted=int(accepted), accepted_gains=int(accepted and hit>old_hit),
                            accepted_losses=int(accepted and hit<old_hit))
                hashes[name] = portable_voc.hash_file(saved)
                state.update(states=len(observed),verdicts=sum(i["verdicts"] for i in diagnostics.values()),updated=utc())
                atomic(manifest,state)
                print(json.dumps({k:state[k] for k in ("states","verdicts","errors")}),flush=True)
            assert len(observed) == 954 and len(hashes) == 120
            atomic(target/"AUDIT.json",dict(registration=protocol,states=len(observed),batches=hashes,
                primary_verdict={seed:dict(scores=diagnostics[seed],auc=area(evidence[seed])) for seed in evidence},
                pairwise_descriptive=per_arm, scope="On exposed development rows only, physically score one Yes/No "
                "verdict per distinct numerical value, with the other choices and both answers' reasoning withheld. "
                "One generated token is charged for every requested verdict; duplicate answers reuse a score. "
                "Base verdict AUC is descriptive. Dispute counts do not charge the separate action that produced the "
                "alternative, so they are not policy accuracy, savings, or end-to-end timing."))
            state["status"] = "complete"
        except BaseException as err:
            state.update(status="interrupted",errors=1,error=f"{type(err).__name__}: {err}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
