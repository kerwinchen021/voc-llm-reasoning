"""Prospective four-policy run. Keep inference blind and time each complete strategy."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from tokenizers import Tokenizer
import portable_voc
import freeze_abstention_budget as train
from collect_sciq_word_reviews import bind, register
from measure_preanswer_evidence import features, measure
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from run_common_menu_q import natural
from voc_baseline.data import Problem

ARMS = ("original", "learned", "short", "fixed_quota")


def fixed_assignment(ids, programs, learned):
    ordered = sorted(range(len(ids)), key=lambda i: sha256(("abstention-fixed-order/v1/" + ids[i]).encode()).digest())
    eligible = [i for i in ordered if programs[i]["text"]]
    program = set(eligible[:learned.count(2)])
    original = set([i for i in ordered if i not in program][:learned.count(1)])
    return [2 if i in program else int(i in original) for i in range(len(ids))]


def dispatch(arm, b, original, v60, qs, seed, policy, bank, index, tokenizer):
    ids = [q["id"] for q in qs]
    data = {k: {} for k in ids}
    info = {}
    if arm in ("original", "short"):
        codes = [int(arm == "original")] * len(qs)
    else:
        programs, xs, bills = [], [], []
        for q in qs:
            text = q["question"]
            draws = measure(b, text)
            bill = [sum(d["generated"] for d in draws), sum(d["generated"] + d["submitted"] for d in draws)]
            pr = train.proposal(text, bank, index, tokenizer)
            xs.append(train.design(text, features(draws), pr))
            programs.append(pr)
            bills.append(bill)
            data[q["id"]].update(draws=draws, program=pr, bill=bill)
        chosen, forecast, info = train.schedule(policy, xs, bills, programs)
        learned = chosen.tolist()
        codes = learned if arm == "learned" else fixed_assignment(ids, programs, learned)
        assert sorted(codes) == sorted(learned)
        for k, row in zip(ids, forecast.tolist(), strict=True):
            data[k]["learned_forecast"] = row
    shorts, originals = [], []
    for q, code in zip(qs, codes, strict=True):
        k = q["id"]
        data[k]["code"] = code
        if code == 0:
            shorts.append((q, 1))
        elif code == 1:
            originals.append((Problem(k, q["question"], "-987654321", q["grader"]), seed))
        else:
            assert data[k]["program"]["text"]
    if shorts:
        for k, row in natural(b, shorts, seed).items():
            data[k]["result"] = row
    if originals:
        for row in baseline(b, original, v60, originals)["rows"]:
            data[row["problem_id"]]["result"] = dict(action=3, raw=row)
    return data, info


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _, original, plan, _ = bind(root)
    study = root / train.ROOT / train.REL / "common-menu/program-check/prospective-budget32"
    out = study / "live"
    out.mkdir(exist_ok=True)
    model = read(study / "FROZEN.json")
    reg = read(study / "REGISTRATION.json")
    assert hash_file(train.MATHQA) == model["source_hash"]
    assert hash_file(study / "REGISTRATION.json") == model["registration"]
    assert hash_file(Path(train.__file__)) == reg["runner"]
    deps = [natural, baseline, measure, features, train.program.propose]
    seal = register(out / "REGISTRATION.json", dict(
        frozen=hash_file(study / "FROZEN.json"), runner=hash_file(Path(__file__)),
        dependencies={f.__name__:hash_file(Path(f.__code__.co_filename)) for f in deps},
        original=original.sha256, arms=list(ARMS), batch=8, seeds=list(train.SEEDS),
        plan="Four measured arms with counterbalanced order. Fixed quota independently reruns the paid observations and derives identical quotas, assigns by SHA256(abstention-fixed-order/v1/ + id); eligible programs first. Offline 100000 seed-common random allocations retain each batch's exact quotas and program eligibility; compare those within 2.5% of replayed learned generated and total token counts on BOTH seeds. Report actual separately. Model/index load and disk I/O excluded; observations, CPU program lookup, allocation and generation timed."))
    with ZipFile(train.MATHQA) as z:
        author = json.loads(z.read("train.json"))
    tick = perf_counter()
    bank, index = train.bank_index(author, model["program_bank_ids"])
    tokenizer = Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    setup = perf_counter() - tick
    qs = [{k:q[k] for k in ("id", "question", "grader")} for q in (train.question(author,k) for k in reg["ids"])]
    b = None
    for block in range(4):
        for j, seed in enumerate(train.SEEDS):
            shift = (block + 2*j) % 4
            for arm in ARMS[shift:] + ARMS[:shift]:
                path = out / f"{block}-{seed}-{arm}.json"
                if path.exists():
                    assert read(path)["registration"] == seal
                    continue
                if b is None:
                    b, _, _ = v60.gate.backend_for(REG, plan)
                tick = perf_counter()
                rows, decision = dispatch(arm,b,original,v60,qs[8*block:8*(block+1)],seed,model["model"],bank,index,tokenizer)
                elapsed = perf_counter()-tick
                atomic(path, dict(registration=seal, rows=rows, decision=decision, seconds=elapsed, cpu_index_setup_seconds=setup))
                print(path.name, round(elapsed,2), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    with (root / "short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)
