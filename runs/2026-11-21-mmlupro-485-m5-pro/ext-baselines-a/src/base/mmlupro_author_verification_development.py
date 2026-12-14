"""Measure two low-cost recourse actions on the live 432-token truncated states."""

from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_author_cap_development import NAME as PARENT
from mmlupro_bounded_correction import ARMS, CAP, correction
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_route_confirmation import BATCH, REG, options
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "mmlu-author-dev-verification-development"


def compare(seed, before, outcomes, totals):
    primary = before["raw_readout"]["value"]
    verify, restart = (outcomes[arm] for arm in ARMS)
    for label, arm_costs, use in (
        ("verify_all", (verify,), verify),
        ("restart_all", (restart,), restart),
        ("verify_low_margin", (verify,), verify) if before["raw_readout"]["margin"] < .20
            else ("verify_low_margin", (), None),
        ("agree_after_both", (verify,restart), verify if verify["choice"] == restart["choice"] else None),
    ):
        totals[seed][label].update(
            correct_delta=0 if use is None else use["correct"]-before["correct"],
            generated=sum(arm["generated"] for arm in arm_costs),
            submitted=sum(arm["submitted"] for arm in arm_costs),
            attempted=int(bool(arm_costs)),
            answer_changed=int(use is not None and use["choice"] != primary))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    root = root.resolve()
    parent = root / PARENT
    audit_path = parent / "AUDIT.json"
    baseline = read(audit_path)
    prior_state = read(parent / "manifest.json")
    assert (prior_state["status"],prior_state["states"],prior_state["errors"]) == ("complete",192,0)
    assert prior_state["receipts"] == baseline["batches"]
    roster = parent / "cohort.jsonl"
    assert portable_voc.hash_file(roster) == baseline["binding"]["roster_sha256"]
    bank,_ = load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))
    problems = {problem.id:problem for problem in bank}
    official = root / "mmlupro-prompt-batch-independent-fresh"
    reg = official / "REGISTRATION.json"
    frozen = read(reg)
    assert portable_voc.hash_file(reg) == baseline["binding"]["previous_registration"]
    assert all(portable_voc.hash_file(official / name) == digest for name,digest in frozen["artifacts"].items())
    config = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    assert config["original"] == frozen["original"]
    jobs = []
    for name,digest in sorted(baseline["batches"].items()):
        record = checked_receipt(parent / "batches" / name,digest)
        primary = record["arms"]["native432"]
        eligible = [row for row in primary["rows"] if row["executed_path"] == "native_replacement_432"
                    and row["raw_readout"] is not None]
        if eligible:
            jobs.append((name,digest,record["seed"],eligible))
    binding = dict(parent_sha256=portable_voc.hash_file(audit_path),
                   runner_sha256=portable_voc.hash_file(Path(__file__)),
                   actions_sha256=portable_voc.hash_file(Path(correction.__code__.co_filename)),
                   cap=CAP, arms=list(ARMS),
                   scope="Development only. Real independent restarts and proposal checks after the archived 432-token "
                         "truncation. Full-policy metrics replay the measured second-action costs on the same paid "
                         "first arms. End-to-end time requires a new whole-policy run.")
    folder = root / NAME
    receipts = folder / "batches"
    receipts.mkdir(parents=True,exist_ok=True)
    progress = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved = read(progress) if progress.exists() else dict(binding=binding,receipts={},started=utc())
        assert saved["binding"] == binding
        hashes = dict(saved["receipts"])
        if saved.get("status") == "complete":
            assert all(portable_voc.hash_file(receipts / n) == digest for n,digest in hashes.items())
            return
        state = dict(binding=binding,receipts=hashes,status="running",states=0,errors=0,
                     target=sum(len(rows) for _,_,_,rows in jobs),started=saved["started"],updated=utc())
        atomic(progress,state)
        try:
            backend,q,_ = v60.gate.backend_for(REG,config)
            assert q.sha256 == portable_voc.Q_SHA
            scorer = load_score_module(official / frozen["scorer"])
            prompt = backend.prepare("What is two plus three?")
            backend.generate_many([(prompt,24,103329+i,True) for i in range(BATCH)])
            totals = defaultdict(lambda: defaultdict(Counter))
            wall = defaultdict(Counter)
            for i,(name,digest,seed,old) in enumerate(jobs):
                ids = [row["id"] for row in old]
                group = [problems[key] for key in ids]
                expected = dict(ids=ids,seed=seed,source=digest)
                order = ARMS if i%2==0 else ARMS[::-1]
                path = receipts / name
                if path.exists():
                    saved = checked_receipt(path,hashes[name]) if name in hashes else read(path)
                    assert all(saved[k] == value for k,value in expected.items())
                else:
                    assert name not in hashes
                    prior = [dict(accepted=row["answer"]) for row in old]
                    saved = dict(**expected,arms={arm:correction(backend,v60.short,scorer,group,prior,arm,seed)
                                                  for arm in order})
                assert list(saved["arms"]) == list(order)
                for arm in order:
                    records,seconds = saved["arms"][arm]
                    for problem,result in zip(group,records,strict=True):
                        assert result["choice"] in options(problem.question)
                        assert int(grade_answer(r"\boxed{"+result["choice"]+"}",problem.answer,
                                                problem.grader).correct) == result["correct"]
                        assert 0 < result["generated"] <= CAP + max(
                            len(backend.encode(value+"}")) for value in options(problem.question))
                        assert result["submitted"] > 0
                    wall[seed].update({arm:seconds})
                for index,before in enumerate(old):
                    compare(seed,before,{arm:saved["arms"][arm][0][index] for arm in order},totals)
                if not path.exists():
                    atomic(path,saved)
                hashes[name] = portable_voc.hash_file(path)
                state.update(states=state["states"]+len(old),updated=utc())
                atomic(progress,state)
                print(state["states"],state["target"],flush=True)
            assert state["states"] == state["target"] and len(hashes) == len(jobs)
            replay = {}
            for seed,arms in totals.items():
                first = baseline["by_seed"][str(seed)]
                replay[seed] = {}
                for arm,recourse in arms.items():
                    n = first["native432"]["n"]
                    correct = first["native432"]["correct"]+recourse["correct_delta"]
                    generated = first["native432"]["generated"]+recourse["generated"]
                    submitted = first["native432"]["submitted"]+recourse["submitted"]
                    old = first["original70"]
                    replay[seed][arm] = dict(n=n,correct=correct,generated=generated,submitted=submitted,
                        accuracy_delta_pp=100*(correct-old["correct"])/n,
                        generated_saving_pct=100*(1-generated/old["generated"]),
                        total_saving_pct=100*(1-(generated+submitted)/(old["generated"]+old["submitted"])),
                        passes=(correct-old["correct"])*1000>=n and 2*generated<=old["generated"],
                        incremental=dict(recourse))
            atomic(folder / "AUDIT.json",dict(binding=binding,batches=hashes,replay=replay,
                seconds_for_measured_second_actions=wall,independent=False))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(progress,state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
