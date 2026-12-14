"""Score numerical choices before the frozen Q acts on the original native checkpoint."""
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
from probe_prompt_option_margin import PANELS
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc

THRESHOLDS = (0., .05, .1, .2, .3, .4, .6, .8, 1., 1.6)


def collect(src, backend, short):
    from voc_controller.state import State
    manifest = read(src/"metal"/"manifest.json")
    roster = src/"cohort.jsonl"
    data, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
    bank = {p.id:p for p in data}
    assert manifest["status"] == "complete" and len(bank)==96
    cases = {}
    for name, digest in sorted(manifest["receipts"].items()):
        block = checked_batch(src/"metal"/"batches"/name,digest)
        original = block["arms"]["original70"]
        assert sum(r["output_tokens"] for r in original["rows"]) == original["generated"]
        assert sum(r["input_tokens_submitted"] for r in original["rows"]) == original["submitted"]
        for row in original["rows"]:
            qid=row["problem_id"]
            state=State.from_dict(row["original_state"])
            assert qid==state.problem_id and state.finish_reason in ("length","think_end")
            assert row["ledger"]["prefix"]==len(state.reasoning) and len(state.reasoning)<=256
            p=bank[qid]
            offered=options(p.question)
            start=perf_counter()
            prompt=short.complete_state_input(backend,state)+backend.encode("\n\nFinal answer: "+r"\boxed{")
            score=readout(backend,scorer_for(backend),prompt,[backend.encode(v+"}") for v in offered],offered)
            elapsed=perf_counter()-start
            answer=r"\boxed{"+offered[score["choice"]]+"}"
            cases[f"{qid}/{row['seed']}"]=dict(score,seed=row["seed"],answer=answer,correct=int(short.score(p,answer)),
                original_correct=int(row["correct"]),original_gen=row["output_tokens"],original_sub=row["input_tokens_submitted"],
                prefix_generated=len(state.reasoning),prefix_submitted=len(state.prompt),score_seconds=elapsed)
    assert len(cases)==192
    table={}
    for t in THRESHOLDS:
        by_seed={}
        for r in cases.values():
            early=r["margin"]>=t
            s=by_seed.setdefault(str(r["seed"]),Counter())
            hit=r["correct"] if early else r["original_correct"]
            gen=r["generated"]+(r["prefix_generated"] if early else r["original_gen"])
            sub=r["submitted"]+(r["prefix_submitted"] if early else r["original_sub"])
            s.update(n=1,correct=hit,gen=gen,total=gen+sub,control_correct=r["original_correct"],
                     control_gen=r["original_gen"],control_total=r["original_gen"]+r["original_sub"],
                     early=int(early),fixes=int(hit>r["original_correct"]),losses=int(hit<r["original_correct"]))
        table[str(t)]=by_seed
    return dict(cases=cases,table=table,manifest_sha256=portable_voc.hash_file(src/"metal"/"manifest.json"),
                roster_sha256=portable_voc.hash_file(roster))


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,plan,_,_,binding=inputs(root,model)
    backend,_,_=v60.gate.backend_for(REG,plan)
    old=collect(root/PANELS[0],backend,v60.short)
    eligible={k for k,rows in old["table"].items() if all(2*r["gen"]<=r["control_gen"] for r in rows.values())}
    def objective(t):
        rows=old["table"][t].values()
        return (min(r["correct"]-r["control_correct"] for r in rows),sum(r["correct"] for r in rows),-sum(r["total"] for r in rows),float(t))
    chosen=max(eligible,key=objective)
    fresh=collect(root/PANELS[1],backend,v60.short)
    atomic(root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json",dict(old=old,fresh=fresh,selected=chosen,
           model=binding["files"],original_q=binding["original_q"],independent=False,runner_sha256=portable_voc.hash_file(Path(__file__)),
           scope="Physical option scoring on archived, per-seed Original70 pre-action checkpoints up to 256 native tokens. Conditional policy replays the same retained checkpoint for the original Q branch, with the full option-readout cost charged on both branches. Per-seed bills exclude no attempted readouts. No measured end-to-end time for the composed policy."))
    for panel in (old,fresh):
        print(chosen,panel["table"][chosen],flush=True)


if __name__=="__main__":
    run(*(Path(x).resolve() for x in sys.argv[1:]))
