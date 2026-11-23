"""Recover individual bills for the historical 112-token entry branch."""
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys

import portable_voc
from mmlupro_blind_fusion_live import short_solve, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder=root/"short-option-rotation-development/mmlu-transfer/short-costs";folder.mkdir(exist_ok=True)
    _,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    parent=folder.parent/"ENTRY_PATH_PORTFOLIO.json";subgroups=read(parent)["ledger"]
    conf_file=root/"mmlu-author-dev-entry-native-transfer/SHORT_CONFIDENCE.json";conf=read(conf_file)["records"]
    fallback=root/"mmlu-author-dev-direct-short-fallback";fa=read(fallback/"AUDIT.json")
    seal=dict(runner=portable_voc.hash_file(Path(__file__)),capture_code=portable_voc.hash_file(Path(short_solve.__code__.co_filename)),
        ledger=portable_voc.hash_file(parent),confidence=portable_voc.hash_file(conf_file),model=binding["files"],
        scope="Re-run only the short 112-token entry subgroups in their original order and seed; separately sum per-item draft and readout costs to the original measured path. Recoveries use the actual recorded subset-batch results.")
    reg=folder/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=portable_voc.hash_file(reg);backend=None;receipts={};all_rows={}
    for group,name in zip(("old","fresh"),PANELS):
        source=root/name
        roster={q["id"]:q for q in map(json.loads,(source/"cohort.jsonl").read_text().splitlines())}
        for file,h in sorted(read(source/"metal/manifest.json")["receipts"].items()):
            b=checked_batch(source/"metal/batches"/file,h)
            seed=b["seed"];cand=b["arms"].get("direct_box_fallback")
            base=cand["base"] if cand else b["arms"]["fusion112"]
            selected=[r for r in base["rows"] if r["executed_path"]=="blind_112"]
            if not selected:continue
            preg=cand["fallback"] if cand else None
            if not cand and file in fa["receipts"]:
                d=checked_batch(fallback/"batches"/file,fa["receipts"][file]);assert d["source"]==h
                preg=d["original"]
            recoveries={v["problem_id"]:v for v in preg["rows"]} if preg else {}
            tag=group+"-"+file;save=folder/tag
            if not save.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                data=[roster[r["id"]] for r in selected]
                pairs=[(Problem(q["id"],q["question"],q["answer"],q["grader"]),seed) for q in data]
                start=perf_counter()
                draws=short_solve(backend,scorer_for(backend),v60.short,pairs)
                atomic(save,dict(registration=digest,source=h,draws=draws,ids=[r["id"] for r in selected],seconds=perf_counter()-start))
            capture=read(save);assert capture["registration"]==digest and capture["source"]==h and capture["ids"]==[r["id"] for r in selected]
            receipts[tag]=portable_voc.hash_file(save)
            lines=[]
            for r,x in zip(selected,capture["draws"],strict=True):
                k=r["id"];q=roster[k];v=options(q["question"])[x["choice"]];answer=r"\boxed{"+v+"}"
                assert r["answer"]==answer and grade_answer(answer,q["answer"],q["grader"]).correct==r["correct"]
                direct=x["scores"] is None;key=f"{k}/{seed}";assert direct==(k in recoveries)
                if group=="old":
                    assert conf[key]["direct"]==direct and conf[key]["generated"]==x["draft_generated"]
                gen=x["draft_generated"]+x["generated"];sub=x["draft_submitted"]+x["submitted"]
                rec=recoveries.get(k)
                if rec:assert rec["seed"]==seed
                fg=gen+(rec["output_tokens"] if rec else 0)
                ft=fg+sub+(rec["input_tokens_submitted"] if rec else 0)
                hit=int(rec["correct"] if rec else r["correct"])
                line=dict(group=group,seed=seed,source=tag,direct=direct,
                    short=[int(r["correct"]),gen,gen+sub],fallback=[hit,fg,ft],
                    choice=x["choice"],margin=x["margin"],draft_generated=x["draft_generated"])
                lines.append(line);all_rows[key]=line
            bill=base["policy_paths"]["blind_112"];assert sum(r["short"][1] for r in lines)==bill["generated"]
            assert sum(r["short"][2]-r["short"][1] for r in lines)==bill["submitted"]
            parent_row=subgroups[f"{group}/{file.split('-')[0]}/blind_112/{seed}"]
            assert [sum(r["fallback"][j] for r in lines) for j in range(3)]==[parent_row["correct"],parent_row["generated"],parent_row["generated"]+parent_row["submitted"]]
        print(group,len(all_rows),flush=True)
    atomic(folder/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts,rows=all_rows,
        scope="Per-question short and full direct-box fallback bills sum exactly to the corresponding original subgroups. Non-blind routes excluded. Second-stage fallback answers and costs come from original same-seed subset receipts."))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
