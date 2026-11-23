"""Test a label-free option check and bound answer selection between the two paid outputs."""
from collections import Counter
from pathlib import Path
import json
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer
import portable_voc


def evaluate(root,study,fresh):
    if fresh:
        observed=study/"metal";rec=read(observed/"RECONCILED.json")
        hashes=rec["receipt_hashes"]
        by_seed={k:(v["arms"]["original70"],v["arms"]["direct_box_fallback"]) for k,v in rec["by_seed"].items()}
    else:
        observed=root/"mmlu-author-dev-direct-short-fallback";rec=read(observed/"AUDIT.json")
        hashes=rec["receipts"]
        reference=read(study/"metal"/"RECONCILED.json")
        by_seed={k:(reference["by_seed"][k]["arms"]["original70"],dict(correct=v["policy_correct"])) for k,v in rec["by_seed"].items()}
    bank={r["id"]:r for r in map(json.loads,(study/"cohort.jsonl").read_text().splitlines())}
    states={k:{} for k in by_seed}
    for name,digest in hashes.items():
        batch=checked_receipt(observed/"batches"/name,digest);seed=str(batch["seed"])
        if fresh:
            candidate=batch["arms"]["direct_box_fallback"]
            base=candidate["base"]
            extra=candidate["fallback"]
            if not extra:continue
        else:
            prior=checked_receipt(study/"metal"/"batches"/name,batch["source"])
            base=prior["arms"]["fusion112"];extra=batch["original"]
        first={r["id"]:r for r in base["rows"]}
        for row in extra["rows"]:
            qid=row["problem_id"];ref=bank[qid]
            assert first[qid]["entry_action"]=="blind_112" and qid not in states[seed]
            initial=first[qid]["answer"];answer=(row["raw"].get("answer") or {}).get("text","")
            menu=options(ref["question"]);grade=lambda text,target:bool(grade_answer(text,target,ref["grader"]).correct)
            permitted=any(grade(answer,opt) for opt in menu)
            assert any(grade(initial,opt) for opt in menu)
            assert any(grade(r"\boxed{"+opt+"}",ref["answer"]) for opt in menu)
            a=int(grade(initial,ref["answer"]));b=int(grade(answer,ref["answer"]))
            assert b==row["correct"] and a==first[qid]["correct"] and (permitted or not b)
            states[seed][qid]=(a,b,permitted)
    out={}
    for seed,rows in states.items():
        ref,policy=by_seed[seed];count=Counter()
        for short,full,valid in rows.values():
            count.update(disallowed=int(not valid),saved_by_guard=int(not valid and short>full),lost_by_guard=int(not valid and full>short),
                         either_answer_correct=int(short or full),neither_correct=int(not(short or full)),short_only=int(short>full),full_only=int(full>short))
        count["guard_correct"]=policy["correct"]+count["saved_by_guard"]-count["lost_by_guard"]
        count["ideal_choice_correct"]=policy["correct"]+count["short_only"]
        count["control_correct"]=ref["correct"]
        out[seed]=count
    # The two short answers are deterministic. A route decided before the stochastic fallback must use the same
    # selection in both seeds. Enumerate attainable gain pairs by dynamic programming rather than tuning a rule.
    a,b=states.values();assert set(a)==set(b)
    gains={(0,0)}
    for qid in a:
        x=a[qid][1]-a[qid][0];y=b[qid][1]-b[qid][0]
        gains|={(p+x,q+y) for p,q in gains}
    gaps=[sup["control_correct"]+1-(by_seed[seed][1]["correct"]-sup["full_only"]+sup["short_only"]) for seed,sup in out.items()]
    return dict(by_seed=out,common_questions=len(a),correct_gains_required_over_no_fallback=gaps,
                any_shared_subset_can_pass_accuracy=any(x>=gaps[0] and y>=gaps[1] for x,y in gains),
                source_sha256=portable_voc.hash_file(observed/("RECONCILED.json" if fresh else "AUDIT.json")))


def run(root):
    new=root/"mmlu-author-unused-direct-fallback"
    result=dict(previous=evaluate(root,root/"mmlu-author-dev-blind-fusion-replication",False),
                fresh=evaluate(root,new,True), independent=False,runner_sha256=portable_voc.hash_file(Path(__file__)),
                scope="Guard reuses the direct short answer only when the already-paid fallback matches no offered number under the existing grader. Same inputs and generation as the full candidate. The other bounds use true labels retrospectively and are not deployable performance.")
    atomic(new/"metal"/"ACCEPTANCE_DIAGNOSIS.json",result)
    for panel in ("previous","fresh"):print(panel,result[panel])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
