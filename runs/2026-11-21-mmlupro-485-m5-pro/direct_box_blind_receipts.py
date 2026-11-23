"""Strip placeholder judgments at acquisition, then regrade and reconcile on the label holder."""
from copy import deepcopy

from mmlupro_cap512_confirmation_audit import check_arm
from voc_baseline.grading import grade_answer


def prediction_only(value):
    if isinstance(value,dict):
        return {name:prediction_only(child) for name,child in value.items() if name!="correct"}
    if isinstance(value,list):
        return [prediction_only(child) for child in value]
    return value


def regrade_batch(arms,ids,seed,bank,regrade):
    clean=deepcopy(arms)
    direct=clean["candidate"]
    def restore(block,original):
        for row in block["rows"]:
            ref=bank[row["problem_id"] if original else row["id"]]
            text=(row["raw"].get("answer") or {}).get("text","") if original else row["answer"]
            hit=int(grade_answer(text,ref.answer,ref.grader).correct)
            row["correct"]=hit
            if original:row["raw"]["correct"]=bool(hit)
    def score(block,keys,name):
        restore(block,name=="original70")
        return check_arm(block,keys,seed,name,bank,regrade)
    score(clean["original70"],ids,"original70")
    score(direct,ids,"candidate")
    score(direct["base"],ids,"before_fallback")
    selected=[row["id"] for row in direct["rows"] if row["original_fallback"]]
    recovery=direct["fallback"]
    if selected:
        assert recovery is not None
        score(recovery,selected,"original70")
    else:assert recovery is None
    indexed={} if not selected else {r["problem_id"]:r for r in recovery["rows"]}
    for first,final in zip(direct["base"]["rows"],direct["rows"],strict=True):
        assert first["id"]==final["id"] and first["seed"]==final["seed"]==seed
        if final["original_fallback"]:
            assert final["entry_action"]=="blind_112" and first["answer"]==final["first_answer"]
            answer=(indexed[final["id"]]["raw"].get("answer") or {}).get("text","")
        else:answer=first["answer"]
        assert final["answer"]==answer
    for counter in ("generated","submitted"):
        assert direct["base"][counter]==sum(r[counter] for r in direct["base"]["policy_paths"].values())
        assert direct[counter]==direct["base"][counter]+(recovery[counter] if recovery else 0)
    return clean
