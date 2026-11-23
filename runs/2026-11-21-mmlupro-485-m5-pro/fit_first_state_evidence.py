"""Test whether literal numerical evidence in native reasoning improves option ranking."""
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_blind_option_vectors import atomic
from mmlupro_conditional_option_rank import fit
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from probe_first_state_readout import PANELS, THRESHOLDS
from voc_baseline.grading import numeric_value
import portable_voc

LITERAL = re.compile(r"(?<![\w.])[+-]?(?:\\(?:dfrac|tfrac|frac)\s*\{[+-]?\d+\}\s*\{[+-]?\d+\}|\d+\s*/\s*[+-]?\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+)(?!\w)")
RESULT = re.compile(r"(?:=|equals|gives|answer is|result is|we get|we obtain)\s*[$\\(]*$", re.I)


def mentions(text):
    out = []
    for match in LITERAL.finditer(text.replace("−","-")):
        try:
            value = numeric_value(match.group())
        except ValueError:
            continue
        out.append((value, match.end(), bool(RESULT.search(text[max(0,match.start()-24):match.start()]))))
    return out


def features(question, thought, offered):
    observed = mentions(thought)
    copied = {n for n, _, _ in mentions(stem(question))}
    matrix = []
    for option in offered:
        n = numeric_value(option)
        hits = [(end,result) for value,end,result in observed if value==n]
        last = max((p for p,_ in hits),default=0)/max(1,len(thought))
        matrix.append([bool(hits), np.log1p(len(hits)), last, any(r for _,r in hits),
                       n in copied, bool(hits) and n not in copied])
    return np.array(matrix,dtype=float)


def panel(src, parent, tokenizer):
    roster = src/"cohort.jsonl"
    manifest = src/"metal"/"manifest.json"
    assert portable_voc.hash_file(manifest)==parent["manifest_sha256"] and portable_voc.hash_file(roster)==parent["roster_sha256"]
    import json
    bank = {r["id"]:r for r in map(json.loads,roster.read_text().splitlines())}
    rows=[]
    for name, digest in sorted(read(manifest)["receipts"].items()):
        block=checked_batch(src/"metal"/"batches"/name,digest)
        for row in block["arms"]["original70"]["rows"]:
            qid,seed=row["problem_id"],row["seed"]
            s=parent["cases"][f"{qid}/{seed}"]
            p=bank[qid]
            offered=options(p["question"])
            values=[numeric_value(v) for v in offered]
            target=values.index(numeric_value(p["answer"]))
            x=features(p["question"],row["original_state"]["text"],offered)
            lengths=[len(tokenizer.encode(v+"}",add_special_tokens=False).ids) for v in offered]
            assert s["generated"]==lengths[s["choice"]] and int(target==s["choice"])==s["correct"]
            rows.append(dict(id=qid,seed=seed,features={"literal":x},score=np.asarray(s["scores"]),target=target,
                             lengths=lengths,receipt=s))
    return rows


def evaluate(rows, model, threshold):
    by_seed={}
    for row in rows:
        x=row["features"]["literal"]
        z=((x-x.mean(axis=0))/model["scale"]).clip(-8,8)
        scores=row["score"] + z@model["coef"]
        first,second=np.argsort(-scores,kind="stable")[:2]
        early=scores[first]-scores[second]>=threshold
        r=row["receipt"]
        hit=int(first==row["target"]) if early else r["original_correct"]
        gen=r["generated"]+(r["prefix_generated"] if early else r["original_gen"])
        if early and first!=r["choice"]:
            gen+=row["lengths"][first]
        total=gen+r["submitted"]+(r["prefix_submitted"] if early else r["original_sub"])
        s=by_seed.setdefault(str(row["seed"]),Counter())
        s.update(n=1,correct=hit,gen=gen,total=total,control_correct=r["original_correct"],control_gen=r["original_gen"],
                 early=int(early),fixes=int(hit>r["original_correct"]),losses=int(hit<r["original_correct"]))
    return by_seed


def run(root):
    source=root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json"
    prior=read(source)
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    train=panel(root/PANELS[0],prior["old"],tokenizer)
    model=fit(train,"literal",30.)
    table={str(t):evaluate(train,model,t) for t in THRESHOLDS}
    keys=[k for k,rows in table.items() if all(2*r["gen"]<=r["control_gen"] for r in rows.values())]
    def objective(k):
        rows=table[k].values()
        return min(r["correct"]-r["control_correct"] for r in rows),sum(r["correct"] for r in rows),-sum(r["total"] for r in rows)
    selected=max(keys,key=objective)
    test=panel(root/PANELS[1],prior["fresh"],tokenizer)
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
    transfer=evaluate(test,model,float(selected))
    atomic(source.with_name("FIRST_STATE_LITERAL_EVIDENCE.json"),dict(model=model,threshold=selected,training=table,
        transfer=transfer,source_sha256=portable_voc.hash_file(source),runner_sha256=portable_voc.hash_file(Path(__file__)),
        independent=False,scope="Rank fixed normalized model scores with six literal-evidence features: mention, log count, latest relative position, explicit result, presence in question stem, and mentioned-but-absent-from-stem. Ridge strength 30. Train and select margin on first 96-question panel. Evaluate once on the second exposed panel. Charge each changed output suffix. Component replay; no end-to-end timing."))
    print(selected,table[selected],transfer)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
