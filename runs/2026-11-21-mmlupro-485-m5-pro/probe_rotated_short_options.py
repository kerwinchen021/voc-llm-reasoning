"""Measure forced one-letter readouts at entry and after short or repaired drafts."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer
import portable_voc


def block_logits(backend, cases):
    import mlx.core as mx
    lengths = [len(c[0]) for c in cases]
    width = max(lengths)
    assert width <= backend.context_limit
    batch = mx.array([p+[0]*(width-len(p)) for p,_,_ in cases])
    net = backend.model
    hidden = net.model(batch)[mx.arange(len(cases)),mx.array(lengths)-1]
    out = net.model.embed_tokens.as_linear(hidden) if net.args.tie_word_embeddings else net.lm_head(hidden)
    selected = mx.stack([out[i,mx.array(tokens)] for i,(_,tokens,_) in enumerate(cases)]).astype(mx.float32)
    return np.asarray(selected)


def read_choices(b,q,notes):
    values = options(q)
    n = len(values)
    assert n == 4 and len(set(values)) == n
    labels = "ABCD"
    token_ids = [b.encode(" "+letter) for letter in labels]
    assert all(len(x)==1 for x in token_ids)
    cases = []
    for shift in range(n):
        order = [(i+shift)%n for i in range(n)]
        menu = "\n".join(f"{letter}. {values[i]}" for letter,i in zip(labels,order,strict=True))
        txt = stem(q)
        if notes:
            txt += "\n\nDraft notes (may contain errors):\n" + "\n\n".join(notes)
        txt += "\n\nSelect the correct answer. Respond with its letter only.\n"+menu
        prompt = b.prepare_control(txt)+b.encode("Answer:")
        cases.append((prompt,[x[0] for x in token_ids],order))
    scores = block_logits(b,cases)
    rows = []
    for (prompt,tokens,order),logits in zip(cases,scores,strict=True):
        picked = int(logits.argmax())
        rows.append(dict(order=order,logits=logits.tolist(),selected_token=tokens[picked],
                         choice=order[picked],submitted=len(prompt),generated=1))
    return rows


def policy(cases, rotations):
    x = np.zeros(4)
    picked = cases[:rotations]
    for c in picked:
        scores = np.array(c["logits"])
        x[c["order"]] += scores-scores.mean()
        assert c["choice"] == c["order"][int(scores.argmax())]
    return int(x.argmax()),sum(c["generated"] for c in picked),sum(c["submitted"] for c in picked)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    qmodel,plan,_,_,bind = inputs(root,portable_voc.MODEL.parent)
    groups,_ = prepare(root)
    parent = root/"first-short-repair-development"
    audit = read(parent/"AUDIT.json")
    reg0 = checked_batch(parent/"REGISTRATION.json",audit["registration"]) if "registration" in audit else read(parent/"REGISTRATION.json")
    assert reg0["model"]==bind["files"] and reg0["q"]==qmodel.sha256
    folder = root/"short-option-rotation-development"
    folder.mkdir(exist_ok=True)
    registration = folder/"REGISTRATION.json"
    seal = dict(runner=portable_voc.hash_file(Path(__file__)), model=bind["files"], q=qmodel.sha256,
                source=portable_voc.hash_file(parent/"AUDIT.json"),panel="ARC-Challenge",seeds=[103303,103307],
                primary="Compare 4 cyclic positions vs identity for each of entry, paid first draft, and paid first plus repair. Pool raw logits after aligning numeric options. At post-first/repair direct-box states stop; all other states buy readout. Retain all outputs and costs; do not train on target. No formal holdout.")
    backend = None
    totals = defaultdict(Counter)
    receipts = {}
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if registration.exists():
            assert read(registration)==seal
        else:
            atomic(registration,seal)
        for name,batch in sorted(groups["ARC-Challenge"].items()):
            rep = checked_batch(parent/"ARC-Challenge"/name,audit["receipts"]["ARC-Challenge"][name])
            path = folder/name
            if not path.exists():
                if backend is None:
                    backend,_,_ = v60.gate.backend_for(REG,plan)
                draws=[]
                for (p,d,c),rr in zip(batch,rep["rows"],strict=True):
                    assert (p["id"],d["value"],c["seed"])==(rr["id"],rr["first"],rr["seed"])
                    a = rr["repair"]
                    reads = {}; seconds = {}
                    for stage,notes in (("entry",[]),("first",[d["draft"]]),("repair",[d["draft"],a["draft"]] if a else [])):
                        if stage!="entry" and a is None:
                            continue
                        start = perf_counter()
                        reads[stage] = read_choices(backend,p["question"],notes)
                        seconds[stage] = perf_counter()-start
                    draws.append(dict(id=p["id"],seed=c["seed"],readouts=reads,seconds=seconds))
                atomic(path,dict(registration=portable_voc.hash_file(registration),rows=draws))
            saved = read(path)
            assert saved["registration"] == portable_voc.hash_file(registration)
            receipts[name] = portable_voc.hash_file(path)
            for (p,d,c),rr,s in zip(batch,rep["rows"],saved["rows"],strict=True):
                assert (s["id"],s["seed"]) == (c["problem_id"],c["seed"])
                hit = lambda v: int(grade_answer(r"\boxed{"+v+"}",p["answer"],p["grader"]).correct)
                vals = options(p["question"])
                for stage in ("entry","first","repair"):
                    a = rr["repair"]
                    init_gen,init_sub = (0,0) if stage=="entry" else (d["gen"],d["sub"])
                    if stage=="repair" and a:
                        init_gen+=a["gen"];init_sub+=a["sub"]
                    for n in (1,4):
                        g,t = init_gen,init_sub
                        value = d["value"]
                        calls = s["readouts"].get(stage,[])
                        if calls:
                            i,gen,sub = policy(calls,n)
                            value = vals[i];g+=gen;t+=sub
                        stat=totals[f"{stage}/{n}/{c['seed']}"]
                        stat.update(n=1,correct=hit(value),generated=g,total=t+g,
                            original_correct=int(c["correct"]),original_gen=c["output_tokens"],
                            original_total=c["output_tokens"]+c["input_tokens_submitted"],
                            short_correct=hit(d["value"]),repair_correct=hit(a["value"] if a else d["value"]),
                            position_sensitive=int(len({v["choice"] for v in calls})>1))
            print(name,flush=True)
        assert len(receipts)==6 and all(v["n"]==23 for v in totals.values())
        seconds=sum(sum(x["seconds"].values()) for n in receipts for x in read(folder/n)["rows"])
        atomic(folder/"AUDIT.json",dict(independent=False,registration=portable_voc.hash_file(registration),
            receipts=receipts,stats=totals,measured_probe_seconds=seconds,policy_wall_seconds=None,
            scope="Real Qwen3-0.6B Metal forwards, four rotations per measured context in one batch. All calls charge one constrained decoded token plus the full unpadded prompt. The 1-rotation comparator reuses the identity row. Post-draft routes also pay all first/repair inputs and generations including the prior numeric readouts. Timing is combined new probe execution; end-to-end policy wall unmeasured."))
    print([(k,v["correct"],v["generated"],v["total"]) for k,v in sorted(totals.items())])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
