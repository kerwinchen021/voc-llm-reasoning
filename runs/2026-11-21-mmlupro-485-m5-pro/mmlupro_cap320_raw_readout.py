"""Score the numerical choices from the actual token prefix at answer token 320."""

import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_cap384_raw_readout import check_receipt, request_budget, tally
from mmlupro_cap512_raw_readout import measure
from mmlupro_initial_cap_checkpoint import FRONTIER, checked_batch, checkpoint, controls, native_state, reconcile
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


CAP = 320
NAME = "mmlupro-cap320-raw-readout"
STATE_COUNTS = {"477":(954,372),"485":(970,623)}


def anchored_rows(earlier, short, long, tokenizer):
    if earlier is not None:
        assert len(earlier["rows"])==len(short["rows"])
        early_rows = earlier["rows"]
    else:
        early_rows = [None]*len(short["rows"])
    for a,b,c in zip(early_rows,short["rows"],long["rows"],strict=True):
        checkpoint(b,c)
        final = b["answer"]
        if a is None:
            a = {key:b[key] for key in ("id","seed","state","answer")}
            if final is not None and len(final["token_ids"])>CAP:
                tokens = final["token_ids"][:CAP]
                a["answer"] = dict(token_ids=tokens,finish_reason="length",
                                   text=tokenizer.decode(tokens,skip_special_tokens=True))
        assert (a["id"],a["seed"],native_state(a))==(b["id"],b["seed"],native_state(b))
        draft = a["answer"]
        assert (draft is None)==(final is None)
        if draft is not None:
            tokens = draft["token_ids"]
            assert tokens==final["token_ids"][:len(tokens)] and len(tokens)<=CAP
            if draft["finish_reason"]=="length":
                assert len(tokens)==CAP
            else:
                assert tokens==final["token_ids"] and draft["finish_reason"]==final["finish_reason"]
        yield a


def input_batches(root, study, batches, tokenizer):
    frontier = root/FRONTIER
    acquired = read(frontier/"AUDIT.json") if study=="477" else None
    for name,ids,seed,short,long,old in batches:
        earlier = None
        if acquired is not None:
            saved = checked_batch(frontier/"batches"/name,acquired["batches"][name])
            assert (saved["ids"],saved["seed"])==(ids,seed)
            earlier = saved["arms"][str(CAP)]
        rows = list(anchored_rows(earlier,short,long,tokenizer))
        assert [(row["id"],row["seed"]) for row in rows]==[(qid,seed) for qid in ids]
        signature = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        yield name,ids,seed,rows,signature,earlier,short,old


def run(root, study, audit_only):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,questions,seeds,batches = controls(root,study)
    expected_states,expected_calls = STATE_COUNTS[study]
    registration = REG if study=="477" else portable_voc.CROSS
    seal = portable_voc.hash_file(registration)
    plan = portable_voc.verify_inputs(registration,seal)
    scorer_path = portable_voc.source_path(portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))["scorer_path"])
    assert set(plan["ids"])==set(questions) and tuple(plan["seeds"])==tuple(seeds)
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    provenance = dict(study=study,cap=CAP,registration=seal,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        sources=sources,tokenizer=portable_voc.hash_file(tokenizer_path),scorer=portable_voc.hash_file(scorer_path),
        runner=portable_voc.hash_file(Path(__file__)),measurement=portable_voc.hash_file(Path(measure.__code__.co_filename)),
        prefix_source="physical 320" if study=="477" else "exact prefix of shared physical 384 and 512")
    folder = root/f"{NAME}-{study}-development"
    (folder/"batches").mkdir(parents=True,exist_ok=True)
    manifest = folder/"manifest.json"
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = read(manifest) if manifest.exists() else dict(registration=provenance,started=utc())
        assert old["registration"]==provenance
        if audit_only and old.get("status")!="complete":
            raise ValueError("A complete acquisition is needed for audit-only verification.")
        completed = old.get("status")=="complete"
        if completed:
            previous_summary = read(folder/"AUDIT.json")
            assert previous_summary["registration"]==provenance
        else:
            backend,q,bank = v60.gate.backend_for(registration,plan)
            assert set(bank)==set(questions) and q.sha256==portable_voc.Q_SHA
            scorer = load_score_module(scorer_path)
        status = dict(started=old["started"],registration=provenance,status="running",states=0,readouts=0,
                      target=expected_states,errors=0)
        if not completed:
            atomic(manifest,status)
        totals,elapsed,hashes,seen = defaultdict(lambda:defaultdict(Counter)),Counter(),{},set()
        try:
            for name,ids,seed,rows,anchor,earlier,short,control in input_batches(root,study,batches,tokenizer):
                path = folder/"batches"/name
                if completed:
                    saved = checked_batch(path,previous_summary["batches"][name])
                else:
                    if not path.exists():
                        out,seconds = measure(backend,v60,scorer,bank,rows)
                        atomic(path,dict(ids=ids,seed=seed,source=anchor,rows=out,seconds=seconds))
                    saved = read(path)
                assert (saved["ids"],saved["seed"],saved["source"])==(ids,seed,anchor)
                fixed = reconcile(earlier or short,tokenizer)
                fixed384 = reconcile(short,tokenizer)
                for row,r,o,low,low384 in zip(rows,saved["rows"],control["rows"],fixed,fixed384,strict=True):
                    qid = row["id"]
                    key = (qid,seed)
                    assert key not in seen and key==(o["problem_id"],o["seed"])
                    seen.add(key)
                    assert (r is not None)==((row["answer"] or {}).get("finish_reason")=="length")
                    base = (o["correct"],o["output_tokens"],o["input_tokens_submitted"])
                    if r is None:
                        raw = low
                    else:
                        check_receipt(r,request_budget(row,questions[qid],tokenizer),questions[qid])
                        raw = (r["correct"],r["base_out"]+r["generated"],r["base_in"]+r["submitted"])
                        totals[seed]["changes_vs_fixed384"].update(
                            helped=int(raw[0]>low384[0]),hurt=int(raw[0]<low384[0]),calls=1)
                        status["readouts"] += 1
                    tally(totals[seed],"raw_320",raw,base)
                    tally(totals[seed],"original70",base,base)
                    tally(totals[seed],"fixed_384",low384,base)
                    if earlier is not None:
                        tally(totals[seed],"fixed_320",low,base)
                hashes[name] = portable_voc.hash_file(path)
                elapsed[seed] += saved["seconds"]
                status.update(states=len(seen),updated=utc())
                if not completed:
                    atomic(manifest,status)
                    print(json.dumps({k:status[k] for k in ("states","target","readouts","errors")}),flush=True)
            assert seen=={(qid,seed) for qid in questions for seed in seeds}
            assert (status["states"],status["readouts"])==(expected_states,expected_calls)
            summary = dict(registration=provenance,batches=hashes,by_seed=totals,readout_component_seconds=elapsed,
                scope="Exposed development questions. Only the numerical readout runs here. The raw 320 "
                "control includes paid native and finalization inputs and the readout choices. Earlier "
                "natural completions keep their recorded costs and grade. Timing covers the physical readout only.")
            if completed:
                assert json.loads(json.dumps(summary))==previous_summary
                print(json.dumps(dict(states=len(seen),readouts=expected_calls,batches=len(hashes),verified=True)))
            else:
                atomic(folder/"AUDIT.json",summary)
                status["status"] = "complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            if not completed:
                status["updated"] = utc()
                atomic(manifest,status)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study",choices=tuple(STATE_COUNTS))
    parser.add_argument("--audit-only",action="store_true")
    args = parser.parse_args()
    run(args.root,args.study,args.audit_only)
