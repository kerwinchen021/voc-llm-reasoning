"""Compare forced numeric readouts after shorter, already paid v60 answer prefixes."""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mathbench_v60_confirmation import REG, SEEDS
import portable_voc


CAPS = (192,256,320)
REPRESENTATIONS = ("as_shown","exact_decimal")
BASELINE = "current_v60_readout"


def decimal_form(value):
    """Use a decimal only when it represents the original value exactly."""
    x = Fraction(value)
    n = x.denominator
    for places in range(9):
        power = 10**places
        if power % n == 0:
            whole, fraction = divmod(abs(x.numerator)*(power//n),power)
            negative = "-" if x<0 else ""
            suffix = "."+str(fraction).zfill(places) if places else ""
            return f"{negative}{whole}{suffix}"
    return value


def read_inputs(source,late):
    original_audit = json.loads((source/"AUDIT.json").read_text())
    rechecked = {}
    for file in sorted((late/"batches").glob("*.json")):
        block = json.loads(file.read_text())
        assert block["source_batch"] == original_audit["batches"][file.name]
        for row in block["rows"]:
            key = row["question"],row["seed"]
            assert key not in rechecked
            rechecked[key] = row
    assert len(rechecked)==514
    return original_audit,rechecked


def collect(source,late,out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import atomic
    from voc_controller.state import State

    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,lock)
    backend,_,bank = v60.gate.backend_for(REG,plan)
    scorer_path = source.parent/"numeric_checkpoint_development.py"
    scorer = load_score_module(scorer_path)
    original_audit,rechecked = read_inputs(source,late)
    out.mkdir(parents=True,exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    manifest = out/"manifest.json"
    frozen = {
        "source_registration":lock,"caps":CAPS,"representations":REPRESENTATIONS,
        "source_audit_sha256":portable_voc.hash_file(source/"AUDIT.json"),
        "v60_readout_audit_sha256":portable_voc.hash_file(late/"AUDIT.json"),
        "scorer_sha256":portable_voc.hash_file(scorer_path),
        "code_sha256":portable_voc.hash_file(Path(__file__)),
        "method":"Restrict to scalar choice questions whose existing v60 answer phase generated more than the cap. Use its causally available prefix and constrained readout. Use prior measured v60 and late readout for all other questions. Preserve exact option values.",
    }
    if manifest.exists():
        old = json.loads(manifest.read_text())
        assert old["frozen"]==json.loads(json.dumps(frozen))
    summary = {"frozen":frozen,"status":"running","errors":0,"states":0}
    atomic(manifest,summary)
    try:
        for name,expected in sorted(original_audit["batches"].items()):
            raw = source/"batches"/name
            assert portable_voc.hash_file(raw)==expected
            block = json.loads(raw.read_text())
            path = out/"batches"/name
            if not path.exists():
                rows = []
                pending = defaultdict(list)
                cases = defaultdict(list)
                time_by_variant = {}
                seed = block["seed"]
                for q,row in zip(block["ids"],block["arms"]["v60"]["rows"],strict=True):
                    assert (q,seed)==(row["problem_id"],row["seed"])
                    cached = rechecked[q,seed]
                    saved = {"id":q,"seed":seed,"original":cached["original"],
                             BASELINE:cached["v60"],"variants":{}}
                    if cached["branch"]:
                        prior = cached["branch"]["numeric"]
                        saved[BASELINE] = [prior["correct"],row["output_tokens"]+prior["output_tokens"]]
                    rows.append(saved)
                    answer = row["answer"]
                    question = bank[q].question
                    if not answer or " Answer choices are " not in question:
                        continue
                    displayed = question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    alternative = [decimal_form(x) for x in displayed]
                    assert len(displayed)==len(set(map(Fraction,displayed)))==4
                    assert list(map(Fraction,displayed))==list(map(Fraction,alternative))
                    prefix = v60.short.complete_state_input(backend,State.from_dict(row["state"]))
                    suffix = backend.encode("\n\nChoose the listed numerical value most supported by the work above. Final answer: "+r"\boxed{")
                    for cap in CAPS:
                        if len(answer["token_ids"])<=cap:
                            continue
                        prompt = prefix+answer["token_ids"][:cap]+suffix
                        paid = row["ledger"]["prefix"]+cap
                        formats = list(zip(REPRESENTATIONS, [displayed, alternative], strict=True))
                        if displayed == alternative:
                            formats = formats[:1]
                        for kind,forms in formats:
                            key = f"{cap}|{kind}"
                            cases[key].append((prompt,[backend.encode(x+"}") for x in forms],forms,paid))
                            also_decimal = displayed == alternative and kind == "as_shown"
                            pending[key].append((saved, f"{cap}|exact_decimal" if also_decimal else None))
                for key,variants in cases.items():
                    tick = perf_counter()
                    outcomes = scorer(backend,variants)
                    time_by_variant[key] = perf_counter()-tick
                    for (row,equivalent),case,(answer,margin,spent) in zip(pending[key],variants,outcomes,strict=True):
                        ctx,targets,_,_ = case
                        result = {
                            "value":answer,"margin":margin,"generated":spent,
                            "readout_submitted":len(ctx)+len(targets)*(max(map(len,targets))-1),
                            "correct":v60.short.score(bank[row["id"]],r"\boxed{"+answer+"}"),
                        }
                        row["variants"][key] = result
                        if equivalent is not None:
                            row["variants"][equivalent] = result
                atomic(path,{"source":expected,"rows":rows,"readout_component_seconds":time_by_variant})
            save = json.loads(path.read_text())
            assert save["source"]==expected
            summary["states"] += len(save["rows"])
            atomic(manifest,summary)
            print(summary["states"],"/ 514",flush=True)
        assert summary["states"]==514
        summary["status"]="complete"
    except BaseException:
        summary.update(status="interrupted",errors=1)
        raise
    finally:
        atomic(manifest,summary)
    audit(out)


def audit(out):
    blocks = [json.loads(p.read_text()) for p in sorted((out/"batches").glob("*.json"))]
    rows = [r for b in blocks for r in b["rows"]]
    assert len({(r["id"],r["seed"]) for r in rows})==len(rows)==514
    results = defaultdict(dict)
    for seed in SEEDS:
        paired = [r for r in rows if r["seed"]==seed]
        orig_hit,orig_cost = map(sum,zip(*(r["original"] for r in paired),strict=True))
        for key in [BASELINE]+[f"{c}|{k}" for c in CAPS for k in REPRESENTATIONS]:
            all_eligible = 0
            cost, hit = 0,0
            gains, losses = 0,0
            for r in paired:
                alternate = r["variants"].get(key)
                h,g = r[BASELINE]
                if alternate is not None:
                    all_eligible += 1
                    gains += (not h) and alternate["correct"]
                    losses += h and (not alternate["correct"])
                    h,g = alternate["correct"],alternate["generated"]
                cost += g
                hit += h
            results[key][seed] = dict(early_reads=all_eligible,correct=int(hit),
                                      accuracy_delta_pp=100*(hit-orig_hit)/len(paired),
                                      generated_saving_pct=100*(1-cost/orig_cost),
                                      gained_vs_full_read=int(gains),lost_vs_full_read=int(losses))
    payload = {
        "scope":"Paid prefix replay on previously used MathBench development data. Exact generated-token ledger and accuracy. The full mixed-policy elapsed time and total input cost require a fresh online measurement.",
        "by_variant_seed":results,
    }
    (out/"AUDIT.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    collect(*(Path(arg) for arg in sys.argv[1:]))

