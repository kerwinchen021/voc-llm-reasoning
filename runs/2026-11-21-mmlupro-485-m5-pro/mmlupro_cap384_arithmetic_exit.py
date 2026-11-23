"""Use a checked equality already present in the capped draft as an optional exit."""

from collections import Counter,defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap384_raw_readout import request_budget
from mmlupro_cap512_draft_evidence import WIDTH,evidence
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_initial_cap_checkpoint import checkpoint,controls
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_route_confirmation import options
import portable_voc
from voc_baseline.grading import grade_answer,numeric_value
from voc_controller.state import verification


NAME = "mmlupro-cap384-arithmetic-exit-development"
CHECKED = "checked_equality_384"
REPAIRED = "correct_arithmetic_384"
ARMS = (CHECKED,REPAIRED)


def with_arithmetic(root,study,panel):
    _,questions,_,batches = controls(root,study)
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(token_path))
    index = {key:i for i,key in enumerate(panel.keys)}
    seen = set()
    record = np.repeat(panel.ledger[:,EARLY,None],len(ARMS),axis=1)
    available = np.zeros(record.shape[:2],dtype=bool)
    extra = np.zeros((len(panel.keys),WIDTH+len(ARMS)))
    summary = defaultdict(lambda:defaultdict(Counter))
    for _,ids,seed,short,long,_ in batches:
        for qid,row,future in zip(ids,short["rows"],long["rows"],strict=True):
            key = qid,seed
            assert key not in seen and key==(row["id"],row["seed"])==(future["id"],future["seed"])
            seen.add(key)
            i = index[key]
            capped = checkpoint(row,future)
            assert capped==panel.eligible[i,EARLY]
            if not capped:
                continue
            question = questions[qid]
            draft = row["answer"]
            extra[i,:WIDTH] = evidence(question["question"],draft)
            claim = verification(draft["text"])
            if claim is None:
                continue
            # A truncated suffix is not a complete equality unless the claim parser accepted it.
            value = numeric_value(claim["computed_left"])
            matches = [choice for choice in options(question["question"]) if numeric_value(choice)==value]
            if len(matches)!=1:
                continue
            choice = matches[0]
            mode = 0 if claim["valid"] else 1
            base_in,base_gen,_,widths = request_budget(row,question,tokenizer)
            assert base_gen==len(row["state"]["reasoning"])+384
            hit = int(grade_answer(r"\boxed{"+choice+"}",question["answer"],question["grader"]).correct)
            record[i,mode] = hit,base_gen+widths[choice],base_in
            available[i,mode] = True
            extra[i,WIDTH+mode] = 1.
            prior = panel.ledger[i,EARLY]
            summary[seed][ARMS[mode]].update(states=1,correct=hit,
                improves=int(hit>prior[0]),regresses=int(hit<prior[0]),
                generated_delta=int(record[i,mode,1]-prior[1]),submitted_delta=int(record[i,mode,2]-prior[2]))
    assert seen==set(panel.keys) and np.array_equal(available,extra[:,WIDTH:].astype(bool))
    return replace(panel,early=np.c_[panel.early,extra],ledger=np.column_stack((panel.ledger,record)),
                   eligible=np.column_stack((panel.eligible,available))),summary


def run(root):
    _,baseline = load(root)
    actions,data = incorporate(root,baseline)
    actions = (*actions[:EARLY],"readout_384",*actions[EARLY+1:])
    decorated,coverage = {},{}
    for study,panel in data.items():
        decorated[study],coverage[study] = with_arithmetic(root,study,panel)
    _,base_context = contextualize(data)
    _,added_context = contextualize(decorated)
    results = {}
    for population,scope in (("477",("477",)),("joint",("477","485"))):
        results[population] = {}
        for name,panels,labels,extra in (
                ("base",base_context,actions,()),
                ("math_features",added_context,(*actions,*ARMS),()),
                ("math_features_and_exit",added_context,(*actions,*ARMS),ARMS)):
            results[population][name] = fit_route({k:panels[k] for k in scope},512,labels,
                extra_early=extra,late_predictor=continuation_risks)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states={k:len(p.keys) for k,p in data.items()},arithmetic_coverage=coverage,
        sources={path:h for p in data.values() for path,h in p.sources.items()},results=results,
        runner=portable_voc.hash_file(Path(__file__)),arithmetic_verifier=portable_voc.hash_file(Path(verification.__code__.co_filename)),
        scope="Development replay. Numeric choices and the already generated draft are visible at "
        "the checkpoint. The bounded rational expression verifier only checks arithmetic in that "
        "draft. A unique matching choice is required; the rule by itself does not establish that "
        "the expression answers the question. No additional model call is used for the arithmetic "
        "exit. The selected numeric answer is still charged at its token length. No independent "
        "inference or timing is measured."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print("Eligible states",json.dumps(coverage))
    for cohort,variants in results.items():
        for name,report in variants.items():
            print(cohort,name,{seed:(r["correct"],round(r["generated_saving_pct"],3),
                r["counts"].get(CHECKED,0),r["counts"].get(REPAIRED,0)) for seed,r in report["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
