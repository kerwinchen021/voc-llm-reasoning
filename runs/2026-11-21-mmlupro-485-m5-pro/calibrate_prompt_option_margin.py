"""Estimate option-format bias with the same list and a removed question stem."""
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
from voc_baseline.grading import grade_answer
import portable_voc

ALPHA = (.5, 1., 1.5)
MARGINS = (0., .1, .2, .4, .8, 1.6)


def evaluate(path, backend, source, old):
    roster = path/"cohort.jsonl"
    assert portable_voc.hash_file(roster) == source["roster_sha256"]
    problems, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
    receipts, alternatives = {}, {}
    for p in problems:
        offered = options(p.question)
        suffix = [backend.encode(value+"}") for value in offered]
        neutral = "Answer choices are " + ", ".join(offered) + ". Give the numerical value."
        start = perf_counter()
        context = backend.prepare_control(neutral) + backend.encode("\n\nFinal answer: " + r"\boxed{")
        blank = readout(backend, scorer_for(backend), context, suffix, offered)
        conditional = source["measured"][p.id]
        receipts[p.id] = dict(blank, seconds=perf_counter()-start)
        alternatives[p.id] = []
        for alpha in ALPHA:
            adjusted = [a-alpha*b for a,b in zip(conditional["scores"], blank["scores"], strict=True)]
            order = sorted(range(len(offered)), key=adjusted.__getitem__, reverse=True)
            first, second = order[:2]
            hit = int(grade_answer(r"\boxed{"+offered[first]+"}", p.answer, p.grader).correct)
            alternatives[p.id].append((hit, adjusted[first]-adjusted[second], len(suffix[first]) if first!=conditional["choice"] else 0))
    # Charge both readouts using the existing scorer's emitted-suffix convention.
    # A new selected suffix is charged again if absent from the conditional top choice.
    table = {"base":source["table"]["None"]}
    for filename, digest in source["source_receipts"].items():
        block = checked_batch(path/"metal"/"batches"/filename, digest)
        seed = str(block["seed"])
        arms = block["arms"]
        base = arms["fusion112"] if old else arms["direct_box_fallback"]["base"]
        for j,alpha in enumerate(ALPHA):
            for margin in MARGINS:
                key = f"{alpha}/{margin}"
                s = table.setdefault(key, {}).setdefault(seed, Counter())
                s.update(generated=base["generated"], total=base["generated"]+base["submitted"])
                for row in base["rows"]:
                    qid=row["id"]
                    raw, blank = source["measured"][qid], receipts[qid]
                    hit, gap, extra = alternatives[qid][j]
                    use = gap>=margin
                    final = hit if use else row["correct"]
                    generated=raw["generated"]+blank["generated"]+(extra if use else 0)
                    s.update(n=1, correct=final, fixes=int(final>row["correct"]), losses=int(final<row["correct"]),
                             adopted=int(use), generated=generated, total=generated+raw["submitted"]+blank["submitted"])
    return dict(table=table, neutral_scores=receipts)


def run(root, model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    source_file=root/PANELS[1]/"metal"/"PROMPT_OPTION_MARGIN.json"
    source=read(source_file)
    _, plan, _, _, binding=inputs(root,model)
    assert binding["files"]==source["model"]
    backend,_,_=v60.gate.backend_for(REG,plan)
    old=evaluate(root/PANELS[0],backend,source["old"],True)
    def objective(key):
        rows=old["table"][key]
        return (min(r["correct"]-old["table"]["base"][s]["control_correct"] for s,r in rows.items()),
                sum(r["correct"] for r in rows.values()),-sum(r["total"] for r in rows.values()))
    eligible=[key for key,rows in old["table"].items() if all(2*r["generated"]<=old["table"]["base"][s]["control_generated"] for s,r in rows.items())]
    chosen=max(eligible,key=objective)
    fresh=evaluate(root/PANELS[1],backend,source["fresh"],False)
    output=dict(old=old,fresh=fresh,selected=chosen,source_sha256=portable_voc.hash_file(source_file),
                runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
                scope="Two exposed development panels. Select the subtraction factor and threshold on panel one only, with a no-extra-work control. Base components come from fixed physical batches. Neutral option reads ran once per question and are charged in full on both seeds. No end-to-end time for the composed candidate.")
    atomic(source_file.with_name("OPTION_BIAS_CALIBRATION.json"),output)
    print(chosen,{s:r["correct"] for s,r in old["table"][chosen].items()},{s:r["correct"] for s,r in fresh["table"][chosen].items()})


if __name__=="__main__":
    run(*(Path(x).resolve() for x in sys.argv[1:]))
