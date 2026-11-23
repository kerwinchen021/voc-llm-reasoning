"""Reserve a disjoint author-choice panel with one explicit common unit per question."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from stochastic_voc import reserve_mmlupro_additional_scalar_forms as scalar_forms
from stochastic_voc.budget_online import utc


SOURCE = scalar_forms.prior_math
PREVIOUS = ("mmlupro-numeric-math-v1","mmlupro-numeric-cross-subject-v1",
            "mathbench-english-scalar-v1","mmlupro-additional-scalar-forms-v1")
LABELS = set("""
% ° °C °F °R rad radian radians deg degree degrees
nm μm mm cm dm m km in ft yd mi inch inches foot feet yard yards mile miles
ng μg mg g kg oz lb lbs ton tons pound pounds gram grams
mL ml L l liter liters litre litres gal gallon gallons moles mole mol M mM
ns μs ms s sec secs second seconds min mins minute minutes h hr hour hours
day days wk week weeks mo month months yr year years
Hz kHz MHz GHz rpm Pa kPa MPa GPa atm bar torr psi N kN MN
J kJ MJ GJ erg eV keV MeV cal kcal Btu BTU W mW kW MW GW hp
C μC nC pC A mA μA V mV kV Ω kΩ MΩ F mF μF nF pF H mH T mT Wb
bit bits byte bytes kB MB GB ppm ppb pH
""".split())
ATOM = re.compile(r"([A-Za-zμΩ°%]+)(?:\^(-?\d{1,2}))?")
TERM = r"[A-Za-zμΩ°%]+(?:\^-?\d{1,2})?"
SUFFIX = re.compile(r"^\s*(.+?)\s*(" + TERM + r"(?:[·*/]" + TERM + r")*)\s*$")


def option(raw):
    text = raw.strip()
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    text = re.sub(r"\\(?:mathrm|text|textnormal|textrm)\{([A-Za-z%µμΩ°\d/*· ^-]+)\}",r" \1",text)
    text = text.replace("µ","μ").replace(r"\%","%").replace(r"\,"," ").replace(r"\cdot","·")
    text = text.replace("²","^2").replace("³","^3")
    text = re.sub(r"\^\{(-?\d{1,2})\}",r"^\1",text)
    text = re.sub(r"\s*([·*/])\s*",r"\1",text)
    match = SUFFIX.fullmatch(text)
    if not match:
        return None
    value, unit = match.groups()
    if any(ATOM.fullmatch(part)[1] not in LABELS for part in re.split("[·*/]",unit)):
        return None
    amount = scalar_forms.scalar(value)
    return (amount,unit) if amount is not None else None


def register(out):
    from stochastic_voc.data import digest
    from voc_controller.pipeline import read_jsonl

    code = Path(__file__)
    assert all(digest(p)==check for p,check in SOURCE.HASHES.items())
    prior = SOURCE.previous_prompts()
    locked, receipts = set(), []
    for name in PREVIOUS:
        directory = SOURCE.ROOT.with_name(name)
        audit = directory/"EXPOSURE_AUDIT.json"
        cohort, = directory.glob("cohort*.jsonl")
        assert digest(cohort)==json.loads(audit.read_text())["cohort_sha256"]
        receipts.extend([audit,cohort])
        for row in read_jsonl(cohort):
            locked.add(row["id"])
            prior[row["id"]] = SOURCE.overlap.trigrams(row["question"].split(" Answer choices are ",1)[0])
    columns = ["question_id","category","question","options","answer","answer_index"]
    author = SOURCE.pq.read_table(SOURCE.TEST,columns=columns).to_pylist()
    available, masks = {}, {}
    for row in author:
        key = f'mmlupro:test:{row["question_id"]}'
        if key in locked:
            continue
        parsed = [option(text) for text in row["options"]]
        if len(parsed)<4 or None in parsed:
            continue
        values, units = zip(*parsed,strict=True)
        if len(set(units))!=1 or len(set(values))!=len(values):
            continue
        assert key not in available and row["answer_index"]==ord(row["answer"])-ord("A")
        stem = " ".join(row["question"].split())
        unit = units[0]
        question = (
            stem+f" Express the answer in {unit}."+
            " Answer choices are "+", ".join(map(str,values))+". Give the numerical value."
        )
        available[key] = dict(id=key, question=question, answer=str(values[row["answer_index"]]),
                              grader="numeric_v2",category=row["category"],unit=unit,
                              author_options=row["options"])
        masks[key] = SOURCE.overlap.trigrams(stem)
    nearest = SOURCE.overlap.nearest(prior,masks)
    cutoff = SOURCE.overlap.CUTOFF
    screened = sorted((q for q in available if nearest[q][1]<cutoff),
                      key=lambda q:sha256((out.name+"|"+q).encode()).digest())
    accepted, earlier = [], []
    for q in screened:
        mask = masks[q]
        if all(len(mask&seen)<cutoff*len(mask|seen) for seen in earlier):
            accepted.append(q)
            earlier.append(mask)
    assert accepted and not set(accepted)&locked
    out.mkdir()
    cohort = out/f"cohort{len(accepted)}.jsonl"
    cohort.write_text("".join(json.dumps(available[q],ensure_ascii=False)+"\n" for q in accepted))
    result = {
        "created":utc(),"model_run":False,"dataset_revision":SOURCE.REVISION,
        "questions":len(accepted),"eligible_unit_choice_questions":len(available),
        "low_overlap_before_within_panel_screen":len(screened),"prior_prompt_count":len(prior),
        "cutoff":cutoff,"cohort_sha256":digest(cohort),
        "categories":dict(Counter(available[key]["category"] for key in accepted)),
        "scope":"The author choices all have a single explicit shared unit from a fixed list. Preserve numerical values and choice order. Add the explicitly shared unit to the answer instruction. Use no model outputs for inclusion.",
        "source_sha256":{str(p):digest(p) for p in (code,*SOURCE.HASHES,*SOURCE.REASONER_DATA,
                                                   Path(SOURCE.__file__), Path(scalar_forms.__file__),
                                                   Path(SOURCE.overlap.__file__),*receipts)},
    }
    (out/"EXPOSURE_AUDIT.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="source_sha256"},indent=2))


if __name__=="__main__":
    register(Path(sys.argv[1]))

