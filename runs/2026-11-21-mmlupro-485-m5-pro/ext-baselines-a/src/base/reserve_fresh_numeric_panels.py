"""Reserve unused original numeric choices without observing model answers."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from reserve_mmlupro_common_units import option
from stochastic_voc import reserve_mmlupro_additional_scalar_forms as scalar_forms
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest
from voc_baseline.grading import numeric_value


SOURCE = scalar_forms.prior_math
TAB_RELEASE = "5a1a52214521590b075f545b76a4f5ce666345e3"
TAB_SOURCE = Path("outputs/pinned-tabmwp/problems_test.json")
TAB_SHA = "c47607dad36477725087cb4e5317fe1e89a69dfed404eca430673bda36fda45c"
MMLU_RELEASE = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_SOURCE = Path("outputs/pinned-mmlu/author-test.parquet")
MMLU_SHA = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"
CHOICES = " Answer choices are "
CLOCK = re.compile(r"(1[0-2]|[1-9]):([0-5]\d)\s*([AP])\.?M\.?",re.IGNORECASE)
DURATION = re.compile(r"(?:(\d+)\s*hours?(?:\s+and\s+|\s*,\s*|\s+|$))?(?:(\d+)\s*minutes?)?",re.IGNORECASE)


def previous_prompts(root):
    previous = SOURCE.previous_prompts()
    known = set()
    receipts = set()
    for directory in (SOURCE.ROOT.parent,root):
        for file in directory.glob("*/cohort*.jsonl"):
            if "fresh-numeric" in file.parent.name:
                continue
            receipts.add(file.resolve())
            for row in map(json.loads,file.read_text().splitlines()):
                key = row["id"]
                known.add(key)
                stem = row["question"].rsplit(CHOICES,1)[0]
                previous[key] = SOURCE.overlap.trigrams(stem)
    return previous,known,receipts


def original_mmlu(previous,known):
    fields = ["question_id","category","question","options","answer","answer_index"]
    rows = SOURCE.pq.read_table(SOURCE.TEST,columns=fields).to_pylist()
    panel,stems = {},{}
    for row in rows:
        key = f'mmlupro:test:{row["question_id"]}'
        stem = " ".join(row["question"].split())
        if key in known:
            previous[key] = SOURCE.overlap.trigrams(stem)
            continue
        choices = row["options"]
        values = [scalar_forms.scalar(value) for value in choices]
        units = ""
        if None in values:
            parsed = [option(value) for value in choices]
            if None in parsed or len({unit for _,unit in parsed})!=1:
                continue
            values = [value for value,_ in parsed]
            units = parsed[0][1]
        if len(values)<4 or len(set(values))!=len(values):
            continue
        assert row["answer_index"]==ord(row["answer"])-ord("A")
        prompt = stem+(f" Express the answer in {units}." if units else "")
        panel[key] = packed(key,prompt,choices,values,values[row["answer_index"]],row["category"],
                            source_split="test",source_unit=units)
        stems[key] = stem
    return panel,stems


def packed(key,prompt,choices,values,answer,category,**source):
    assert len(choices)==len(values) and answer in set(values)
    assert all(numeric_value(str(value))==value for value in values)
    return dict(id=key,question=prompt+CHOICES+", ".join(map(str,values))+". Give the numerical value.",
                answer=str(answer),category=category,grader="numeric_v2",author_options=choices,**source)


def minutes_since_midnight(text):
    match = CLOCK.fullmatch(text.strip())
    if not match:
        return None
    hours, minutes, meridiem = match.groups()
    return (int(hours)%12 + 12*(meridiem.upper()=="P"))*60 + int(minutes)


def duration_in_minutes(text):
    match = DURATION.fullmatch(text.strip())
    if not match or not any(match.groups()):
        return None
    hours,minutes = match.groups()
    return 60*int(hours or 0)+int(minutes or 0)


def tabular(known):
    assert digest(TAB_SOURCE)==TAB_SHA
    author = json.loads(TAB_SOURCE.read_text())
    panel,stems = {},{}
    for idx,row in author.items():
        key=f"tabmwp:test:{idx}"
        if key in known or row["ques_type"]!="multi_choice":
            continue
        choices = row["choices"]
        if not choices or len(choices)<2:
            continue
        if row["answer"] not in choices:
            continue
        representations = (
            (scalar_forms.scalar,"scalar",""),
            (minutes_since_midnight,"clock","Give the selected time as minutes since midnight."),
            (duration_in_minutes,"duration","Give the selected duration in minutes."),
        )
        for converter,kind,instruction in representations:
            values = [converter(choice) for choice in choices]
            if None not in values and len(set(values))==len(values):
                answer = values[choices.index(row["answer"])]
                break
        else:
            continue
        stem, table = row["question"].strip(),row["table"].strip()
        if not stem or not table:
            continue
        assert CHOICES not in table and CHOICES not in stem
        caption = (row["table_title"] or "").strip()
        unit = (row["unit"] or "").strip()
        standard_unit = f"Answer unit: {unit}." if unit and not instruction else ""
        prompt = "\n".join(part for part in (caption,table,stem,standard_unit,instruction) if part)
        panel[key] = packed(key,prompt,choices,values,answer,"math",source_split="test",
                            source_unit=unit,source_grade=row["grade"],representation=kind)
        stems[key] = stem
    return panel,stems


def classic_mmlu(known):
    assert digest(MMLU_SOURCE)==MMLU_SHA
    panel,stems = {},{}
    for index,row in enumerate(SOURCE.pq.read_table(MMLU_SOURCE).to_pylist()):
        key = f"mmlu:test:{index}"
        if key in known:
            continue
        choices = row["choices"]
        if len(choices)!=4:
            continue
        values = [scalar_forms.scalar(choice) for choice in choices]
        unit = ""
        if None in values:
            parsed = [option(choice) for choice in choices]
            if None in parsed or len({u for _,u in parsed})!=1:
                continue
            values = [value for value,_ in parsed]
            unit = parsed[0][1]
        if len(set(values))!=len(values) or not 0<=row["answer"]<len(values):
            continue
        stem = " ".join(row["question"].split())
        subject = row["subject"]
        category = next((cat for suffix,cat in (("mathematics","math"),("physics","physics"),
                         ("chemistry","chemistry"),("biology","biology"),("economics","economics"),
                         ("computer_science","computer science")) if subject.endswith(suffix)),subject)
        prompt = stem+(f" Express the answer in {unit}." if unit else "")
        panel[key] = packed(key,prompt,choices,values,values[row["answer"]],category,
                            source_split="test",source_unit=unit,source_subject=subject)
        stems[key] = stem
    return panel,stems


def select(panel,stems,exposed,name):
    overlap = SOURCE.overlap
    full_context = {key:overlap.trigrams(row["question"].rsplit(CHOICES,1)[0]) for key,row in panel.items()}
    stem_context = {key:overlap.trigrams(stem) for key,stem in stems.items()}
    # Short generic stems are insufficient to identify duplicate table tasks on their own.
    specific = {key:value for key,value in stem_context.items() if len(value)>=8}
    nearest_full = overlap.nearest(exposed,full_context)
    nearest_stem = overlap.nearest(exposed,specific)
    distinct = [key for key in panel if nearest_full[key][1]<overlap.CUTOFF
                and nearest_stem.get(key,(None,0.))[1]<overlap.CUTOFF]
    ordered = sorted(distinct,key=lambda key:sha256(f"{name}|{key}".encode()).digest())
    selected = []
    for key in ordered:
        body = full_context[key]
        if body and all(len(body&full_context[prior])<overlap.CUTOFF*len(body|full_context[prior])
                        for prior in selected):
            selected.append(key)
    return selected,len(distinct)


def run(root):
    assert all(digest(p)==sha for p,sha in SOURCE.HASHES.items())
    previous,known,prior_artifacts = previous_prompts(root)
    results = {}
    for name,source,release,url in (
        ("mmlupro-fresh-numeric-v2",lambda:original_mmlu(previous,known),SOURCE.REVISION,
         "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro"),
        ("mmlu-original-fresh-numeric-v1",lambda:classic_mmlu(known),MMLU_RELEASE,
         "https://huggingface.co/datasets/cais/mmlu"),
        ("tabmwp-fresh-numeric-v1",lambda:tabular(known),TAB_RELEASE,"https://github.com/lupantech/PromptPG")):
        panel,stems = source()
        assert set(panel).isdisjoint(known)
        folder = root/name
        if folder.exists():
            cohort, = folder.glob("cohort*.jsonl")
            audit = json.loads((folder/"EXPOSURE_AUDIT.json").read_text())
            assert not audit["model_run"] and digest(cohort)==audit["cohort_sha256"]
            for row in map(json.loads,cohort.read_text().splitlines()):
                key = row["id"]
                known.add(key)
                previous[key] = SOURCE.overlap.trigrams(row["question"].rsplit(CHOICES,1)[0])
            prior_artifacts.update((cohort,folder/"EXPOSURE_AUDIT.json"))
            results[name] = dict(questions=audit["questions"],preserved=True)
            continue
        selected,after_screen = select(panel,stems,previous,name)
        if not selected:
            results[name] = dict(qualified=len(panel),after_exposure_screen=after_screen,questions=0)
            continue
        folder.mkdir(exist_ok=False)
        cohort = folder/f"cohort{len(selected)}.jsonl"
        cohort.write_text("".join(json.dumps(panel[key],ensure_ascii=False)+"\n" for key in selected))
        sources = (Path(__file__),*SOURCE.HASHES,*SOURCE.REASONER_DATA,Path(SOURCE.__file__),
                   Path(SOURCE.overlap.__file__),Path(scalar_forms.__file__),TAB_SOURCE,MMLU_SOURCE,*sorted(prior_artifacts))
        audit = dict(created=utc(),name=name,model_run=False,source_url=url,revision=release,split="test",
            questions=len(selected),qualified=len(panel),after_exposure_screen=after_screen,previous_prompt_count=len(previous),
            categories=Counter(panel[key]["category"] for key in selected),
            author_choice_counts=Counter(len(panel[key]["author_options"]) for key in selected),
            representations=Counter(panel[key].get("representation","scalar") for key in selected),
            cutoff=SOURCE.overlap.CUTOFF,cohort_sha256=digest(cohort),
            scope="Reserve exact numeric original choices and preserve order. For clock times and durations "
            "in TabMWP express values in minutes from midnight or elapsed minutes, respectively. Exclude known prior "
            "IDs and near-duplicates of previous study prompts and already selected questions. Selection uses "
            "prompt format and overlap only, without inference or tuning. Keep all three sources separate.",
            source_sha256={str(p):digest(p) for p in sources})
        (folder/"EXPOSURE_AUDIT.json").write_text(json.dumps(audit,indent=2)+"\n")
        for key in selected:
            known.add(key)
            previous[key] = SOURCE.overlap.trigrams(panel[key]["question"].rsplit(CHOICES,1)[0])
        prior_artifacts.update((cohort,folder/"EXPOSURE_AUDIT.json"))
        results[name] = {k:audit[k] for k in ("questions","qualified","after_exposure_screen","author_choice_counts","cohort_sha256")}
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
