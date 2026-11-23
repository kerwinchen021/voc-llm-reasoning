"""Seal additional author test questions with the same scalar-choice interface."""

from collections import Counter
from hashlib import sha1
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from reserve_fresh_numeric_panels import (
    CHOICES, SOURCE, option, packed, previous_prompts, scalar_forms, select,
)
from stochastic_voc.budget_online import utc
from stochastic_voc.prepare_roundoff_mathqa import SOURCE as MATHQA, SOURCE_SHA as MATHQA_SHA, numeric_options
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "next-author-numeric-reserve"
ARC_REVISION = "16644173ab25fa007c815e3204a8b59a4034ba1b"
SAT_REVISION = "84ab72d94318290aad2e4ec820d535a95a1f7552"
UNAVAILABLE_FIGURE = re.compile(
    r"(?:figure|diagram|plot|graph|table|image)\s+(?:shown |given )?(?:above|below)"
    r"|\b(?:shown|provided)\s+in\s+(?:the|this)\s+(?:figure|diagram|plot|graph|table|image)\b"
    r"|\[asy\]|\\includegraphics|<img\b", re.I,
)


def pack_row(key, question, choices, values, correct, category, split, unit=""):
    stem = " ".join(question.split())
    if not stem or CHOICES in stem or UNAVAILABLE_FIGURE.search(stem):
        return None
    if len(set(values)) != len(values) or not 0 <= correct < len(values):
        return None
    prompt = stem + (f" Express the answer in {unit}." if unit else "")
    row = packed(key, prompt, choices, values, values[correct], category,
                 source_split=split, source_unit=unit)
    grades = [grade_answer(r"\boxed{" + str(v) + "}", row["answer"], row["grader"]).correct for v in values]
    if grades == [index == correct for index in range(len(values))]:
        return row, stem
    return None


def mathqa():
    assert portable_voc.hash_file(MATHQA) == MATHQA_SHA
    with ZipFile(MATHQA) as archive:
        records = json.loads(archive.read("challenge_test.json"))
    candidates = []
    for i, row in enumerate(records):
        options = numeric_options(row["options"])
        correct = row["correct"].strip().lower()
        if options and correct in options:
            choices, values = zip(*options.values(), strict=True)
            candidates.append(pack_row(f"mathqa:challenge_test:{i}", row["Problem"], choices, values,
                                       list(options).index(correct), "math", "challenge_test"))
    return records, candidates, [MATHQA], {"sha256": MATHQA_SHA, "member": "challenge_test.json",
                                         "url": "https://math-qa.github.io/math-QA/"}


def cache_info(path, revision):
    receipt = path.with_suffix(".source.json")
    descriptor = json.loads(receipt.read_text())
    assert descriptor["revision"] == revision
    assert (portable_voc.hash_file(path), path.stat().st_size) == (descriptor["sha256"], descriptor["bytes"])
    return receipt, descriptor


def sat():
    path = Path("outputs/pinned-agieval/sat-math.jsonl")
    receipt, info = cache_info(path, SAT_REVISION)
    raw = path.read_bytes()
    assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == info["git_blob_sha1"]
    records = list(map(json.loads, raw.splitlines()))
    assert len(records) == info["author_records"]
    candidates = []
    for i, row in enumerate(records):
        labels = [re.fullmatch(r"\(([A-E])\)\s*(.+)", part.strip(), re.S) for part in row["options"]]
        if len(labels) < 3 or any(label is None for label in labels):
            continue
        marks, choices = zip(*(m.groups() for m in labels), strict=True)
        values = [scalar_forms.scalar(choice) for choice in choices]
        if None not in values and len(set(marks)) == len(marks) and row["label"] in marks:
            prompt = " ".join(part for part in (row["passage"].strip(), row["question"].strip()) if part)
            candidates.append(pack_row(f"agieval:sat-math:{i}", prompt, choices, values,
                                       marks.index(row["label"]), "math", "sat-math"))
    info["url"] = f"https://github.com/ruixiangcui/AGIEval/blob/{SAT_REVISION}/{info['path']}"
    return records, candidates, [path, receipt], info


def arc(panel):
    path = Path(f"outputs/pinned-ai2-arc/{panel}-test.parquet")
    receipt, info = cache_info(path, ARC_REVISION)
    records = SOURCE.pq.read_table(path).to_pylist()
    assert len(records) == info["author_records"] and info["partition"] == "test" and info["panel"] == panel
    candidates = []
    for row in records:
        labels = row["choices"]["label"]
        choices = row["choices"]["text"]
        if len(labels) < 3 or len(labels) != len(choices) or len(set(labels)) != len(labels):
            continue
        if row["answerKey"] not in labels:
            continue
        values = [scalar_forms.scalar(choice) for choice in choices]
        unit = ""
        if None in values:
            parsed = [option(choice) for choice in choices]
            if None in parsed or len({u for _, u in parsed}) != 1:
                continue
            values, units = zip(*parsed, strict=True)
            unit = units[0]
        candidates.append(pack_row(f"arc:{panel}:test:{row['id']}", row["question"], choices, values,
                                   labels.index(row["answerKey"]), "science", "test", unit))
    info["url"] = f"https://huggingface.co/datasets/allenai/ai2_arc/tree/{ARC_REVISION}/{panel}"
    return records, candidates, [path, receipt], info


def run(root):
    root = root.resolve()
    output = root / NAME
    if output.exists():
        audit = json.loads((output / "EXPOSURE_AUDIT.json").read_text())
        assert all(portable_voc.hash_file(output / group["cohort"]) == group["cohort_sha256"]
                   for group in audit["panels"].values())
        print({key: panel["questions"] for key, panel in audit["panels"].items()})
        return
    assert all(portable_voc.hash_file(path) == digest for path, digest in SOURCE.HASHES.items())
    previous, known, receipts = previous_prompts(root)
    overlap = SOURCE.overlap
    for path in root.glob("*fresh-numeric*/cohort*.jsonl"):
        receipts.add(path)
        for row in map(json.loads, path.read_text().splitlines()):
            known.add(row["id"])
            previous[row["id"]] = overlap.trigrams(row["question"].rsplit(CHOICES, 1)[0])
    prior_count = len(previous)
    sources = {*SOURCE.HASHES, *SOURCE.REASONER_DATA, *receipts, Path(__file__),
               Path(SOURCE.__file__), Path(overlap.__file__), Path(select.__code__.co_filename),
               Path(numeric_options.__code__.co_filename), Path(option.__code__.co_filename)}
    cohorts = {"mathqa-challenge": mathqa(), "agieval-sat-math": sat(),
               "arc-challenge": arc("ARC-Challenge"), "arc-easy": arc("ARC-Easy")}
    results = {}
    with TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / NAME
        staged.mkdir(mode=0o700)
        for label, (records, candidates, files, author) in cohorts.items():
            sources.update(files)
            unexposed = [(row, stem) for item in candidates if item is not None
                         for row, stem in [item] if row["id"] not in known]
            pool = {row["id"]: row for row, _ in unexposed}
            assert len(pool) == len(unexposed)
            stems = {row["id"]: stem for row, stem in unexposed}
            selected, after = select(pool, stems, previous, label)
            cohort = staged / f"{label}-{len(selected)}.jsonl"
            cohort.write_text("".join(json.dumps(pool[key], ensure_ascii=False) + "\n" for key in selected))
            results[label] = dict(author=author, author_records=len(records), qualified=len(pool), after_screen=after,
                                  questions=len(selected), cohort=cohort.name, cohort_sha256=portable_voc.hash_file(cohort),
                                  options_regraded=sum(len(pool[key]["author_options"]) for key in selected),
                                  choice_counts=Counter(len(pool[key]["author_options"]) for key in selected))
            for key in selected:
                previous[key + ":stem"] = overlap.trigrams(stems[key])
                known.add(key)
        audit = dict(created=utc(), model_run=False, prior_prompt_count=prior_count, cutoff=overlap.CUTOFF,
                     panels=results, source_sha256={str(p): portable_voc.hash_file(p) for p in sorted(sources)},
                     scope="Candidate independent panels from pinned author test releases. Screen original scalar-choice "
                           "items for missing figures, ambiguous scores, prior IDs and near duplicates. Preserve four source "
                           "arms separately. No model outputs or tuning; use only once a candidate is frozen.")
        (staged / "EXPOSURE_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps({k: {f: v[f] for f in ("qualified", "after_screen", "questions", "options_regraded")}
                      for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
