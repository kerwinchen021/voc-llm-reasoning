"""Stage a disjoint TabMWP development bank without starting either policy."""

from collections import Counter
from hashlib import sha1
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from reserve_fresh_numeric_panels import (
    CHOICES,
    SOURCE,
    TAB_RELEASE,
    TAB_SHA,
    TAB_SOURCE,
    duration_in_minutes,
    minutes_since_midnight,
    packed,
    scalar_forms,
    select,
)
from stochastic_voc.budget_online import utc
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "tabmwp-author-train-development"


def candidates(rows):
    panel, stems = {}, {}
    transforms = (
        (scalar_forms.scalar, "scalar", ""),
        (minutes_since_midnight, "clock", "Give the selected time as minutes since midnight."),
        (duration_in_minutes, "duration", "Give the selected duration in minutes."),
    )
    for index, row in rows.items():
        choices = row["choices"]
        if row["ques_type"] != "multi_choice" or not choices or len(choices) < 2 or row["answer"] not in choices:
            continue
        stem, table = row["question"].strip(), row["table"].strip()
        if not stem or not table:
            continue
        assert CHOICES not in table and CHOICES not in stem
        for convert, representation, hint in transforms:
            values = [convert(choice) for choice in choices]
            if None in values or len(set(values)) != len(values):
                continue
            title = (row["table_title"] or "").strip()
            unit = (row["unit"] or "").strip()
            unit_hint = f"Answer unit: {unit}." if unit and not hint else ""
            prompt = "\n".join(s for s in (title, table, stem, unit_hint, hint) if s)
            identity = f"tabmwp:train:{index}"
            answer = values[choices.index(row["answer"])]
            panel[identity] = packed(identity, prompt, choices, values, answer, "math",
                source_split="train", source_unit=unit, source_grade=row["grade"], representation=representation)
            stems[identity] = stem
            break
    return panel, stems


def held_context(independent, test_rows):
    """Use registered question text for overlap checks only, never model outputs."""
    registration_file = independent / "REGISTRATION.json"
    registration = json.loads(registration_file.read_text())
    artifacts = registration["artifacts"]
    plan_file = independent / "PANEL_PLAN.json"
    assert portable_voc.hash_file(plan_file) == artifacts["PANEL_PLAN.json"]
    plan = json.loads(plan_file.read_text())
    fingerprints, test_ids = {}, set()
    sources = {str(registration_file): portable_voc.hash_file(registration_file),
               str(plan_file): artifacts["PANEL_PLAN.json"]}
    for details in plan["panels"].values():
        path = independent / details["cohort"]
        checksum = portable_voc.hash_file(path)
        assert checksum == details["cohort_sha256"] == artifacts[details["cohort"]]
        sources[str(path)] = checksum
        for row in map(json.loads, path.read_text().splitlines()):
            key, question = row["id"], row["question"]
            assert key not in test_ids
            test_ids.add(key)
            fingerprints[key + ":rendered"] = SOURCE.overlap.trigrams(question.rsplit(CHOICES, 1)[0])
            if key.startswith("tabmwp:test:"):
                stem = test_rows[key.split(":", 2)[-1]]["question"].strip()
                fingerprints[key + ":authored"] = SOURCE.overlap.trigrams(stem)
    assert len(test_ids) == sum(v["questions"] for v in plan["panels"].values())
    return fingerprints, test_ids, sources


def run(root, cache):
    root, cache = root.resolve(), cache.resolve()
    train = cache / "problems_train.json"
    receipt = train.with_suffix(".source.json")
    info = json.loads(receipt.read_text())
    author_train = train.read_bytes()
    assert info["revision"] == TAB_RELEASE and info["author_partition"] == "train"
    assert portable_voc.hash_file(train) == info["sha256"] and len(author_train) == info["bytes"]
    assert sha1(f"blob {len(author_train)}\0".encode() + author_train).hexdigest() == info["git_blob_sha1"]
    rows = json.loads(author_train)
    assert len(rows) == info["author_records"]
    test = cache / TAB_SOURCE.name
    assert portable_voc.hash_file(test) == TAB_SHA
    test_rows = json.loads(test.read_text())
    panel, stems = candidates(rows)
    independent = root / "mmlupro-prompt-batch-independent-fresh"
    exposed, held_ids, sources = held_context(independent, test_rows)
    assert not set(panel) & held_ids
    selection, screened = select(panel, stems, exposed, NAME)
    assert selection and len(selection) == len(set(selection))
    checked = Counter()
    for key in selection:
        row = panel[key]
        answer = row["answer"]
        offered = row["question"].split(CHOICES, 1)[1].split(". Give the numerical value.", 1)[0].split(", ")
        assert len(offered) == len(row["author_options"]) and offered.count(answer) == 1
        for value in offered:
            checked["options"] += 1
            assert grade_answer(r"\boxed{" + value + "}", answer, row["grader"]).correct == (value == answer)
    output = root / NAME
    sources.update({str(path): portable_voc.hash_file(path) for path in (
        train, receipt, test, Path(__file__).resolve(), Path(select.__code__.co_filename).resolve(),
        Path(SOURCE.overlap.__file__).resolve())})
    payload = "".join(json.dumps(panel[k], ensure_ascii=False) + "\n" for k in selection)
    if output.exists():
        prior = json.loads((output / "EXPOSURE_AUDIT.json").read_text())
        assert prior["source_sha256"] == sources
        published = output / prior["cohort"]
        assert published.read_text() == payload and portable_voc.hash_file(published) == prior["cohort_sha256"]
        print(json.dumps(prior, indent=2))
        return
    with TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / NAME
        staged.mkdir(mode=0o700)
        file = staged / f"cohort{len(selection)}.jsonl"
        file.write_text(payload)
        audit = dict(created=utc(), experiment_role="development_only", model_run=False,
                     author_source=info, author_split_verified="train",
                     registered_eval_questions=len(held_ids), qualified=len(panel),
                     after_held_overlap_screen=screened, questions=len(selection),
                     numeric_options_regraded=checked["options"],
                     representations=Counter(panel[k]["representation"] for k in selection),
                     overlap_cutoff=SOURCE.overlap.CUTOFF, cohort=file.name,
                     cohort_sha256=portable_voc.hash_file(file), source_sha256=sources,
                     scope="Frozen author training partition. Numeric representations match the registered "
                           "evaluation protocol. Exact and near-duplicate question fingerprints are "
                           "screened against all registered independent cohorts; no predictions or evaluation "
                           "labels enter the screen. No generation or changes to the ongoing independent run.")
        (staged / "EXPOSURE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps({k: audit[k] for k in ("qualified", "after_held_overlap_screen", "questions",
         "numeric_options_regraded", "representations", "cohort_sha256")}, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
