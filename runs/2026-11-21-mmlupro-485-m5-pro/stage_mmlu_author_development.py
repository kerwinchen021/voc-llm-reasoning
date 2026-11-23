"""Stage new scalar-choice MMLU development inputs from non-test author partitions."""

from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from reserve_fresh_numeric_panels import CHOICES, MMLU_RELEASE, SOURCE, TAB_SHA, option, packed, scalar_forms, select
from stage_tabmwp_development import held_context
from stochastic_voc.budget_online import utc
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "mmlu-author-nontest-development"
PARTITIONS = ("dev", "validation", "auxiliary_train")
CATEGORIES = (("mathematics", "math"), ("physics", "physics"), ("chemistry", "chemistry"),
              ("biology", "biology"), ("economics", "economics"), ("computer_science", "computer science"))


def convert(path, partition, panel, stems):
    count = 0
    for index, row in enumerate(SOURCE.pq.read_table(path).to_pylist()):
        count += 1
        choices, answer = row["choices"], row["answer"]
        if len(choices) != 4 or not 0 <= answer < len(choices):
            continue
        values = [scalar_forms.scalar(item) for item in choices]
        unit = ""
        if None in values:
            units = [option(item) for item in choices]
            if None in units or len({u for _, u in units}) != 1:
                continue
            values, labels = zip(*units, strict=True)
            unit = labels[0]
        if len(set(values)) != len(choices):
            continue
        stem = " ".join(row["question"].split())
        if not stem or CHOICES in stem:
            continue
        key = f"mmlu:{partition}:{index}"
        subject = row["subject"] or "unspecified"
        category = next((name for suffix, name in CATEGORIES if subject.endswith(suffix)), subject)
        prompt = stem + (f" Express the answer in {unit}." if unit else "")
        assert key not in panel
        panel[key] = packed(key, prompt, choices, values, values[answer], category,
                            source_split=partition, source_subject=subject, source_unit=unit)
        stems[key] = stem
    return count


def stage(root, mmlu_cache, tab_cache):
    root = root.resolve()
    panel, stems, author, sources = {}, {}, {}, {}
    for partition in PARTITIONS:
        path = mmlu_cache.resolve() / f"author-{partition}.parquet"
        descriptor = path.with_suffix(".source.json")
        info = json.loads(descriptor.read_text())
        assert info["partition"] == partition and info["revision"] == MMLU_RELEASE
        assert (portable_voc.hash_file(path), path.stat().st_size) == (info["sha256"], info["bytes"])
        assert convert(path, partition, panel, stems) == info["author_records"]
        author[partition] = info
        sources.update({str(path): info["sha256"], str(descriptor): portable_voc.hash_file(descriptor)})
    pinned_tab = tab_cache.resolve() / "problems_test.json"
    assert portable_voc.hash_file(pinned_tab) == TAB_SHA
    exposed, held_ids, registered = held_context(root / "mmlupro-prompt-batch-independent-fresh",
                                                 json.loads(pinned_tab.read_text()))
    sources.update(registered)
    sources[str(pinned_tab)] = TAB_SHA
    original = root / "mmlupro-cap512-independent-847" / "cohort847.jsonl"
    sources[str(original)] = portable_voc.hash_file(original)
    for row in map(json.loads, original.read_text().splitlines()):
        exposed[row["id"] + ":previous"] = SOURCE.overlap.trigrams(row["question"].rsplit(CHOICES, 1)[0])
    assert not set(panel) & held_ids
    selected, screened = select(panel, stems, exposed, NAME)
    assert selected and len(set(selected)) == len(selected)
    options = 0
    for key in selected:
        row = panel[key]
        answer = row["answer"]
        offered = row["question"].split(CHOICES, 1)[1].split(". Give the numerical value.", 1)[0].split(", ")
        assert len(offered) == 4 and offered.count(answer) == 1
        for value in offered:
            assert grade_answer(r"\boxed{" + value + "}", answer, row["grader"]).correct == (value == answer)
            options += 1
    for source in (Path(__file__), Path(select.__code__.co_filename), Path(SOURCE.overlap.__file__)):
        sources[str(source.resolve())] = portable_voc.hash_file(source)
    output = root / NAME
    body = "".join(json.dumps(panel[key], ensure_ascii=False) + "\n" for key in selected)
    if output.exists():
        audit = json.loads((output / "EXPOSURE_AUDIT.json").read_text())
        assert audit["source_sha256"] == sources and body == (output / audit["cohort"]).read_text()
        print(audit["questions"], "already staged")
        return
    with TemporaryDirectory(dir=root) as directory:
        work = Path(directory) / NAME
        work.mkdir(mode=0o700)
        roster = work / f"cohort{len(selected)}.jsonl"
        roster.write_text(body)
        audit = dict(created=utc(), role="development_only", model_run=False, author_source=author,
            qualified=len(panel), after_overlap_screen=screened, questions=len(selected), options_regraded=options,
            registered_evaluation_questions=len(held_ids), previous_validation_questions=847,
            source_partitions=Counter(panel[key]["source_split"] for key in selected),
            categories=Counter(panel[key]["category"] for key in selected), overlap_cutoff=SOURCE.overlap.CUTOFF,
            cohort=roster.name, cohort_sha256=portable_voc.hash_file(roster), source_sha256=sources,
            scope="Author dev, validation and auxiliary train are development material only. Use "
                  "registered question text for isolation screening and use no model outputs. "
                  "Do not evaluate the next candidate on this development bank.")
        (work / "EXPOSURE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
        work.rename(output)
    print(json.dumps({k: audit[k] for k in ("qualified", "questions", "options_regraded", "source_partitions")}, indent=2))


if __name__ == "__main__":
    stage(*(Path(value) for value in sys.argv[1:]))
