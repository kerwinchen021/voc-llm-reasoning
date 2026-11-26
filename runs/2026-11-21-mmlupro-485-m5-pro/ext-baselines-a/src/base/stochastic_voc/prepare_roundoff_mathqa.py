"""Prepare a disjoint MathQA numeric-choice evaluation for the guarded policy."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
from zipfile import ZipFile

from stochastic_voc import evidence_restart_scale_confirm as scale
from stochastic_voc import prepare_matched_asdiv as exposure
from stochastic_voc.data import digest, write
from stochastic_voc.online import append


NAME = "roundoff-mathqa-v1"
ROOT = scale.ROOT.with_name(NAME)
SOURCE = Path("outputs/pinned-mathqa/author-release.zip")
SOURCE_SHA = "7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a"
COHORT = ROOT / "cohort400.jsonl"
COUNT = 400
LABEL = re.compile(r"(?<!\w)([abcde])\s*\)\s*", re.I)
SCALAR = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?")


def numeric_options(text):
    markers = list(LABEL.finditer(text))
    if len(markers) != 5 or ''.join(m[1].lower() for m in markers) != "abcde":
        return None
    choices = {}
    for i, m in enumerate(markers):
        end = markers[i+1].start() if i+1 < len(markers) else len(text)
        part = text[m.end():end].strip(" ,;")
        part = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", part)
        if not SCALAR.fullmatch(part):
            return None
        compact = ''.join(part.split())
        try:
            left, sep, right = compact.partition("/")
            value = Fraction(left) / Fraction(right) if sep else Fraction(left)
        except (ValueError, ZeroDivisionError):
            return None
        choices[m[1].lower()] = (compact, value)
    return choices if len({value for _, value in choices.values()}) == 5 else None


def corpus_aliases(targets):
    import pyarrow.parquet as pq

    seen = set()
    assert digest(exposure.PIN) == exposure.SOURCE_SHA
    with ZipFile(exposure.PIN) as z:
        name = next(p for p in z.namelist() if p.endswith("/dataset/ASDiv.xml"))
        seen.update(exposure.signature(p.findtext("Body") + " " + p.findtext("Question"))
                    for p in ElementTree.fromstring(z.read(name)).iter("Problem"))
    for row in json.loads(Path("outputs/pinned-svamp/SVAMP.json").read_text()):
        seen.add(exposure.signature(row["Body"] + " " + row["Question"]))
    for row in json.loads(Path("outputs/pinned-cogcomp-arithmetic/questions.json").read_text()):
        seen.add(exposure.signature(row["sQuestion"]))
    invent = Path("work/exposure-inventory-stochastic-20261118/INVENTORY.json")
    for item in json.loads(invent.read_text())["pinned_sources"].values():
        assert digest(item["path"]) == item["sha256"]
        col = pq.read_table(item["path"], columns=["question"]).column("question")
        seen.update(map(exposure.signature, col.to_pylist()))
    names = subprocess.check_output([
        "rg", "--files", "-uuu", "research", "configs", "examples", "outputs", "artifacts", "work",
        "-g", "*.json", "-g", "*.jsonl", "-g", "!**/site-packages/**", "-g", "!**/node_modules/**",
    ], text=True).splitlines()
    project = set()
    for name in names:
        path = Path(name)
        if path.name == "confirmation80.jsonl":
            continue
        try:
            with path.open() as f:
                if path.suffix == ".json":
                    exposure.aliases(json.load(f), targets, project)
                else:
                    for line in f:
                        if line.strip():
                            exposure.aliases(json.loads(line), targets, project)
        except (ValueError, UnicodeDecodeError, FileNotFoundError):
            continue
    return (seen | project) & targets, len(names)


def prepare():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    assert digest(SOURCE) == SOURCE_SHA
    with ZipFile(SOURCE) as z:
        test = json.loads(z.read("test.json"))
        cross = {' '.join(r["Problem"].casefold().split()) for part in ("train.json", "dev.json")
                 for r in json.loads(z.read(part))}
    assert len(test) == 2985
    candidates = []
    for i, row in enumerate(test):
        body = ' '.join(row["Problem"].split())
        group = exposure.signature(body)
        if body.casefold() in cross:
            continue
        options = numeric_options(row["options"])
        key = row["correct"].strip().lower()
        if not options or key not in options:
            continue
        text = body + " Answer choices are " + ", ".join(x for x, _ in options.values()) + ". Give the numerical value."
        record = {"id": f"mathqa:test:{i}", "question": text, "answer": str(options[key][1]), "grader": "numeric_v2"}
        candidates.append((group, record))
    if len({g for g, _ in candidates}) < COUNT:
        raise ValueError("Insufficient body-distinct scalar choices in the pinned author test split")
    targets = {g for g, _ in candidates} | {exposure.signature(r["question"]) for _, r in candidates}
    seen, scanned = corpus_aliases(targets)
    eligible = []
    groups = set()
    for group, row in sorted(candidates, key=lambda k: sha256(f"{NAME}|{k[1]['id']}".encode()).digest()):
        if group in seen or group in groups or exposure.signature(row["question"]) in seen:
            continue
        groups.add(group)
        eligible.append(row)
    if len(eligible) < COUNT:
        raise ValueError(f"Exposure checks left {len(eligible)} unique groups")
    selected = eligible[:COUNT]
    ROOT.mkdir()
    with COHORT.open("x") as handle:
        for row in selected:
            append(handle, row)
    write(ROOT/"EXPOSURE_AUDIT.json", dict(author_release_sha256=SOURCE_SHA, author_url="https://math-qa.github.io/math-QA/",
        author_split="test", author_questions=len(test), eligible_groups=len(eligible), files_scanned=scanned,
        rule="Five unique scalar options. Exclude exact questions in the author train and dev splits. "
             "Number-masked question grouping excludes internal duplicates and known project data. "
             "Ranked by hashed IDs. Both policy arms receive identical numeric choices.",
        reserved_gsm8k80_opened=False, ids=[r["id"] for r in selected]))
    print(json.dumps(dict(questions=len(selected), eligible=len(eligible), existing_aliases=len(seen), scanned=scanned)))


if __name__ == "__main__":
    prepare()
