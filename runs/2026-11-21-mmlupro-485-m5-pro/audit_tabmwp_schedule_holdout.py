"""Register and evaluate the frozen schedule action on a separate author-dev bank."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha1
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from scipy.stats import beta

from reserve_fresh_numeric_panels import CHOICES, SOURCE, TAB_RELEASE, TAB_SHA, TAB_SOURCE, select
from stage_tabmwp_development import NAME as TRAIN, candidates, held_context
from stochastic_voc.budget_online import utc
from tabmwp_schedule_tool_development import NAME as TRAIN_METRICS, propose
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "tabmwp-schedule-tool-holdout"


def prepare(root, cache):
    root, cache = root.resolve(), cache.resolve()
    development = cache / "problems_dev.json"
    receipt = development.with_suffix(".source.json")
    info = json.loads(receipt.read_text())
    assert (info["revision"], info["author_partition"]) == (TAB_RELEASE, "dev")
    data = development.read_bytes()
    assert portable_voc.hash_file(development) == info["sha256"] and len(data) == info["bytes"]
    assert sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == info["git_blob_sha1"]
    rows = json.loads(data)
    assert len(rows) == info["author_records"]
    test_path = cache / TAB_SOURCE.name
    assert portable_voc.hash_file(test_path) == TAB_SHA
    test_rows = json.loads(test_path.read_text())
    official = root / "mmlupro-prompt-batch-independent-fresh"
    excluded, official_ids, sources = held_context(official, test_rows)
    train_proof = root / TRAIN / "EXPOSURE_AUDIT.json"
    registered_train = json.loads(train_proof.read_text())
    assert registered_train["author_split_verified"] == "train" and not registered_train["model_run"]
    cohort = train_proof.parent / registered_train["cohort"]
    assert portable_voc.hash_file(cohort) == registered_train["cohort_sha256"]
    author_train = cache / "problems_train.json"
    assert portable_voc.hash_file(author_train) == registered_train["author_source"]["sha256"]
    authored_train = json.loads(author_train.read_text())
    train_ids = set()
    for row in map(json.loads, cohort.read_text().splitlines()):
        key = row["id"]
        assert key.startswith("tabmwp:train:") and key not in train_ids
        train_ids.add(key)
        excluded[key + ":rendered"] = SOURCE.overlap.trigrams(row["question"].rsplit(CHOICES, 1)[0])
        excluded[key + ":authored"] = SOURCE.overlap.trigrams(authored_train[key.split(":", 2)[-1]]["question"])
    assert len(train_ids) == registered_train["questions"]
    parsed, stems = candidates(rows)
    # The converter is label- and format-compatible with train. Only its
    # source identity changes when called for the author's dev partition.
    panel, questions = {}, {}
    for prior, row in parsed.items():
        key = prior.replace("tabmwp:train:", "tabmwp:dev:", 1)
        assert prior.startswith("tabmwp:train:") and key not in panel
        panel[key] = dict(row, id=key, source_split="dev")
        questions[key] = stems[prior]
    assert not set(panel) & (official_ids | train_ids)
    identities, after = select(panel, questions, excluded, NAME)
    assert identities and len(identities) == len(set(identities))
    frozen_tool = Path(propose.__code__.co_filename).resolve()
    tool_hash = portable_voc.hash_file(frozen_tool)
    training_report = root / TRAIN_METRICS / "AUDIT.json"
    training = json.loads(training_report.read_text())
    assert training["runner_sha256"] == tool_hash and training["cohort_sha256"] == registered_train["cohort_sha256"]
    assert not training["model_run"]
    sources.update({str(path): portable_voc.hash_file(path) for path in (
        development, receipt, test_path, author_train, cohort, train_proof, training_report, frozen_tool,
        Path(__file__).resolve(), Path(select.__code__.co_filename).resolve(),
        Path(candidates.__code__.co_filename).resolve(), Path(SOURCE.overlap.__file__).resolve())})
    payload = "".join(json.dumps(panel[k], ensure_ascii=False) + "\n" for k in identities)
    output = root / NAME
    if output.exists():
        plan = json.loads((output / "REGISTRATION.json").read_text())
        pinned_cohort = output / plan["cohort"]
        assert plan["source_sha256"] == sources and payload == pinned_cohort.read_text()
        assert portable_voc.hash_file(pinned_cohort) == plan["cohort_sha256"]
        print(plan["questions"], "already registered")
        return
    with TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / NAME
        staged.mkdir(mode=0o700)
        file = staged / f"cohort{len(identities)}.jsonl"
        file.write_text(payload)
        plan = dict(created=utc(), mode="held_action_diagnostic", role="author_dev",
            author_source=info, author_split_verified="dev", independent_run_unchanged=True,
            excludes_action_development_questions=len(train_ids),
            excludes_registered_evaluation_questions=len(official_ids),
            qualified=len(panel), after_overlap_screen=after, questions=len(identities),
            overlap_cutoff=SOURCE.overlap.CUTOFF,
            representations=Counter(panel[k]["representation"] for k in identities),
            cohort=file.name, cohort_sha256=portable_voc.hash_file(file), frozen_action_sha256=tool_hash,
            source_sha256=sources, model_run=False,
            scope="Held action diagnostic. Exclude exact or near-duplicate prompts from both the "
                  "action-development bank and the registered current model evaluation. Selection "
                  "does not inspect action predictions or use evaluation answers. The candidate "
                  "and registered standalone model run are unchanged.")
        (staged / "REGISTRATION.json").write_text(json.dumps(plan, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps({k: plan[k] for k in ("questions", "qualified", "after_overlap_screen", "representations",
        "frozen_action_sha256")}, indent=2))


def binomial_exact(hits, total):
    if not total:
        return None
    return [float(beta.ppf(.025, hits, total - hits + 1)) if hits else 0.,
            float(beta.ppf(.975, hits + 1, total - hits)) if hits < total else 1.]


def evaluate(root):
    folder = root / NAME
    plan_file = folder / "REGISTRATION.json"
    plan = json.loads(plan_file.read_text())
    assert plan["mode"] == "held_action_diagnostic" and plan["author_split_verified"] == "dev"
    assert all(portable_voc.hash_file(Path(p)) == h for p, h in plan["source_sha256"].items())
    assert portable_voc.hash_file(Path(propose.__code__.co_filename)) == plan["frozen_action_sha256"]
    file = folder / plan["cohort"]
    assert portable_voc.hash_file(file) == plan["cohort_sha256"]
    subjects = list(map(json.loads, file.read_text().splitlines()))
    assert len(subjects) == plan["questions"] and all(row["source_split"] == "dev" for row in subjects)
    start = perf_counter()
    answers = [propose(row["question"]) for row in subjects]
    wall = perf_counter() - start
    totals, types, rules = Counter(), defaultdict(Counter), defaultdict(Counter)
    for row, result in zip(subjects, answers, strict=True):
        grouped = types[row["representation"]]
        grouped["questions"] += 1
        if result is None:
            continue
        value, route = result
        hit = int(grade_answer(r"\boxed{" + str(value) + "}", row["answer"], row["grader"]).correct)
        rules[route].update(proposed=1, correct=hit)
        grouped.update(proposed=1, correct=hit)
        totals.update(proposed=1, correct=hit)
    n, correct = totals["proposed"], totals["correct"]
    audit = dict(registration_sha256=portable_voc.hash_file(plan_file), questions=len(subjects),
        proposed=n, correct=correct, abstained=len(subjects)-n, cpu_seconds=wall,
        precision95=binomial_exact(correct,n), by_representation=types, by_rule=rules,
        model_run=False, scope="Held author-dev action diagnostic on a pinned deterministic CPU "
            "proposal function. Whole-cohort counts include abstentions. The sampled physical "
            "time is for table lookup and calculation only. Separate from the registered "
            "model comparison, with no effect on its go/no-go decision.")
    dest = folder / "AUDIT.json"
    if dest.exists():
        previous = json.loads(dest.read_text())
        ignored = {"cpu_seconds"}
        assert {k: v for k, v in previous.items() if k not in ignored} == {
            k: v for k, v in json.loads(json.dumps(audit)).items() if k not in ignored}
    else:
        tmp = folder / "AUDIT.next"
        tmp.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    register = modes.add_parser("prepare")
    register.add_argument("root", type=Path)
    register.add_argument("cache", type=Path)
    score = modes.add_parser("evaluate")
    score.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.cache)
    else:
        evaluate(args.root)
