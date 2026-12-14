"""Confirm the frozen v60 decode policy on a larger, disjoint AllArith cohort."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from stochastic_voc import checkpoint_cost_forecast as checkpoint
from stochastic_voc import evidence_restart as run
from stochastic_voc import evidence_restart_confirm as prior
from stochastic_voc import prepare_matched_asdiv as exposure
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_controller.pipeline import read_jsonl, settings


NAME = "v60-scale-confirm-v1"
ROOT = run.ROOT.with_name(NAME)
REGISTRATION = ROOT / "REGISTRATION.json"
OUTPUT = Path("outputs/stochastic-v60-scale-confirm-v1-metal")
SEEDS = (100711, 100721)
COUNT = 384


def select():
    import pyarrow.parquet as pq

    cogcomp = Path("outputs/pinned-cogcomp-arithmetic")
    audit_path = run.ROOT.with_name(run.JOB+"-allarith-slate") / "EXPOSURE_AUDIT.json"
    audit = json.loads(audit_path.read_text())
    source_hashes = audit["source_hashes"]
    assert all(digest(path) == h for path, h in source_hashes.items())
    source_rows = json.loads((cogcomp/"questions.json").read_text())
    ids = {int(i) for f in cogcomp.glob("fold*.txt") for i in f.read_text().split()}
    assert len(ids) == audit["author_subset_items"]
    by_id = {row["iIndex"]: row for row in source_rows}
    questions = {i: " ".join(by_id[i]["sQuestion"].split()) for i in ids}
    bodies = {i: exposure.signature(q) for i, q in questions.items()}
    all_domains = set(bodies.values())
    previous = read_jsonl(prior.REG.with_name("cohort.jsonl"))
    seen = {exposure.signature(row["question"]) for row in previous}
    original_panel_set = {row["id"] for row in previous}
    if digest(exposure.PIN) != exposure.SOURCE_SHA:
        raise ValueError("ASDiv release changed")
    with ZipFile(exposure.PIN) as z:
        name = next(p for p in z.namelist() if p.endswith("/dataset/ASDiv.xml"))
        for p in ElementTree.fromstring(z.read(name)).iter("Problem"):
            seen.add(exposure.signature(p.findtext("Body") + " " + p.findtext("Question")))
    svamp_file = Path("outputs/pinned-svamp/SVAMP.json")
    for row in json.loads(svamp_file.read_text()):
        seen.add(exposure.signature(row["Body"] + " " + row["Question"]))
    inventory = json.loads(Path("work/exposure-inventory-stochastic-20261118/INVENTORY.json").read_text())
    for item in inventory["pinned_sources"].values():
        assert digest(item["path"]) == item["sha256"]
        prompts = pq.read_table(item["path"], columns=["question"]).column("question").to_pylist()
        seen.update(map(exposure.signature, prompts))
    filenames = subprocess.check_output([
        "rg", "--files", "-uuu", "research", "configs", "examples", "outputs", "artifacts", "work",
        "-g", "*.json", "-g", "*.jsonl", "-g", "!**/site-packages/**", "-g", "!**/node_modules/**",
    ], text=True).splitlines()
    aliases = set()
    exposure_inputs = {}
    for name in filenames:
        path = Path(name)
        if path.name == "confirmation80.jsonl":
            continue
        before = len(aliases)
        try:
            with path.open() as file:
                if path.suffix == ".json":
                    exposure.aliases(json.load(file), all_domains, aliases)
                else:
                    for line in file:
                        if line.strip():
                            exposure.aliases(json.loads(line), all_domains, aliases)
        except (ValueError, UnicodeDecodeError, FileNotFoundError):
            continue
        if len(aliases) > before:
            exposure_inputs[str(path)] = digest(path)
    seen.update(aliases)
    eligible = []
    used = set()
    for i in sorted(ids, key=lambda n: sha256(f"{NAME}|cogcomp:allarith:{n}".encode()).digest()):
        key = f"cogcomp:allarith:{i}"
        body = bodies[i]
        if body in seen or body in used or key in original_panel_set or "?" not in questions[i]:
            continue
        values = by_id[i]["lSolutions"]
        if len(values) != 1:
            continue
        try:
            gold = str(Fraction(str(values[0])))
        except ValueError:
            continue
        used.add(body)
        eligible.append(dict(id=key, question=questions[i], answer=gold, grader="numeric_v2"))
    if len(eligible) < COUNT:
        raise ValueError(f"Only {len(eligible)} fresh question groups are available")
    selected = eligible[:COUNT]
    details = dict(author_source=audit["source_url"], source_hashes=source_hashes, files_scanned=len(filenames),
                   project_alias_evidence=exposure_inputs, eligible_groups=len(eligible),
                   exposure_protocol="One problem per number-masked question. Exclude earlier cohorts, full pinned "
                     "ASDiv/SVAMP/GSM8K text matches, and project-wide question aliases. Selection ranks by question ID.",
                   excludes_v60_confirm224=True, reserved_gsm8k80_opened=False,
                   numbers_used_in_ranking=False, ids=[r["id"] for r in selected])
    return selected, details


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    base = verify_inputs(prior.REG, digest(prior.REG))
    calibration_path = prior.TEST_OUT / "CHECKPOINT_COST_AUDIT.json"
    calibration = json.loads(calibration_path.read_text())["metrics"]["AllArith"]
    count = calibration["questions"]
    assert count == 128
    scales = {k: calibration[k]["mean_actual"]/calibration[k]["mean_forecast"]
              for k in ("query_only", "checkpoint")}
    selected, exposure_certificate = select()
    ROOT.mkdir()
    cohort = ROOT / "cohort384.jsonl"
    with cohort.open("x") as file:
        for row in selected:
            append(file, row)
    exposure_path = ROOT / "EXPOSURE_AUDIT.json"
    write(exposure_path, exposure_certificate)
    cfg = json.loads(prior.REG.with_name("run.json").read_text())
    cfg.update(name=NAME, seeds=list(SEEDS))
    cfg["data"]["path"] = cohort.name
    write(ROOT/"run.json", cfg)
    write(ROOT/"controller.json", json.loads(prior.REG.with_name("controller.json").read_text()))
    files = {Path(p) for p in base["sha256"] if p.endswith(".py")}
    files.update((cohort, exposure_path, ROOT/"run.json", ROOT/"controller.json", run.FROZEN,
                  prior.FORECAST, checkpoint.LOCK, calibration_path, Path(base["original"]["path"]),
                  Path(__file__), prior.REG))
    write(REGISTRATION, dict(job=NAME, created_utc=utc(), development=False, selected=base["selected"],
          ids=exposure_certificate["ids"], arms=["original70", "candidate"], seeds=list(SEEDS),
          original=base["original"], weights_frozen=True, frozen_v60_unchanged=True,
          baseline="Original70, elapsed-time paired in randomized arm order",
          analysis="Report every seed and paired 95% bootstrap intervals resampling eight-question packs. "
                   "Compare the unchanged v60 policy with Original70 for accuracy, output cost, and hardware time.",
          secondary_forecast_calibration=dict(source_questions=count, form="domain-specific mean ratio", scales=scales),
          sha256={str(p): digest(p) for p in sorted(files)}))
    print(json.dumps(dict(questions=len(selected), eligible=exposure_certificate["eligible_groups"],
                          cost_scales=scales, registration_sha256=digest(REGISTRATION))))


def audit():
    plan = verify_inputs(REGISTRATION, digest(REGISTRATION))
    manifest = json.loads((OUTPUT/"manifest.json").read_text())
    assert manifest["status"] == "complete" and not manifest["errors"] and manifest["states"] == 2*COUNT
    config, _ = settings(ROOT/"controller.json")
    bank = {p.id: p for p in load_problems(config.data)[0]}
    table = np.empty((COUNT//8, len(SEEDS), 2, 3))
    lexical_model = json.loads(prior.FORECAST.read_text())
    trace_model = json.loads(checkpoint.LOCK.read_text())["model"]
    forecasts, routes, positives = [], Counter(), set()
    for batch in read_jsonl(OUTPUT/"batches.jsonl"):
        g, seed = batch["group"], batch["seed"]
        index = SEEDS.index(seed)
        assert (g,index) not in positives
        positives.add((g,index))
        expected = plan["ids"][g*8:g*8+8]
        for a, arm in enumerate(plan["arms"]):
            result = batch["arms"][arm]
            rows = result["rows"]
            assert [r["problem_id"] for r in rows] == expected and all(r["seed"] == seed for r in rows)
            for r in rows:
                problem = bank[r["problem_id"]]
                if arm == "candidate":
                    message = r["accepted"]
                    routes[r["route"]] += 1
                    native = checkpoint.trace_features(problem.question, r["state"])
                    forecasts.append((prior.prediction(lexical_model, problem.question),
                                      checkpoint.predict(trace_model, native[None])[0], r["output_tokens"]))
                else:
                    current = r["raw"]["answer"]
                    message = current["text"] if current else ""
                    assert r["ledger"]["first"] == r["raw"]["cost"]["generated_tokens"]
                assert short.score(problem,message) == r["correct"]
                assert sum(r["ledger"].values()) == r["output_tokens"] > 0
            table[g,index,a] = [np.mean([r["correct"] for r in rows]),
                                np.mean([r["output_tokens"] for r in rows]), result["wall"]/8]
    assert len(positives) == COUNT//4 and np.isfinite(table).all()
    mean = table.mean(axis=(0,1))
    fold = table.mean(axis=1)
    rng = np.random.default_rng(100739)
    sample = fold[rng.integers(len(fold),size=(20000,len(fold)))].mean(axis=1)
    diff = sample[:,1,0]-sample[:,0,0]
    ci = np.quantile(diff,[.025,.975]).tolist()
    l,t,y = np.asarray(forecasts).T
    scales = plan["secondary_forecast_calibration"]["scales"]
    cost_summary = {k:checkpoint.measures(v,y) for k,v in (
        ("original_query",l),("original_checkpoint",t),
        ("allarith_calibrated_query",l*scales["query_only"]),
        ("allarith_calibrated_checkpoint",t*scales["checkpoint"]))}
    out = dict(questions=COUNT, states=manifest["states"], seeds=list(SEEDS), routes=dict(routes),
               endpoints={arm:dict(zip(("accuracy","tokens","seconds"),m,strict=True))
                          for arm,m in zip(plan["arms"],mean.tolist(),strict=True)},
               accuracy_delta=float(mean[1,0]-mean[0,0]), accuracy_ci95=ci,
               token_saving=float(1-mean[1,1]/mean[0,1]),
               saving_ci95=np.quantile(1-sample[:,1,1]/sample[:,0,1],[.025,.975]).tolist(),
               wall_saving=float(1-mean[1,2]/mean[0,2]),
               wall_ci95=np.quantile(1-sample[:,1,2]/sample[:,0,2],[.025,.975]).tolist(),
               seed_accuracy_changes=(table.mean(axis=0)[:,1,0]-table.mean(axis=0)[:,0,0]).tolist(),
               cost_forecasts=cost_summary, manifest_sha256=digest(OUTPUT/"manifest.json"),
               trace_sha256=digest(OUTPUT/"batches.jsonl"))
    write(OUTPUT/"AUDIT.json", out)
    print(json.dumps(out, indent=2))


def execute():
    run.collect(REGISTRATION, OUTPUT)
    audit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("register", "run", "audit"))
    {"register": register, "run": execute, "audit": audit}[parser.parse_args().mode]()
