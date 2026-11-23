"""Verify the sealed questions and prepare a paired schedule without loading a model."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from mlx_lm.utils import load_tokenizer

from mmlupro_fresh_panel_preflight import ARMS, batch_plan, registered_ids
from mmlupro_route_confirmation import BATCH, REG, SEEDS, options
import portable_voc
from reserve_next_author_numeric import NAME
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer, numeric_value
from voc_baseline.inference import HFBackend


def run(root):
    folder = root / NAME
    exposure = folder / "EXPOSURE_AUDIT.json"
    audit = json.loads(exposure.read_text())
    assert audit["model_run"] is False
    assert all(portable_voc.hash_file(Path(path)) == digest for path, digest in audit["source_sha256"].items())
    previous = root / "mmlupro-prompt-batch-independent-fresh"
    registration = json.loads((previous / "REGISTRATION.json").read_text())
    prior_plan = previous / "PANEL_PLAN.json"
    assert portable_voc.hash_file(prior_plan) == registration["artifacts"]["PANEL_PLAN.json"]
    old_panels = json.loads(prior_plan.read_text())["panels"]
    seen = set().union(*(registered_ids(path) for path in (REG, portable_voc.CROSS,
                        root / "mmlupro-cap512-independent-847" / "REGISTRATION.json")))
    for panel in old_panels.values():
        source = previous / panel["cohort"]
        assert portable_voc.hash_file(source) == panel["cohort_sha256"]
        seen.update(row["id"] for row in map(json.loads, source.read_text().splitlines()))
    model = portable_voc.MODEL.parent
    artifacts = {filename: portable_voc.hash_file(model / filename)
                 for filename in ("tokenizer.json", "tokenizer_config.json", "config.json")}
    settings = json.loads((model / "config.json").read_text())
    tokenizer = load_tokenizer(model, eos_token_ids=settings["eos_token_id"])
    template_sha = sha256(tokenizer.chat_template.encode()).hexdigest()
    q_path = portable_voc.source_path(registration["original"]["path"])
    assert portable_voc.hash_file(q_path) == portable_voc.Q_SHA
    original = json.loads(q_path.read_text())["collection_manifest"]["model"]
    assert template_sha == original["chat_template_sha256"]
    encoder = SimpleNamespace(tokenizer=tokenizer, encode=lambda text: tokenizer.encode(text, add_special_tokens=False))
    panels = {}
    for name, panel in audit["panels"].items():
        path = folder / panel["cohort"]
        assert portable_voc.hash_file(path) == panel["cohort_sha256"]
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert len(rows) == panel["questions"]
        if not rows:
            continue
        problems, meta = load_problems(DataConfig(source="jsonl", split="test", partition="all", limit=None, path=str(path)))
        bank = {problem.id: problem for problem in problems}
        assert meta["sha256"] == panel["cohort_sha256"] and len(bank) == len(rows)
        assert seen.isdisjoint(bank)
        seen.update(bank)
        lengths = []
        verified = 0
        for row in rows:
            problem = bank[row["id"]]
            assert (problem.question, problem.answer, problem.grader) == (row["question"], row["answer"], "numeric_v2")
            offered = options(problem.question)
            selected = [numeric_value(value) == numeric_value(problem.answer) for value in offered]
            assert len(set(map(numeric_value, offered))) == len(row["author_options"]) == len(offered)
            assert sum(selected) == 1
            assert [grade_answer(r"\boxed{" + value + "}", problem.answer, problem.grader).correct
                    for value in offered] == selected
            verified += len(offered)
            token_ids = HFBackend.prepare(encoder, problem.question)
            assert 0 < len(token_ids) < 8192 and all(type(t) is int for t in token_ids)
            lengths.append(len(token_ids))
        assert verified == panel["options_regraded"]
        schedule = batch_plan(name, rows)
        panels[name] = dict(questions=len(rows), cohort=str(path.relative_to(root)), checked_options=verified,
                            cohort_sha256=panel["cohort_sha256"], author=panel["author"],
                            input_token_range=[min(lengths),max(lengths)], paired_batches=len(schedule)*len(SEEDS),
                            states=len(rows)*len(SEEDS), schedule=schedule)
    report = dict(candidate_registered=False, model_run=False, original70_sha256=portable_voc.Q_SHA,
                  runner_sha256=portable_voc.hash_file(Path(__file__)),
                  exposure_sha256=portable_voc.hash_file(exposure), tokenizer_sha256=artifacts,
                  chat_template_sha256=template_sha, seeds=list(SEEDS), arms=list(ARMS), batch_size=BATCH,
                  accuracy_delta_min_pp=.10, generated_saving_min_pct=50, panels=panels,
                  scope="Verify candidate holdout panels in the production prompt, tokenizer and grader. "
                        "Preserve source-level results and do not fit on these panels. A new frozen-candidate "
                        "registration is required before physical comparison.")
    path = folder / "PANEL_PREFLIGHT.json"
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == text
    else:
        pending = path.with_suffix(".next")
        pending.write_text(text)
        pending.replace(path)
    print({name: {key: panel[key] for key in ("questions", "checked_options", "paired_batches", "states")}
           for name, panel in panels.items()})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
