from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import RunConfig
from .data import Problem, load_problems
from .grading import ensure_graders, grade_answer
from .inference import FixtureBackend, HFBackend, PROMPT, derived_seed


def solve(backend, problem: Problem, budget: int, answer_budget: int, seed: int) -> dict:
    record = {
        "problem_id": problem.id, "question": problem.question,
        "gold": problem.answer, "grader": problem.grader,
        "reasoning_budget": budget, "answer_budget": answer_budget, "seed": seed,
        "fixture_only": backend.fixture_only, "correct": False,
        "status": "runtime_error", "error": None, "prediction": None,
        "prompt_token_ids": [], "reasoning": None, "answer": None,
        "finalization_token_ids": [],
        "cost": {
            "generated_tokens": 0, "input_tokens_submitted": 0,
            "inference_calls": 0, "tool_calls": 0, "controller_s": 0.0,
            "inference_s_completed_calls": 0.0, "solver_s": 0.0,
            "grading_s": 0.0, "complete": False,
        },
    }
    cost = record["cost"]
    started = time.perf_counter()
    try:
        # Only the question reaches the inference backend; gold is for grading.
        prefix = backend.prepare(problem.question)
        record["prompt_token_ids"] = prefix
        cost["inference_calls"] += 1
        cost["input_tokens_submitted"] += len(prefix)
        reason = backend.generate(prefix, budget, derived_seed(seed, problem.id, "reason"), reasoning=True)
        record["reasoning"] = asdict(reason)
        cost["generated_tokens"] += len(reason.token_ids)
        cost["inference_s_completed_calls"] += reason.elapsed_s
        if len(reason.token_ids) > budget:
            raise ValueError("Backend exceeded the reasoning budget")
        if reason.finish_reason == "eos":
            record["status"] = "premature_eos"
            cost["complete"] = True
            return record
        suffix = backend.finalization_suffix(reason)
        record["finalization_token_ids"] = suffix
        # Preserve the original prefix exactly, including generated token IDs.
        final_prefix = prefix + reason.token_ids + suffix
        cost["inference_calls"] += 1
        cost["input_tokens_submitted"] += len(final_prefix)
        final = backend.generate(
            final_prefix, answer_budget,
            derived_seed(seed, problem.id, f"answer:{budget}"), reasoning=False,
        )
        record["answer"] = asdict(final)
        cost["generated_tokens"] += len(final.token_ids)
        cost["inference_s_completed_calls"] += final.elapsed_s
        if len(final.token_ids) > answer_budget:
            raise ValueError("Backend exceeded the answer budget")
        cost["complete"] = True
        cost["solver_s"] = time.perf_counter() - started
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    finally:
        cost["solver_s"] = time.perf_counter() - started

    grading_started = time.perf_counter()
    try:
        grade = grade_answer(record["answer"]["text"], problem.answer, problem.grader)
        record.update(asdict(grade))
    except Exception as exc:
        record.update(status="grading_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        cost["grading_s"] = time.perf_counter() - grading_started
    return record


def summarize(records: list[dict], config: RunConfig, expected_per_budget: int | None = None) -> list[dict]:
    summaries = []
    for budget in config.reasoning_budgets:
        rows = [r for r in records if r["reasoning_budget"] == budget]
        if not rows:
            continue
        n = len(rows)
        complete = [r for r in rows if r["cost"]["complete"]]
        grading_errors = sum(r["status"] in {"grading_error", "unresolved_gold"} for r in rows)
        runtime_errors = sum(r["status"] == "runtime_error" for r in rows)
        correct = sum(r["correct"] for r in rows)
        mean = lambda field: sum(r["cost"][field] for r in complete) / len(complete) if complete else None
        # Across seeds, this is pooled sample accuracy. It is not an uncertainty
        # estimate: seeds for the same original problem are correlated.
        summaries.append({
            "reasoning_budget": budget, "answer_budget": config.answer_budget,
            "fixture_only": config.backend == "fixture",
            "attempts": n, "problems": len({r["problem_id"] for r in rows}),
            "expected_attempts": expected_per_budget,
            "correct": correct, "accuracy": correct / n,
            "invalid_answers": sum(r["status"] in {"invalid_answer", "premature_eos"} for r in rows),
            "runtime_errors": runtime_errors, "grading_errors": grading_errors,
            "fully_measured_attempts": len(complete),
            "mean_generated_tokens_complete": mean("generated_tokens"),
            "mean_input_tokens_submitted_complete": mean("input_tokens_submitted"),
            "mean_inference_s_complete": mean("inference_s_completed_calls"),
            "mean_solver_s_all_attempts": sum(r["cost"]["solver_s"] for r in rows) / n,
            "score_ready_for_reporting": config.backend != "fixture" and not runtime_errors and not grading_errors and n == expected_per_budget,
        })
    return summaries


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run(config: RunConfig, output: Path) -> dict:
    config.validate()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new path to preserve existing runs")
    problems, data_metadata = load_problems(config.data)
    ensure_graders({p.grader for p in problems})
    # Validate numeric gold before spending inference compute.
    from .grading import numeric_value
    for problem in problems:
        if problem.grader == "numeric":
            numeric_value(problem.answer)
    setup_start = time.perf_counter()
    if config.backend == 'vllm':
        from .vllm_backend import VLLMBackend
        backend = VLLMBackend(config.model, config.sampling)
    else:
        backend = FixtureBackend() if config.backend == "fixture" else HFBackend(config.model, config.sampling)
    setup_s = time.perf_counter() - setup_start
    output.mkdir(parents=True, exist_ok=True)
    config_dict = config.to_dict()
    versions = {}
    for package in ("datasets", "math-verify"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    source_hash = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source_hash.update(path.name.encode() + b"\0" + path.read_bytes())
    manifest = {
        "schema_version": 1, "status": "running", "package_version": __version__,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "source_sha256": source_hash.hexdigest(), "versions": versions,
        "config": config_dict,
        "config_sha256": hashlib.sha256(json.dumps(config_dict, sort_keys=True).encode()).hexdigest(),
        "model": backend.metadata, "dataset": data_metadata,
        "prompt_template": PROMPT, "setup_s": setup_s,
        "expected_attempts": len(problems) * len(config.reasoning_budgets) * len(config.seeds),
        "cost_convention": {
            "generated_tokens": "Both phases, including any generated delimiters/EOS; inserted prompt tokens excluded",
            "input_tokens_submitted": "Sum of input lengths for both calls; includes re-prefill and inserted markers",
            "solver_s": "Both phases plus solver overhead, synchronized on GPU; excludes grading and model/data loading",
            "inference_s_completed_calls": "Completed generate calls, including prefill; partial failed calls may be unmeasured",
            "incomplete_cost": "Failed calls can consume unmeasured compute; complete=false means token counts are lower bounds",
            "scalar_cost": None,
            "note": "Raw units remain separate. No normalized lambda-weighted cost or FLOP claim.",
        },
        "limitations": [
            "Qwen3 adapter only; no confidence, metacognitive or learned controller implemented",
            "Two calls re-prefill the saved prefix; use the same convention for method comparisons",
            "No warm-up; first inference can include kernel initialization",
            "No confidence interval; multiple seeds do not create independent problems",
        ],
    }
    _write_json(output / "manifest.json", manifest)
    records = []
    run_start = time.perf_counter()
    try:
        with (output / "records.jsonl").open("x") as file:
            for budget in config.reasoning_budgets:
                for seed in config.seeds:
                    for problem in problems:
                        record = solve(backend, problem, budget, config.answer_budget, seed)
                        records.append(record)
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        file.flush()
                        print(f"[{len(records)}/{manifest['expected_attempts']}] budget={budget} {problem.id}: {record['status']}", flush=True)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        summary = summarize(records, config, len(problems) * len(config.seeds))
        manifest.update(attempts_written=len(records), run_wall_s=time.perf_counter() - run_start)
        _write_json(output / "manifest.json", manifest)
        _write_json(output / "summary.json", summary)
        if summary:
            with (output / "summary.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
    return {"output": str(output), "fixture_only": backend.fixture_only, "summary": summary}
