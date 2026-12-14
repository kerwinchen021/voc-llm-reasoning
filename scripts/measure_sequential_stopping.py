"""Physically collect shared-prefix forks and seal online decisions before each fork."""
import argparse
import json
import os
from pathlib import Path
import time

from scripts.audit_compare_study import digest, require
from scripts.measure_quality_speed import make_backend, OUTPUT, WARMUP
from scripts.sequential_stopping import (BANK, FIT_N, EVAL_N, LEVELS, MAX_ANSWER, MODEL_ID, REVISION, SEED,
                                         causal_features, fit, forecasts, policy_grid, policy_id, should_stop)
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, write_json


def sample_seed(pid, level, kind):
    return derived_seed(SEED, pid, f"sequential:{level}:{kind}")


def collect_batch(backend, questions, head=None, seal=None, *, policy_names=None, decide=None):
    traces = [dict(id=q["id"], question=q["question"], prompt=backend.prepare(q["question"]), nodes=[])
              for q in questions]
    paths = [[] for _ in traces]
    active = list(range(len(traces)))
    policies = policy_names if decide is not None else (policy_grid() if head else ())
    live = [set(policies) for _ in traces]
    for level in LEVELS:
        if not active:
            break
        request = [(traces[i]["prompt"]+paths[i], 128, sample_seed(traces[i]["id"],level,"reason"), True)
                   for i in active]
        chunks = backend.generate_many(request)
        finals, final_order = [], []
        for i, chunk in zip(active, chunks, strict=True):
            trace = traces[i]
            paths[i].extend(chunk.token_ids)
            require(chunk.finish_reason in ("length","think_end","eos") and 0 < len(chunk.token_ids) <= 128
                    and (chunk.finish_reason != "length" or len(chunk.token_ids) == 128), "Invalid reasoning chunk")
            text = backend.tokenizer.decode(paths[i], skip_special_tokens=True)
            node = dict(level=level, reason_ids=list(paths[i]), reason_text=text, reason_finish=chunk.finish_reason,
                        reason_seed=sample_seed(trace["id"],level,"reason"), final_ids=[], final_text="",
                        final_seed=sample_seed(trace["id"],level,"final"), final_finish=None, suffix=[])
            trace["nodes"].append(node)
            if decide is not None:
                stopped, predictions = decide(trace["question"], len(trace["prompt"]), text, level,
                                               chunk.finish_reason, live[i])
                seal(dict(id=trace["id"], level=level, live=len(live[i]), stopped=sorted(stopped),
                          predictions=predictions))
                live[i].difference_update(stopped)
            elif head:
                pred = None
                if level != LEVELS[-1] and chunk.finish_reason == "length":
                    x = causal_features(trace["question"], len(trace["prompt"]), text)
                    pred = forecasts(head, level, x)
                stopped = [p for p in sorted(live[i]) if should_stop(p, level, chunk.finish_reason, pred)]
                seal(dict(id=trace["id"],level=level,live=len(live[i]),stopped=[policy_id(p) for p in stopped],
                          predictions=pred.tolist() if pred is not None else None))
                live[i].difference_update(stopped)
            if chunk.finish_reason != "eos":
                node["suffix"] = backend.finalization_suffix(chunk)
                finals.append((trace["prompt"]+paths[i]+node["suffix"], MAX_ANSWER, node["final_seed"], False))
                final_order.append(i)
        if finals:
            for i, gen in zip(final_order, backend.generate_many(finals), strict=True):
                require(0 < len(gen.token_ids) <= MAX_ANSWER and gen.finish_reason in ("length","eos"),
                        "Incomplete final answer generation")
                traces[i]["nodes"][-1].update(final_text=gen.text, final_ids=gen.token_ids, final_finish=gen.finish_reason)
        active = [i for i in active if traces[i]["nodes"][-1]["reason_finish"] == "length"]
    require(not any(live), "Unresolved policy at end of trace")
    return traces


def run():
    register = json.loads((BANK/"manifest.json").read_text())
    require(digest(BANK/"fit.jsonl") == register["fit_sha256"] and digest(BANK/"evaluation.jsonl") == register["eval_sha256"],
            "Registered inputs changed")
    fit_rows, eval_rows = read_jsonl(BANK/"fit.jsonl"), read_jsonl(BANK/"evaluation.jsonl")
    require(len(fit_rows)==FIT_N and len(eval_rows)==EVAL_N and
            all(set(r)=={"id","question"} for r in eval_rows), "Invalid question bank")
    start = time.perf_counter()
    backend, configuration = make_backend("eager")
    actual = configuration["actual"]
    require(not backend.fixture_only and actual["enforce_eager"] and actual["cudagraph_mode"] == "NONE"
            and not actual["cache"] and backend.metadata["resolved_revision"] == REVISION, "Eager-only runtime required")
    require(backend.context_limit >= 8192 and backend.metadata["model_id"] == MODEL_ID, "Solver changed")
    out = OUTPUT/"sequential"
    out.mkdir(parents=True,exist_ok=False)
    warm = read_jsonl(WARMUP)
    require(not {r["id"] for r in warm} & {r["id"] for r in fit_rows+eval_rows}, "Warm-up overlaps study")
    # One disjoint checkpoint and a short decode warms the same eager kernels.
    backend.generate_many([(backend.prepare(r["question"]),128,sample_seed(r["id"],128,"reason"),True) for r in warm])
    manifest = dict(source=Path("SOURCE_COMMIT").read_text().strip(), settings=actual, backend=backend.metadata,
                    sampling=dict(temperature=backend.sampling.temperature, top_p=backend.sampling.top_p, top_k=backend.sampling.top_k),
                    load_and_warmup_s=time.perf_counter()-start, levels=LEVELS, seed=SEED, batch=8, final_cap=MAX_ANSWER,
                    think_end=backend.think_end,eos_ids=backend.eos_ids,status="running")
    write_json(out/"manifest.json",manifest)
    head = None
    with (out/"decisions.jsonl").open("x") as stream:
        def seal(record):
            stream.write(json.dumps(record)+"\n")
            stream.flush()
        for label, rows in (("fit",fit_rows),("evaluation",eval_rows)):
            with (out/(label+".jsonl")).open("x") as file:
                for index in range(0,len(rows),8):
                    require(time.time()<int(os.environ["VOC_DEADLINE_EPOCH"])-175, "Protected study deadline")
                    group = collect_batch(backend,rows[index:index+8],head,seal)
                    for trace in group:
                        file.write(json.dumps(trace)+"\n")
                    file.flush()
                    write_json(OUTPUT/"progress.json",dict(phase=label,questions=index+len(group),of=len(rows)))
            if label == "fit":
                head = fit(read_jsonl(out/"fit.jsonl"))
                write_json(out/"heads.json",head)
                manifest["frozen_head_sha256"] = digest(out/"heads.json")
                write_json(out/"manifest.json",manifest)
    manifest.update(status="complete",total_s=time.perf_counter()-start)
    write_json(out/"manifest.json",manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["sequential"])
    parser.parse_args()
    run()
