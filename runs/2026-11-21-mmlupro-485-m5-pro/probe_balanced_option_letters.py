"""Score cyclic rotations of letter-labelled options with the frozen model on development data."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
import portable_voc


def measure(backend, question):
    start = perf_counter()
    values = options(question)
    n = len(values)
    assert 2 <= n <= 26 and len(set(values)) == n
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n]
    codes = [backend.encode(" " + letter) for letter in letters]
    assert all(len(x) == 1 for x in codes) and len(set(x[0] for x in codes)) == n
    prompts, orders = [], []
    for shift in range(n):
        order = [(j+shift) % n for j in range(n)]
        choices = "\n".join(f"{letter}. {values[ix]}" for letter, ix in zip(letters, order, strict=True))
        prompts.append(backend.encode(f"Question: {stem(question)}\n{choices}\nAnswer:"))
        orders.append(order)
    width = max(map(len, prompts))
    ids = mx.array([p+[0]*(width-len(p)) for p in prompts])
    hidden = backend.model.model(ids)
    final = hidden[mx.arange(n), mx.array([len(p)-1 for p in prompts])]
    assert backend.model.args.tie_word_embeddings
    logits = backend.model.model.embed_tokens.as_linear(final)[:, mx.array([x[0] for x in codes])]
    scores = np.asarray(logits.astype(mx.float32).tolist())
    aligned = np.empty((n, n))
    for i, order in enumerate(orders):
        aligned[i, order] = scores[i] - scores[i].mean()
    value = aligned.mean(axis=0)
    choice = int(value.argmax())
    first_choice = int(aligned[0].argmax())
    margin = np.sort(value)[-1] - np.sort(value)[-2]
    return dict(values=values, choice=choice, first_choice=first_choice, scores=aligned.tolist(),
                margin=float(margin), votes=int((aligned.argmax(axis=1) == choice).sum()),
                padded_inputs=n*width, input_lengths=list(map(len, prompts)), decisions=n,
                seconds=perf_counter()-start)


def load(root):
    scores_path = root / PANELS[1] / "metal/FIRST_STATE_READOUT.json"
    ref = read(scores_path)
    archive = {}
    hashes = {str(scores_path.relative_to(root)): portable_voc.hash_file(scores_path)}
    for section, folder in zip(("old", "fresh"), PANELS, strict=True):
        roster = root / folder / "cohort.jsonl"
        assert portable_voc.hash_file(roster) == ref[section]["roster_sha256"]
        rows = {}
        for key, r in ref[section]["cases"].items():
            q, s = key.rsplit("/", 1)
            rows[q, int(s)] = (
                (int(r["correct"]), r["prefix_generated"]+r["generated"], r["prefix_submitted"]+r["submitted"]),
                (int(r["original_correct"]), r["original_gen"], r["original_sub"]))
        archive[section] = roster, rows
    gated = root / "native-thinking-end-development"
    base = root / "arc-short-vote-development"
    ga, ba = [read(d / "AUDIT.json") for d in (gated, base)]
    data = root / "arc-author-train-numeric-development"
    for d in (gated, base, data):
        path = d / "AUDIT.json"
        hashes[str(path.relative_to(root))] = portable_voc.hash_file(path)
    for panel, info in read(data / "AUDIT.json")["panels"].items():
        roster = data / info["file"]
        assert portable_voc.hash_file(roster) == info["roster_sha256"]
        rows = {}
        for file, digest in ga["receipts"].items():
            if not file.startswith(panel+"-"):
                continue
            a = checked_batch(gated / "batches" / file, digest)
            b = checked_batch(base / "batches" / file, ba["receipts"][file])
            for r, c in zip(a["rows"], b["arms"]["original70"]["rows"], strict=True):
                key = r["id"], r["seed"]
                assert key == (c["problem_id"], c["seed"]) and key not in rows
                rows[key] = ((int(r["correct"]), r["gen"], r["sub"]),
                             (int(c["correct"]), c["output_tokens"], c["input_tokens_submitted"]))
        archive[panel] = roster, rows
    return archive, hashes


def evaluate(rows, receipts, min_margin, fallback):
    stats = defaultdict(Counter)
    for (qid, seed), (short, control) in rows.items():
        r = receipts[qid]
        use = r["margin"] >= min_margin
        hit, gen, sub = (r["correct"], 0, 0) if use else (control if fallback == "original70" else short)
        # Constrained one-token letter decisions are charged as output. Mapping a
        # chosen letter to its displayed numerical value requires no model call.
        gen += r["decisions"]
        sub += r["padded_inputs"]
        stats[seed].update(n=1, accepted=int(use), correct=hit, gen=gen, total=gen+sub,
                           control_correct=control[0], control_gen=control[1], control_total=sum(control[1:]))
    return stats


def run(root, model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _, plan, _, _, binding = inputs(root, model)
    backend, _, _ = v60.gate.backend_for(REG, plan)
    backend.model(mx.array([[0, 0]])).sum().item()
    archive, hashes = load(root)
    out = root / "balanced-option-letters-development"
    out.mkdir(exist_ok=True)
    reg = out / "REGISTRATION.json"
    binding = dict(files=binding["files"], runner=portable_voc.hash_file(Path(__file__)), sources=hashes,
                   thresholds=[0., .25, .5, 1., 2., 4., 8.], fallbacks=["original70", "numeric"],
                   design="Rotate every numeric option into every label position. Average position-aligned relative logits for the single-token letter choice. Select threshold and fallback using only first MMLU96 under each seed's half-generation budget. Compare frozen choice on other exposed development panels. Charge letter predictions and padded input once per row, plus full actual fallback. No independent questions.")
    if reg.exists():
        assert read(reg) == binding
    else:
        atomic(reg, binding)
    digest = portable_voc.hash_file(reg)
    results = {}
    stored = {}
    for panel, (roster, rows) in archive.items():
        file = out / (panel+".json")
        if not file.exists():
            receipts = {}
            for p in map(json.loads, roster.read_text().splitlines()):
                r = measure(backend, p["question"])
                for key, col in (("correct", "choice"), ("first_correct", "first_choice")):
                    answer = r"\boxed{" + r["values"][r[col]] + "}"
                    r[key] = int(grade_answer(answer, p["answer"], p["grader"]).correct)
                receipts[p["id"]] = r
            atomic(file, dict(registration=digest, roster=portable_voc.hash_file(roster), receipts=receipts))
        data = read(file)
        assert data["registration"] == digest and data["roster"] == portable_voc.hash_file(roster)
        receipts = data["receipts"]
        assert set(receipts) == {q for q, _ in rows} and len(rows) == 2*len(receipts)
        stored[panel] = portable_voc.hash_file(file)
        if panel == "old":
            candidates = []
            for fallback in binding["fallbacks"]:
                for threshold in binding["thresholds"]:
                    scores = evaluate(rows, receipts, threshold, fallback).values()
                    if all(2*s["gen"] <= s["control_gen"] for s in scores):
                        rank = [min(s["correct"]-s["control_correct"] for s in scores),
                                sum(s["correct"] for s in scores), -sum(s["total"] for s in scores)]
                        candidates.append((rank, threshold, fallback))
            _, chosen, action = max(candidates, key=lambda v:v[0])
        results[panel] = dict(selected=evaluate(rows, receipts, chosen, action),
                              standalone=evaluate(rows, receipts, 0, action),
                              first_order_correct=sum(r["first_correct"] for r in receipts.values()),
                              changed_by_rotation=sum(r["choice"] != r["first_choice"] for r in receipts.values()),
                              question_seconds=sum(r["seconds"] for r in receipts.values()))
        print(panel, chosen, action, [s["correct"] for s in results[panel]["selected"].values()], flush=True)
    atomic(out / "AUDIT.json", dict(independent=False, selected_margin=chosen, selected_fallback=action,
           by_panel=results, receipt_sha256=stored, registration=digest,
           scope="Deterministic letter component measured once per question on M5 Pro and charged on both seeds. Full policies replay earlier fallback receipts; end-to-end latency not measured."))


if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
