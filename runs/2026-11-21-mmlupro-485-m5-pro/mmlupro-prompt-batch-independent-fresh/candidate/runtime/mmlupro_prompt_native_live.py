"""Execute the frozen batch-budget policy and meter only the selected paths."""

from collections import defaultdict
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer

from mathbench_transfer_fit import features
from mmlupro_blind_restart import JOB, PROMPT
from mmlupro_bounded_correction import proposal
from mmlupro_cap512_live_gate import choose_values, collect as collect_512
from mmlupro_cap512_raw_readout import measure as raw_readout
from mmlupro_exact_correction import stem
from mmlupro_prompt_native_joint import OPTIONS, allocate
from mmlupro_route_confirmation import late_choice, options
from voc_baseline.inference import derived_seed


def features_for_batch(subjects, categories, context):
    data = np.asarray([np.r_[features(subject), [subject["category"] == k for k in categories]]
                       for subject in subjects])
    if not context:
        return data
    summary = np.r_[data.mean(axis=0), data.std(axis=0)]
    return np.c_[data, np.broadcast_to(summary, (len(data), len(summary)))]


def transform_questions(subjects, n_features=8192):
    encoder = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), stop_words="english",
                                alternate_sign=False)
    return encoder.transform([stem(s["question"]) for s in subjects])


def choose_entry(subjects, categories, entry):
    cfg, model = entry["configuration"], entry["model"]
    mode = cfg["mode"]
    x = features_for_batch(subjects, categories, mode.startswith("batch"))
    x = (x - model["center"]) / model["scale"]
    if mode.endswith("lexical"):
        shape = tuple(model["text_shape"])
        training = csr_matrix((model["text_values"], model["text_columns"], model["text_offsets"]), shape=shape)
        words = transform_questions(subjects, n_features=shape[1])
        dense = x.clip(-6., 6.) @ np.asarray(model["training_numeric"]).T / x.shape[1]
        fit = ((words @ training.T).toarray() + dense) @ model["dual"] + model["response_mean"]
    else:
        fit = np.c_[np.ones(len(subjects)), x] @ model["weight"]
    prediction = fit[:, :-len(OPTIONS)].reshape(len(subjects), len(OPTIONS) - 1, 3)
    gains = prediction[:, :, 0] - cfg["margin"] - cfg["risk"] * prediction[:, :, 2].clip(0, 1)
    slots = allocate(np.c_[np.zeros(len(subjects)), gains], fit[:, -len(OPTIONS):],
                     np.arange(len(subjects))[None, :], cfg["allowance_per_question"])
    return [OPTIONS[idx] for idx in slots]


def blind(backend, v60, scorer, pairs, cap):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    start = perf_counter()
    meter = RequestLedger(backend)
    sampling = replace(meter.sampling, temperature=0.)
    requests = [(meter.prepare_control(stem(problem.question) + "\n\n" + PROMPT), cap,
                 derived_seed(seed, problem.id, JOB), sampling) for problem, seed in pairs]
    draws = meter.generate_to_box(requests)
    issued, pending, output = [], [], [None] * len(pairs)
    for i, ((problem, _), request, draw) in enumerate(zip(pairs, requests, draws, strict=True)):
        offered = options(problem.question)
        chosen = proposal(v60.short.complete_box(draw.text) or "", offered)
        if chosen is not None:
            output[i] = chosen
            continue
        tail = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
        cue = "\n\nThe numerical choices are " + ", ".join(offered)
        cue += ". Select the value best supported by the calculation. Final answer: " + r"\boxed{"
        issued.append((request[0] + tail + meter.encode(cue), offered))
        pending.append(i)
    replies = choose_values(meter, scorer, issued)
    for i, reply in zip(pending, replies, strict=True):
        output[i] = reply["value"]
    rows = []
    for (problem, seed), value in zip(pairs, output, strict=True):
        assert value in options(problem.question)
        answer = r"\boxed{" + value + "}"
        rows.append(dict(id=problem.id, seed=seed, action=f"blind_{cap}", answer=answer,
                         correct=int(v60.short.score(problem, answer))))
    return dict(rows=rows, generated=meter.generated + sum(r["generated"] for r in replies),
                submitted=meter.submitted + sum(r["submitted"] for r in replies),
                decode_requests=meter.calls, seconds=perf_counter() - start)


def near(backend, q, v60, plan, scorer, pairs, cap):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    start = perf_counter()
    meter = RequestLedger(backend)
    states = v60.checkpoint(meter, pairs, 64)
    drafts = v60.decode(meter, pairs, states, 0., cap, plan["phase"])
    evidence = [dict(id=p.id, seed=seed, state=state.to_dict(), answer=draft)
                for (p, seed), state, draft in zip(pairs, states, drafts, strict=True)]
    direct, _ = raw_readout(meter, v60, scorer, {p.id: p for p, _ in pairs}, evidence)
    natural = [i for i, raw in enumerate(direct) if raw is None]
    input_tokens = sum(r["submitted"] for r in direct if r is not None)
    generation = sum(r["generated"] for r in direct if r is not None)
    final = {}
    if natural:
        group = [pairs[i] for i in natural]
        chosen_states = [states[i] for i in natural]
        finalized = v60.candidate(meter, q, group, chosen_states, [drafts[i] for i in natural], plan["locked_v60_arm"])
        extra_in, extra_out = late_choice(meter, v60.short, group, chosen_states, finalized, scorer)
        input_tokens += extra_in
        generation += extra_out
        final = dict(zip(natural, finalized, strict=True))
    records = []
    for i, ((problem, seed), raw) in enumerate(zip(pairs, direct, strict=True)):
        text = final[i]["accepted"] if raw is None else r"\boxed{" + raw["value"] + "}"
        records.append(dict(id=problem.id, seed=seed, answer=text, correct=int(v60.short.score(problem, text)),
                            action="natural" if raw is None else f"raw_{cap}",
                            raw_readout=None if raw is None else dict(raw, adopted=True)))
    return dict(rows=records, generated=meter.generated + generation, submitted=meter.submitted + input_tokens,
                decode_requests=meter.calls, seconds=perf_counter() - start)


def collect(backend, q, v60, plan, scorer, pairs, subjects, weights, fold):
    start = perf_counter()
    group = weights["folds"][str(fold)]
    assigned = choose_entry(subjects, weights["entry_categories"], group["entry"])
    slots = defaultdict(list)
    for i, path in enumerate(assigned):
        slots[path].append(i)
    results = [None] * len(pairs)
    measured = {}
    for path in OPTIONS:
        indices = slots[path]
        if not indices:
            continue
        active = [pairs[i] for i in indices]
        if path == "native_512":
            sub = [subjects[i] for i in indices]
            batch = collect_512(backend, q, v60, plan, scorer, active, sub, weights, fold)
        elif path.startswith("blind_"):
            batch = blind(backend, v60, scorer, active, int(path.rsplit("_", 1)[-1]))
        else:
            batch = near(backend, q, v60, plan, scorer, active, int(path.rsplit("_", 1)[-1]))
        for i, row in zip(indices, batch["rows"], strict=True):
            problem, seed = pairs[i]
            assert (row["id"], row["seed"]) == (problem.id, seed)
            results[i] = dict(row, entry_action=path)
        measured[path] = {key: batch[key] for key in ("generated", "submitted", "decode_requests", "seconds")}
    assert all(result is not None for result in results)
    totals = {field: sum(part[field] for part in measured.values())
              for field in ("generated", "submitted", "decode_requests")}
    return dict(**totals, rows=results, policy_paths=measured, seconds=perf_counter() - start)
