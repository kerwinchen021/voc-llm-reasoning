"""Run the frozen 112-token fusion only on the truncated native replacement path."""

from dataclasses import replace
from time import perf_counter

from mmlupro_author_cap_development import SUBSTITUTE_CAP
from mmlupro_blind_restart import JOB, PROMPT
from mmlupro_bounded_correction import proposal
from mmlupro_cap512_raw_readout import measure as raw_readout
from mmlupro_exact_correction import stem
from mmlupro_prompt_native_live import OPTIONS, blind, choose_entry, near
from mmlupro_route_confirmation import late_choice, options
from voc_baseline.inference import derived_seed

CAP = 112


def scorer_for(backend):
    if hasattr(backend, "torch"):
        from torch_numeric_readout import token_scores

        def score(backend, context, suffixes):
            with backend.torch.inference_mode():
                return token_scores(backend, context, suffixes)
        return score
    from mmlupro_incremental_readout_development import log_scores
    return log_scores


def readout(backend, score, context, suffixes, offered):
    values = list(map(float, score(backend, context, suffixes)))
    order = sorted(range(len(offered)), key=values.__getitem__, reverse=True)
    best, second = order[:2]
    return dict(choice=best, scores=values, margin=values[best]-values[second],
                generated=len(suffixes[best]),
                submitted=len(context)+len(offered)*(max(map(len,suffixes))-1))


def short_solve(meter, score, short, pairs):
    sampling = replace(meter.sampling, temperature=0.)
    requests = [(meter.prepare_control(stem(problem.question) + "\n\n" + PROMPT),
                 CAP, derived_seed(seed, problem.id, JOB), sampling) for problem, seed in pairs]
    draws = meter.generate_to_box(requests)
    output = []
    for (problem, _), (prompt, *_), draw in zip(pairs, requests, draws, strict=True):
        offered = options(problem.question)
        direct = proposal(short.complete_box(draw.text) or "", offered)
        if direct is not None:
            result = dict(choice=offered.index(direct), scores=None, margin=None, generated=0, submitted=0)
        else:
            tail = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
            cue = ("\n\nThe numerical choices are " + ", ".join(offered)
                   + ". Select the value best supported by the calculation. Final answer: " + r"\boxed{")
            suffixes = [meter.encode(value+"}") for value in offered]
            result = readout(meter, score, prompt+tail+meter.encode(cue), suffixes, offered)
        output.append(dict(result, draft_generated=len(draw.token_ids), draft_submitted=len(prompt)))
    return output


def native_fusion(backend, q, v60, plan, base_scorer, pairs, rule):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    started = perf_counter()
    meter = RequestLedger(backend)
    score = scorer_for(backend)
    states = v60.checkpoint(meter, pairs, 64)
    drafts = v60.decode(meter, pairs, states, 0., SUBSTITUTE_CAP, plan["phase"])
    evidence = [dict(id=problem.id, seed=seed, state=state.to_dict(), answer=draft)
                for (problem,seed),state,draft in zip(pairs,states,drafts,strict=True)]
    captured = []

    def retaining_scorer(device, choices):
        for context, suffixes, offered, paid in choices:
            record = readout(device, score, context, suffixes, offered)
            captured.append((offered, suffixes, record))
            yield offered[record["choice"]], record["margin"], paid+record["generated"]

    raw, _ = raw_readout(meter, v60, retaining_scorer, {problem.id:problem for problem,_ in pairs}, evidence)
    indexed = {i:item for i,item in zip((i for i,value in enumerate(raw) if value is not None), captured, strict=True)}
    natural = [i for i, value in enumerate(raw) if value is None]
    features, picks, queued, short_receipts = {}, {}, [], {}
    submitted = sum(record["submitted"] for record in raw if record is not None)
    generated = sum(record["generated"] for record in raw if record is not None)
    for i, (offered, suffixes, record) in indexed.items():
        assert offered[record["choice"]]==raw[i]["value"] and record["submitted"]==raw[i]["submitted"]
        features[i], picks[i], start_short = rule.first(offered, record["scores"], list(map(len, suffixes)))
        if start_short:
            queued.append(i)
    answers = short_solve(meter, score, v60.short, [pairs[i] for i in queued])
    for i, second in zip(queued, answers, strict=True):
        picks[i] = rule.after_short(indexed[i][2]["scores"], features[i], second)
        submitted += second["submitted"]
        generated += second["generated"]
        short_receipts[i] = second
    finalized = {}
    if natural:
        group = [pairs[i] for i in natural]
        memo = [states[i] for i in natural]
        recovered = v60.candidate(meter, q, group, memo, [drafts[i] for i in natural], plan["locked_v60_arm"])
        extra_in, extra_out = late_choice(meter, v60.short, group, memo, recovered, base_scorer)
        submitted += extra_in
        generated += extra_out
        finalized = dict(zip(natural, recovered, strict=True))
    rows = []
    for i, (problem,seed) in enumerate(pairs):
        details = None
        if i in finalized:
            text = finalized[i]["accepted"]
        else:
            offered, suffixes, record = indexed[i]
            choice = picks[i]
            text = r"\boxed{" + offered[choice] + "}"
            additional = len(suffixes[choice]) if choice != record["choice"] else 0
            generated += additional
            details = dict(initial=record, short=short_receipts.get(i), chosen=choice,
                           options=offered, final_generated=additional)
        rows.append(dict(id=problem.id, seed=seed, answer=text, correct=int(v60.short.score(problem, text)),
                         action="native_fusion" if details else "natural", fusion=details))
    return dict(rows=rows, generated=meter.generated+generated, submitted=meter.submitted+submitted,
                decode_requests=meter.calls, seconds=perf_counter()-started)


def collect(backend, q, v60, plan, scorer, pairs, subjects, weights, rule):
    started = perf_counter()
    assigned = choose_entry(subjects, weights["entry_categories"], weights["folds"]["0"]["entry"])
    records = [None] * len(pairs)
    ledger = {}
    for action in OPTIONS:
        indices = [i for i, value in enumerate(assigned) if value == action]
        if not indices:
            continue
        group = [pairs[i] for i in indices]
        cap = int(action.rsplit("_", 1)[1])
        if action == "native_512":
            name = "native_432_fusion"
            result = native_fusion(backend, q, v60, plan, scorer, group, rule)
        elif action.startswith("blind_"):
            name = action
            result = blind(backend, v60, scorer, group, cap)
        else:
            name = action
            result = near(backend, q, v60, plan, scorer, group, cap)
        for i, row in zip(indices, result["rows"], strict=True):
            assert (row["id"],row["seed"]) == (pairs[i][0].id,pairs[i][1])
            records[i] = dict(row, entry_action=action, executed_path=name)
        ledger[name] = {key:result[key] for key in ("generated","submitted","decode_requests","seconds")}
    assert all(record is not None for record in records)
    totals = {key:sum(cost[key] for cost in ledger.values()) for key in ("generated","submitted","decode_requests")}
    return dict(rows=records, **totals, seconds=perf_counter()-started, policy_paths=ledger)
