"""Measure Original70 cost concentration, exact substitution bounds and causal deadlines."""
from collections import defaultdict
from math import ceil
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from scipy.optimize import Bounds, LinearConstraint, milp

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_short_draft_repair import prepare
from train_short_pairwise_ranking import assemble


def original_rows(root):
    batches, sources = prepare(root)
    rows = [c for group in batches.values() for triples in group.values() for _, _, c in triples]
    extra = root / "additional-short-repair-development"
    audit = read(extra / "AUDIT.json")
    sources["extra"] = hash_file(extra / "AUDIT.json")
    for rel, digest in audit["receipts"].items():
        group, name = rel.split("/")
        receipt = checked_batch(extra / rel, digest)
        base = root / PANELS[("old", "fresh").index(group)] / "metal/batches" / name
        rows.extend(checked_batch(base, receipt["base"])["arms"]["original70"]["rows"])
    keyed = {(r["problem_id"], r["seed"]): r for r in rows}
    assert len(keyed) == len(rows) == 252
    return keyed, sources


def call_ledger(c):
    state, raw = c["original_state"], c["raw"]
    calls = [(len(state["prompt"]), len(state["reasoning"]))]
    prefix = state["prompt"] + state["reasoning"]
    if raw["continuation"] is not None:
        tokens = raw["continuation"]["token_ids"]
        prefix = raw["intervention_prefix_token_ids"]
        assert not tokens or prefix[-len(tokens):] == tokens
        calls.append((len(prefix) - len(tokens), len(tokens)))
    if raw["answer"] is not None:
        calls.append((len(prefix) + len(raw["finalization_token_ids"]), len(raw["answer"]["token_ids"])))
    assert len(calls) == raw["cost"]["inference_calls"] + 1
    assert sum(x for x, _ in calls) == c["input_tokens_submitted"]
    assert sum(y for _, y in calls) == c["output_tokens"]
    return calls


def menu(r):
    # Direct original avoids the short first pass. Actions 1 and 3 include it.
    choices = {"original": tuple(map(int, r["control"]))}
    for i, name in [(0, "short"), (1, "repair"), (3, "extend")]:
        if r["available"][i]:
            choices[name] = tuple(map(int, r["menu"][i]))
    return choices


def min_changes(menus, need_gain):
    # Each (number replaced, net correct) retains the maximum generated savings.
    dp = {(0, 0): (0, ())}
    baseline = sum(m["original"][1] for m in menus)
    for i, m in enumerate(menus):
        before = m["original"]
        nxt = dp.copy()
        for action, (h, g, _) in m.items():
            if action == "original":
                continue
            for (k, delta), (saving, path) in dp.items():
                key = (k + 1, delta + h - before[0])
                new = saving + before[1] - g
                if key not in nxt or new > nxt[key][0]:
                    nxt[key] = (new, path + ((i, action),))
        dp = nxt
    feasible = [(k, -d, -s, path) for (k, d), (s, path) in dp.items()
                if 2*s >= baseline and (not need_gain or d >= 1)]
    if feasible:
        return min(feasible)[-1]
    return None


def evaluate(menus, path):
    if path is None:
        return None
    actions = dict(path)
    chosen = [m[actions.get(i, "original")] for i, m in enumerate(menus)]
    h, g, total = map(sum, zip(*chosen))
    return dict(replaced=len(actions), correct=h, generated=g, total=total)


def deadline(rows, cap):
    counts = np.zeros(5, dtype=int)
    for r in rows:
        c = r["control"]
        if c[1] <= cap:
            counts += [*c, 0, 0]
            continue
        generated = submitted = 0
        for prompt, length in r["calls"]:
            if generated >= cap:
                break
            submitted += prompt
            generated += min(length, cap-generated)
        assert generated == cap
        h, g, t = map(int, r["menu"][0])
        counts += [h, generated+g, submitted+generated+t, 1, generated]
    return dict(zip(("correct", "generated", "total", "replaced", "discarded_generated"), map(int, counts)))


def deadline_envelope(rows):
    # Search every integer cap; the cost can drop at a completed original.
    controls = np.array([r["control"] for r in rows])
    short = np.array([r["menu"][0] for r in rows], dtype=int)
    caps = np.arange(controls[:, 1].max() + 1)[:, None]
    divert = controls[:, 1] > caps
    costs = np.where(divert, caps + short[:, 1], controls[:, 1]).sum(axis=1)
    hits = np.where(divert, short[:, 0], controls[:, 0]).sum(axis=1)
    feasible = np.flatnonzero(2*costs <= controls[:, 1].sum())
    if not len(feasible):
        return None
    cap = int(min(feasible, key=lambda i: (-hits[i], costs[i], i)))
    best = deadline(rows, cap)
    assert best["generated"] == costs[cap] and best["correct"] == hits[cap]
    return dict(best=best, best_cap=cap, largest_feasible_cap=int(feasible[-1]),
                feasible_caps=len(feasible), max_cap=int(caps[-1, 0]))


def common_rule(by_seed, options):
    # One action request per question across seeds. If repair or extension is
    # unavailable on a particular trajectory, that request returns its short answer.
    seeds = sorted(by_seed)
    menus = [[menu(r) for r in by_seed[seed]] for seed in seeds]
    n = len(menus[0])
    pairs = [(i, action) for i in range(n) for action in options
             if any(action in m[i] for m in menus)]
    size = len(pairs)
    constraints = np.zeros((n + 4, size))
    limits = [1]*n
    for j, (i, action) in enumerate(pairs):
        constraints[i, j] = 1
        for side, ms in enumerate(menus):
            h, g, _ = ms[i].get(action, ms[i]["short"])
            ch, cg, _ = ms[i]["original"]
            constraints[n+2*side:n+2*side+2, j] = [ch-h, g-cg]
    for ms in menus:
        limits += [-1, -ceil(sum(m["original"][1] for m in ms)/2)]
    fit = milp(np.ones(size), integrality=np.ones(size), bounds=Bounds(0, 1),
               constraints=LinearConstraint(constraints, -np.inf, limits),
               options={"mip_rel_gap": 0.})
    if fit.status == 2:
        return None
    assert fit.success, fit.message
    selected = [p for p,x in zip(pairs, fit.x) if x > .5]
    assert len(selected) == round(fit.fun) == len(dict(selected))
    result = {}
    for seed, ms in zip(seeds, menus):
        plan = [(i, a if a in ms[i] else "short") for i,a in selected]
        score = evaluate(ms, plan)
        base = evaluate(ms, ())
        assert score["correct"] > base["correct"] and 2*score["generated"] <= base["generated"]
        result[str(seed)] = score
    return dict(minimum_replacements=len(selected), seed_scores=result,
                hindsight_changes=[(by_seed[seeds[0]][i]["id"], a) for i,a in selected])


def run(root):
    ledger, sources = original_rows(root)
    groups = defaultdict(lambda: defaultdict(list))
    folder = root / "short-draft-continuation-development"
    sources["continuations"] = hash_file(folder / "AUDIT.json")
    sources["repairs"] = hash_file(root / "first-short-repair-development" / "AUDIT.json")
    for rows in assemble(root).values():
        for r in rows:
            c = ledger.pop((r["id"], r["seed"]))
            assert tuple(r["control"]) == (int(c["correct"]), c["output_tokens"], c["output_tokens"]+c["input_tokens_submitted"])
            groups[r["panel"]][r["seed"]].append(dict(r, calls=call_ledger(c)))
    assert not ledger
    result = {}
    for group, by_seed in groups.items():
        out = result[group] = {}
        actions = {}
        by_seed = {seed: sorted(rs, key=lambda r: r["id"]) for seed, rs in by_seed.items()}
        a, b = sorted(by_seed)
        assert [r["id"] for r in by_seed[a]] == [r["id"] for r in by_seed[b]]
        # Same-seed oracle reallocations replayed verbatim on the other seed.
        for seed, rows in by_seed.items():
            menus = [menu(r) for r in rows]
            costs = [m["original"][1] for m in menus]
            control = evaluate(menus, ())
            share = sum(sorted(costs, reverse=True)[:ceil(.2*len(costs))])/sum(costs)
            tight = min_changes(menus, True)
            actions[seed] = tight
            out[str(seed)] = dict(control=control, top_ceil_20pct_gen_share=share,
                all_integer_deadlines=deadline_envelope(rows),
                budget_only=evaluate(menus, min_changes(menus, False)), budget_and_gain=evaluate(menus, tight),
                hindsight_changes=None if tight is None else [(rows[i]["id"], action) for i, action in tight],
                deadlines={str(cap): deadline(rows, cap) for cap in (0, 32, 64, 96, 128, 192, 256, 384, 512, 768)})
            maxcap = max(costs)
            assert deadline(rows, maxcap)["total"] == control["total"]
        for seed, other in [(a,b), (b,a)]:
            path = actions[other]
            menus = [menu(r) for r in by_seed[seed]]
            if path is not None:
                # Identical question selection; a conditional action cannot be bought
                # if its triggering event does not occur on this seed. Keep short then.
                mapped = [(i, n if n in menus[i] else "short") for i,n in path]
                out[str(seed)]["other_seed_labels"] = dict(**evaluate(menus, mapped),
                    conditional_fallbacks=sum(x!=y for x,y in zip(path, mapped)))
        out["common_hindsight"] = {name: common_rule(by_seed, opts) for name, opts in
            [("short_only", ["short"]), ("with_repair", ["short", "repair"]),
             ("with_extension", ["short", "extend"]), ("conditional_actions", ["short", "repair", "extend"])]}
        out["cost_rank_spearman"] = float(spearmanr(
            [r["control"][1] for r in by_seed[a]], [r["control"][1] for r in by_seed[b]]).statistic)
    atomic(folder / "ORIGINAL_REPLACEMENT.json", dict(independent=False, runner=hash_file(Path(__file__)),
        sources=sources, panels=result, wall_seconds=None,
        scope="126 paired development questions. Minimum direct substitutions use observed correctness and costs in hindsight, with tie breaks for most correct then least generated. A single extra correct meets 0.10 percentage points on these panels. All rows have short, eligibility-dependent repair, and 46 questions also have the measured capped extension. Opposite-seed replay transfers decisions for the same questions and is diagnostic only. Fixed-deadline replay starts Original70, keeps results complete within the cumulative generated allowance, otherwise discards that prefix and pays the entire independent measured short branch. Cap zero goes directly to short. Sum submitted prompts only for native calls entered before interruption. Assumes token interruption with unchanged per-request RNG and no re-prefill; whole-policy wall time unmeasured. No formal holdout used."))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
