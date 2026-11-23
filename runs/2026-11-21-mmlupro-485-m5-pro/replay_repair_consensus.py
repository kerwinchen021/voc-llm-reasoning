"""Replay a bounded number of paid continuations from identical ARC development drafts."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import sys

from fit_phase2_repair_policy import partition
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file

RULES = ("accept_first", "one_repair", "confirm_disagreement", "third_on_unresolved")
ORDERS = tuple(permutations(range(4)))


def decision(first, draws, order, rule):
    """Indices -1,0..3 refer to the initial answer or a stored repair draw."""
    if rule == "accept_first" or draws[0] is None:
        return -1, []
    a, b, c, _ = order
    first_repair = draws[a]["value"]
    if rule == "one_repair" or first_repair == first:
        return a, [a]
    second = draws[b]["value"]
    if second == first_repair:
        return a, [a, b]
    if rule == "confirm_disagreement" or second == first:
        return -1, [a, b]
    third = draws[c]["value"]
    chosen = a if third == first_repair else b if third == second else -1
    return chosen, [a, b, c]


def collect(root):
    folder = root / "same-draft-repair-repeats-development"
    base = root / "first-short-repair-development"
    audit = read(folder / "AUDIT.json")
    parent = read(base / "AUDIT.json")
    registration = checked_batch(folder / "REGISTRATION.json", audit["registration"])
    assert registration["previous"] == hash_file(base / "AUDIT.json")
    states = {(s["id"], s["seed"]): s for s in audit["states"]}
    output = []
    for path, extras in audit["receipts"].items():
        panel, name = path.split("/")
        digest = parent["receipts"][panel][name]
        batches = [checked_batch(base / path, digest)]
        for j, h in enumerate(extras, 1):
            item = checked_batch(folder / panel / (Path(name).stem + f"-r{j}.json"), h)
            assert item["original_sha"] == digest and item["registration"] == audit["registration"]
            batches.append(item)
        for group in zip(*(b["rows"] for b in batches), strict=True):
            first = group[0]["first"]
            key = group[0]["id"], group[0]["seed"]
            s = states.pop(key)
            assert all((g["id"], g["seed"], g["first"]) == (*key, first) for g in group)
            draws = [g["repair"] for g in group]
            scores = {}
            for rule in RULES:
                result = Counter()
                for order in ORDERS:
                    chosen, paid = decision(first, draws, order, rule)
                    hit, gen, sub = s["first"]
                    if chosen >= 0:
                        hit = s["repair"][chosen][0]
                    for i in paid:
                        gen += draws[i]["gen"]
                        sub += draws[i]["sub"]
                    result.update(correct=hit, generated=gen, total=gen+sub, paid=len(paid))
                scores[rule] = {k:v/len(ORDERS) for k,v in result.items()}
            output.append(dict(id=key[0], seed=key[1], panel=panel, scores=scores, original=s["original"]))
    assert not states and len(output) == 60
    return folder, output


def summarize(pairs):
    groups = defaultdict(Counter)
    for row, rule in pairs:
        s = groups[f'{row["panel"]}/{row["seed"]}']
        h, g, sub = row["original"]
        s.update(row["scores"][rule])
        s.update(n=1, control_correct=h, control_generated=g, control_total=g+sub)
    return dict(groups)


def rank(rows, rule):
    scores = summarize((r, rule) for r in rows).values()
    return (-max(max(2*s["generated"]/s["control_generated"]-1, 0) for s in scores),
            min((s["correct"]-s["control_correct"])/s["n"] for s in scores),
            sum(s["correct"] for s in scores), -sum(s["total"] for s in scores))


def run(root):
    folder, rows = collect(root)
    splits = partition(rows, 5, "repair-repeat-consensus-v1")
    chosen = {}
    held = []
    for fold in sorted(set(splits)):
        train = [r for r,k in zip(rows,splits,strict=True) if k != fold]
        test = [r for r,k in zip(rows,splits,strict=True) if k == fold]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        rule = max(RULES, key=lambda x:rank(train, x))
        chosen[str(fold)] = rule
        held.extend((r,rule) for r in test)
    report = dict(independent=False, source=hash_file(folder/"AUDIT.json"), runner=hash_file(Path(__file__)),
                  rules={k:summarize((r,k) for r in rows) for k in RULES},
                  chosen_per_fold=chosen, crossfit=summarize(held),
                  scope="30 ARC train questions, two first-draft seeds. Average each state's bill and grade over all 24 orders of four measured repairs. Equality uses the exact emitted answer string. Direct initial answers stop. Charge each attempted repair in full. Final rule selection holds both seeds of each question together. No deployed wall time or independent evaluation.")
    atomic(folder/"CONSENSUS_REPLAY.json",report)
    for rule, stats in report["rules"].items():
        print(rule,[(k,round(s["correct"],2), round(s["generated"])) for k,s in stats.items()])
    print("held choices",chosen)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
