"""Count paired corrections for a historically executed lower-cost fallback policy."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def audit(root):
    folder = root / "short-option-rotation-development/mmlu-transfer"
    source = folder / "AUDIT.json"
    merged = read(source)
    old = root / "mmlu-author-unused-direct-fallback/metal/batches"
    groups = defaultdict(Counter)
    patterns = defaultdict(dict)
    batches = {}
    for name, digest in read(folder / "REGISTRATION.json")["batches"]["fresh"].items():
        raw = checked_batch(old / name, digest)
        alternative = raw["arms"]["direct_box_fallback"]
        seed = raw["seed"]
        counts = groups[seed]
        counts.update(gen=alternative["generated"], total=alternative["submitted"] + alternative["generated"])
        batches[name] = digest
        for row in alternative["rows"]:
            key = row["id"]
            panel, early, _, _, original, _, _ = merged["paired"][f"{key}/{seed}"]
            assert panel == "fresh" and row["seed"] == seed and seed not in patterns[key]
            other = int(row["correct"])
            patterns[key][seed] = [early, other, original]
            counts.update(n=1, early=early, alternative=other, original=original,
                          fixes=int(other > early), spoils=int(other < early),
                          either=max(other, early), all_three=max(other, early, original))
    assert len(patterns) == 48 and all(set(v) == {103303, 103307} for v in patterns.values())
    for seed, counts in groups.items():
        cmp = merged["other_archived_policies"][f"fresh/{seed}/direct_box_fallback"]
        assert [counts[k] for k in ("n", "alternative", "gen", "total")] == [
            cmp[k] for k in ("n", "correct", "gen", "total")]
    shared_fixes = sum(all(v[1] > v[0] for v in seeds.values()) for seeds in patterns.values())
    shared_spoils = sum(all(v[1] < v[0] for v in seeds.values()) for seeds in patterns.values())
    atomic(folder / "ALTERNATIVE_OVERLAP.json", dict(independent=False, runner=hash_file(Path(__file__)),
           source=hash_file(source), batches=batches, by_seed=groups, shared_fixes=shared_fixes,
           shared_spoils=shared_spoils, paired=patterns,
           scope="Question-level paired correctness on 48 previously used MMLU development questions. "
                 "Generated and submitted tokens are actual whole-batch historical totals for always running "
                 "the alternative. The either/all_three columns use known outcomes without a routing bill."))
    print(dict(groups), shared_fixes, shared_spoils)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
