"""Summarize physically metered paired wall time after independent verification."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from mmlupro_cap512_confirmation import ARMS, BATCH, SEEDS, STATES
import portable_voc


@dataclass(frozen=True)
class Pair:
    index: int
    questions: int
    first: str
    original_seconds: float
    candidate_seconds: float


def read(path):
    return json.loads(path.read_text())


def summarize(pairs):
    total = sum(row.questions for row in pairs)
    baseline = math.fsum(row.original_seconds for row in pairs)
    candidate = math.fsum(row.candidate_seconds for row in pairs)
    if not pairs:
        return None
    assert baseline>0 and candidate>0 and total>0
    return dict(batches=len(pairs),questions=total,
                original_seconds=baseline,candidate_seconds=candidate,
                original_seconds_per_question=baseline/total,candidate_seconds_per_question=candidate/total,
                saving_pct=100*(1-candidate/baseline))


def nearby_batch_interval(pairs,seed):
    """Resample contiguous blocks of four timed pairs to retain short-run dependence."""
    data = np.asarray([(row.original_seconds,row.candidate_seconds) for row in pairs])
    n = len(data)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n,size=(20000,(n+3)//4))
    indices = ((starts[:,:,None]+np.arange(4))%n).reshape(len(starts),-1)[:,:n]
    original,candidate = data[indices].sum(axis=1).T
    return np.quantile(100*(1-candidate/original),[.025,.975]).tolist()


def audit(output):
    manifest = read(output/"manifest.json")
    if (manifest["status"],manifest["states"],manifest["errors"])!=("complete",STATES,0):
        raise RuntimeError("Independent run has not completed. Its batch timings were not opened.")
    result = output/"INDEPENDENT_RESULT.json"
    attested = output/"INDEPENDENT_VERIFIED.json"
    certificate = read(attested)
    assert certificate["source_result"]==portable_voc.hash_file(result)
    registration = output/"REGISTRATION.json"
    lock = portable_voc.hash_file(registration)
    registration_data, result_data = read(registration),read(result)
    assert manifest["registration"]==result_data["registration"]==certificate["registration"]==lock
    ids = registration_data["ids"]
    assert len(ids)==847 and registration_data["batch"]==BATCH
    assert registration_data["seeds"]==list(SEEDS) and registration_data["arms"]==list(ARMS)
    expected = len(range(0,len(ids),BATCH))*len(SEEDS)
    assert len(result_data["batches"])==certificate["checked_batches"]==expected
    by_seed = {}
    for seed in SEEDS:
        pairs = []
        for start in range(0,len(ids),BATCH):
            index = start//BATCH
            path = output/"batches"/f"{index:03}-{seed}.json"
            assert portable_voc.hash_file(path)==result_data["batches"][path.name]
            block = read(path)
            group = ids[start:start+BATCH]
            assert (block["registration"],block["seed"],block["ids"])==(lock,seed,group)
            assert sorted(block["order"])==sorted(ARMS) and set(block["arms"])==set(ARMS)
            times = [block["arms"][arm]["seconds"] for arm in ARMS]
            assert all(math.isfinite(x) and x>0 for x in times)
            pairs.append(Pair(index,len(group),block["order"][0],*times))
        total = summarize(pairs)
        referenced = result_data["by_seed"][str(seed)]["arms"]
        assert total["questions"]==847
        assert math.isclose(total["original_seconds"],referenced[ARMS[0]]["seconds"],abs_tol=1e-7)
        assert math.isclose(total["candidate_seconds"],referenced[ARMS[1]]["seconds"],abs_tol=1e-7)
        quarters = [summarize([pairs[int(i)] for i in indices])
                    for indices in np.array_split(np.arange(len(pairs)),4)]
        by_seed[seed] = dict(total=total,savings_paired95_pct=nearby_batch_interval(pairs,seed),
            by_first_arm={arm:summarize([row for row in pairs if row.first==arm]) for arm in ARMS},
            consecutive_batch_quarters=quarters)
    return dict(registration=lock,independent_verification=portable_voc.hash_file(attested),by_seed=by_seed,
        scope="Observed same-machine arm wall time with randomized within-batch order. Both order "
        "strata and sequential quarters are descriptive robustness checks. The interval uses 20,000 "
        "paired resamples of consecutive four-batch blocks within each seed. This does not estimate idle-machine throughput.")


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
