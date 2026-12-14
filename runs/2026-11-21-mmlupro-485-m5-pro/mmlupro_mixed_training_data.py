"""Align the two measured development panels at each causal decision point."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_cap512_joint_routing import decision_features
from mmlupro_initial_cap_checkpoint import checkpoint, controls
from mmlupro_mixed_action_headroom import ACTIONS, data_477, data_485
import portable_voc


NAME = "mmlupro-mixed-training-data-development"


@dataclass(frozen=True)
class TrainingPanel:
    keys: tuple
    sources: dict
    folds: np.ndarray
    batches: np.ndarray
    seeds: np.ndarray
    early: np.ndarray
    late: np.ndarray
    ledger: np.ndarray
    eligible: np.ndarray
    original: np.ndarray


def payload(root, study, keys):
    _,questions,_,batches = controls(root,study)
    values = {}
    for name,ids,seed,short,long,_ in batches:
        fold = sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        for key,a,b in zip(ids,short["rows"],long["rows"],strict=True):
            pair = (key,seed)
            assert pair==(a["id"],a["seed"])==(b["id"],b["seed"]) and pair not in values
            stop = checkpoint(a,b)
            capped = (b["answer"] or {}).get("finish_reason")=="length"
            subject = questions[key]
            early,_ = decision_features(subject,{"answer":a["answer"]},True)
            late,_ = decision_features(subject,{"answer":b["answer"]},True)
            values[pair] = (early,late,subject["category"],fold,f"{study}/{name}",stop,capped)
    assert values.keys()==set(keys)
    return [values[key] for key in keys]


def load(root):
    supported = (("477",data_477),("485",data_485))
    sources = {}
    data = {}
    categories = set()
    roster = set()
    for study,provider in supported:
        stamps,keys,ledger,eligible,original,seeds = provider(root)
        ids = {key for key,_ in keys}
        assert roster.isdisjoint(ids) and len(keys)==2*len(ids)==2*int(study)
        roster.update(ids)
        states = payload(root,study,keys)
        categories.update(row[2] for row in states)
        sources.update(stamps)
        data[study] = (keys,ledger,eligible,original,seeds,states)
    names = tuple(sorted(categories))
    panels = {}
    for study,(keys,ledger,eligible,original,seeds,states) in data.items():
        early,late,topics,folds,batches,stop,capped = zip(*states,strict=True)
        category = np.asarray(topics)[:,None]==np.asarray(names)
        before = np.column_stack((early,category))
        after = np.column_stack((late,category))
        assert np.isfinite(before).all() and np.isfinite(after).all()
        assert np.array_equal(eligible[:,ACTIONS.index("readout_384")],stop)
        assert np.array_equal(eligible[:,ACTIONS.index("raw_readout_0")],capped)
        assigned = dict(zip(keys,folds,strict=True))
        assert len(assigned)==len(keys) and np.array_equal(seeds,[seed for _,seed in keys])
        assert all(len({assigned[qid,seed] for seed in set(seeds)})==1 for qid,_ in keys)
        group = np.asarray(batches)
        assert all(len(set(np.asarray(folds)[group==name]))==1 for name in set(group))
        panels[study] = TrainingPanel(keys,dict(sources),np.asarray(folds),group,seeds,before,after,
                                     ledger,eligible,original)
    return names,panels


def run(root):
    names,panels = load(root)
    result = {}
    for study,panel in panels.items():
        result[study] = dict(states=len(panel.keys),features_before_checkpoint=panel.early.shape[1],
            features_after_checkpoint=panel.late.shape[1],
            by_seed={int(seed):dict(states=int((panel.seeds==seed).sum()),
                folds=dict(sorted(Counter(map(int,panel.folds[panel.seeds==seed])).items())))
                for seed in set(panel.seeds)},sources=panel.sources)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"PREFLIGHT.next"
    staged.write_text(json.dumps(dict(panels=result,categories=names,runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Features are available at their respective raw checkpoints. Gold and recovered answers "
        "enter the cost-and-score ledger, not the features. The same question remains in one fold for "
        "both of its seeds. No independent dataset or model inference."),indent=2)+"\n")
    staged.replace(folder/"PREFLIGHT.json")
    print(json.dumps({name:row["by_seed"] for name,row in result.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
