"""Integration test: synthetic RES_DIR -> train_eval.py -> make_table.py -> export_policy.py -> deployed rule, on CPU."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO, SCRIPTS
import voc_policy as vp


def _run(args, bank, check=True):
    env = dict(os.environ, VOC_DATA=str(bank), VOC_COHORTS="cohort.jsonl", PCADIM="8", LAMS="0.05 0.2 0.4")
    p = subprocess.run([sys.executable, *args], cwd=SCRIPTS, env=env, capture_output=True, text=True, timeout=600)
    if check:
        assert p.returncode == 0, p.stderr[-2000:]
    return p


@pytest.fixture(scope="module")
def trained(synth_bank):
    out = synth_bank / "out.json"
    _run(["train_eval.py", str(synth_bank), str(synth_bank / "ref.json"), str(out)], synth_bank)
    return out


def test_train_eval_writes_out_of_fold_summary(trained):
    S = json.loads(trained.read_text())["summary"]
    for k in ("PG-greedy|0.2", "v60-no-early-exit", "fixed-cap|128", "SEL:PG-greedy@Original70"):
        assert k in S and S[k]["n"] == 48
        assert 0 <= S[k]["acc"] <= 100 and S[k]["tok"] > 0
    # the controller never costs more than writing the whole answer
    assert S["PG-greedy|0.4"]["tok"] <= S["v60-no-early-exit"]["tok"] + 1e-6


def test_make_table_renders(trained, synth_bank):
    p = _run(["make_table.py", str(trained), "--model", "synthetic"], synth_bank)
    assert "| Ours · balanced (λ=0.2) |" in p.stdout


def test_export_then_deploy(trained, synth_bank, tmp_path):
    npz = tmp_path / "voc_v68_controller.npz"
    _run(["export_policy.py", str(synth_bank), str(trained), str(npz)], synth_bank)
    meta = json.loads(npz.with_suffix(".json").read_text()); meta["pca_dim"] = 8
    npz.with_suffix(".json").write_text(json.dumps(meta))
    w = vp.load_weights(tmp_path)
    X = np.random.RandomState(0).randn(30, w.n_features)
    t = vp.decide_trajectory(w, X, "balanced")
    assert t is None or 0 <= t < 30


def test_bad_inputs_fail_cleanly(synth_bank, tmp_path):
    p = _run(["train_eval.py", str(tmp_path / "nope"), "-", str(tmp_path / "o.json")], synth_bank, check=False)
    assert p.returncode == 2 and "RES_DIR not found" in p.stderr
    p = _run(["train_eval.py", str(synth_bank)], synth_bank, check=False)
    assert p.returncode == 2 and "usage" in p.stderr
    p = _run(["make_table.py", str(tmp_path / "missing.json")], synth_bank, check=False)
    assert p.returncode == 2 and "file not found" in p.stderr
