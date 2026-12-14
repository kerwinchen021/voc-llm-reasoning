"""Unit tests for the deployed decision rule (scripts/voc_policy.py) and the shipped weights in model/."""
import json

import numpy as np
import pytest

from conftest import REPO
import voc_policy as vp

W = REPO / "model"


def test_rolling_mean_matches_naive():
    x = np.random.RandomState(0).rand(50)
    naive = [x[max(0, i - 15):i + 1].mean() for i in range(50)]
    assert np.allclose(vp.rolling_mean(x, 16), naive)


def test_tail_features_order_and_values():
    f = vp.tail_features(32, [0.0, -1.0, -3.0], [0.0, 2.0, 4.0], 64)
    assert f.shape == (6,)
    assert f[0] == pytest.approx(32 / 512) and f[5] == pytest.approx(1.0)
    assert f[1] == pytest.approx(-4 / 3) and f[2] == pytest.approx(2.0)


def test_tail_features_rejects_empty_history():
    with pytest.raises(ValueError):
        vp.tail_features(0, [], [0.0], 10)


def test_shipped_weights_load_and_are_consistent():
    w = vp.load_weights(W)
    assert w.n_features == 134
    for m in vp.MODES:
        assert w.theta(m).shape == (136,)          # 134 features + rolling p_stop + bias = 136 policy weights
    meta = json.loads((W / "voc_v68_controller.json").read_text())
    assert meta["modes"]["balanced"]["lam"] == 0.2
    assert meta["modes"]["balanced"]["dev_out_of_fold"]["acc"] == pytest.approx(42.89, abs=0.01)


def test_unknown_mode_is_rejected():
    with pytest.raises(vp.WeightsError, match="unknown mode"):
        vp.load_weights(W).theta("fastest")


def test_missing_weights_give_clear_error(tmp_path):
    with pytest.raises(vp.WeightsError, match="missing controller weight"):
        vp.load_weights(tmp_path)


def test_inconsistent_shapes_are_rejected(tmp_path):
    (tmp_path / "voc_v68_controller.json").write_text(json.dumps({"pca_dim": 64}))
    np.savez(tmp_path / "voc_v68_controller.npz", scaler_mean=np.zeros(134), scaler_scale=np.ones(134), stop_coef=np.zeros(130),
             stop_intercept=np.zeros(1), **{f"pg_theta_{m}": np.zeros(136) for m in vp.MODES})
    with pytest.raises(vp.WeightsError, match="inconsistent shapes"):
        vp.load_weights(tmp_path)


def test_stop_rule_validates_input():
    rule = vp.StopRule(vp.load_weights(W), "balanced")
    with pytest.raises(ValueError):
        rule.step(np.zeros(10))
    with pytest.raises(ValueError):
        rule.step(np.full(134, np.nan))


@pytest.mark.parametrize("mode", vp.MODES)
def test_online_rule_equals_vectorised_rule(mode):
    """The token-by-token rule used online and the vectorised offline rule must pick the same exit token."""
    w = vp.load_weights(W)
    rng = np.random.RandomState(3)
    for _ in range(20):
        X = w.mean + w.scale * rng.randn(int(rng.randint(1, 200)), w.n_features)
        rule = vp.StopRule(w, mode)
        online = next((t for t, x in enumerate(X) if rule.step(x)), None)
        assert online == vp.decide_trajectory(w, X, mode)


def test_offline_training_rule_equals_deployed_rule(te):
    """train_eval.Batch.rollseg (used to train and score) and the deployed rolling mean give the same p_stop average."""
    rng = np.random.RandomState(4)
    rows = [dict(n=n, ok=np.zeros(n + 1), cost=np.zeros(n + 1)) for n in rng.randint(1, 60, 12)]
    B = te.Batch(rows)
    p = rng.rand(B.N)
    r = B.rollseg(p)
    for i, row in enumerate(rows):
        seg = slice(B.start[i], B.start[i] + row["n"] + 1)
        assert np.allclose(r[seg], vp.rolling_mean(p[seg], 16))
