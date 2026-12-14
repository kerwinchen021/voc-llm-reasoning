"""Unit tests for the exact objective and gradient in scripts/train_eval.py (class Batch)."""
import numpy as np
import pytest


def _rows(rng, k=6):
    rows = []
    for n in rng.randint(0, 9, k):
        rows.append(dict(n=int(n), ok=(rng.rand(n + 1) < 0.5).astype(float), cost=np.sort(rng.randint(1, 50, n + 1)).astype(float)))
    return rows


def _brute(rows, s):
    """E[ok], E[cost] by enumerating where each trajectory stops (stop at i with prob prod_{j<i}(1-s_j) s_i)."""
    acc = cost = 0.0; k = 0
    for r in rows:
        alive = 1.0
        for i in range(r["n"] + 1):
            si = 1.0 if i == r["n"] else s[k + i]
            acc += alive * si * r["ok"][i]; cost += alive * si * r["cost"][i]
            alive *= 1 - si
        k += r["n"] + 1
    return acc / len(rows), cost / len(rows)


def test_evaluate_matches_enumeration(te):
    rng = np.random.RandomState(0)
    rows = _rows(rng); B = te.Batch(rows); s = rng.rand(B.N)
    assert np.allclose(B.evaluate(s), _brute(rows, s))


def test_terminal_point_always_stops(te):
    rows = _rows(np.random.RandomState(1)); B = te.Batch(rows)
    w, P, s = B.weights(np.zeros(B.N))
    assert np.allclose(np.bincount(B.seg, w), 1.0)        # probability mass of each trajectory sums to one


def test_value_to_go_recursion(te):
    rng = np.random.RandomState(2)
    rows = _rows(rng); B = te.Batch(rows); s = rng.rand(B.N); R = rng.randn(B.N)
    V, Vn = B.value_to_go(s, R)
    for i, r in enumerate(rows):
        a, n = B.start[i], r["n"]
        assert V[a + n] == pytest.approx(R[a + n])          # terminal
        for t in range(n):
            assert V[a + t] == pytest.approx(s[a + t] * R[a + t] + (1 - s[a + t]) * V[a + t + 1])


def test_exact_gradient_matches_finite_differences(te):
    rng = np.random.RandomState(3)
    rows = _rows(rng, 5); B = te.Batch(rows); s = rng.uniform(0.1, 0.9, B.N); R = rng.randn(B.N)
    J = lambda x: float((B.weights(x)[0] * R).sum())
    g = B.grad_s(s, R)
    for i in np.flatnonzero(~B.term):
        e = np.zeros(B.N); e[i] = 1e-6
        assert g[i] == pytest.approx((J(s + e) - J(s - e)) / 2e-6, abs=1e-5)


def test_fold_is_stable_and_balanced(te):
    assert te.fold("mmlupro:test:456") == te.fold("mmlupro:test:456")
    f = [te.fold(f"q{i}") for i in range(2000)]
    assert 0.45 < np.mean(f) < 0.55
