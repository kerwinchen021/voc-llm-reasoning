"""Measure the CPU cost of the controller's decision (per token, online) and of exact scoring (offline).
Usage: python benchmark_policy.py [--tokens 512] [--rows 4400]"""
import argparse
import time
from pathlib import Path

import numpy as np

import voc_policy as vp

REPO = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--rows", type=int, default=4400)
    a = ap.parse_args()
    w = vp.load_weights(REPO / "model")
    rng = np.random.RandomState(0)
    X = w.mean + w.scale * rng.randn(a.tokens, w.n_features)
    rule = vp.StopRule(w, "balanced")
    t0 = time.perf_counter()
    for x in X:
        rule.step(x)
    per_tok = (time.perf_counter() - t0) / a.tokens
    t0 = time.perf_counter()
    for _ in range(20):
        vp.decide_trajectory(w, X, "balanced")
    vec = (time.perf_counter() - t0) / 20
    print(f"online decision: {per_tok * 1e6:.1f} us per answer token (numpy, 1 CPU core)")
    print(f"offline vectorised rule: {vec * 1e3:.2f} ms per {a.tokens}-token trajectory "
          f"-> {vec * a.rows:.1f} s for {a.rows} trajectories")


if __name__ == "__main__":
    main()
