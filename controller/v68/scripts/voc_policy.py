"""Torch-free core of the v68 STOP/CONTINUE decision rule, shared by the online runner (voc_controller.py) and the tests.

The deployed rule (see model/voc_v68_controller.json, field "policy"):
    z_t      = (x_t - scaler_mean) / scaler_scale                      x_t: 134 free features after t answer tokens
    p_t      = sigmoid(stop_coef . z_t + stop_intercept)                p(correct if we exit now)
    pbar_t   = mean(p_{t-15..t})                                       rolling mean over the last 16 decision points
    EXIT at t  iff  theta_mode . [z_t, pbar_t, 1] > 0

Everything here is plain numpy so it can be unit-tested and benchmarked without a GPU.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODES = ("accuracy_first", "balanced", "token_first")
ROLL_WINDOW = 16
WEIGHT_FILES = ("voc_v68_controller.json", "voc_v68_controller.npz")


class WeightsError(RuntimeError):
    """Raised when the controller weights are missing or inconsistent."""


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean of the last `w` values up to and including each position (shorter windows at the start)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.r_[0.0, x])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def tail_features(t: int, lp_prev, ent_prev, think_len: int) -> np.ndarray:
    """The 6 non-hidden-state features, in the order of model/voc_v68_controller.json:
    position t/512, rolling mean (16, 64) of the log-prob and entropy of the answer tokens written so far, think_len/64."""
    lp, en = np.asarray(lp_prev, float), np.asarray(ent_prev, float)
    if lp.size == 0 or en.size == 0:
        raise ValueError("lp_prev and ent_prev must contain at least the initial 0.0 entry")
    def roll(x, w):
        return float(np.mean(x[max(0, len(x) - w):]))
    return np.array([t / 512, roll(lp, 16), roll(en, 16), roll(lp, 64), roll(en, 64), think_len / 64], np.float32)


@dataclass
class PolicyWeights:
    meta: dict
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    thetas: dict

    @property
    def n_features(self) -> int:
        return int(self.mean.shape[0])

    def theta(self, mode: str) -> np.ndarray:
        if mode not in self.thetas:
            raise WeightsError(f"unknown mode {mode!r}; available: {sorted(self.thetas)}")
        return self.thetas[mode]


def load_weights(weights_dir) -> PolicyWeights:
    """Load and validate model/voc_v68_controller.{json,npz}. Raises WeightsError with a clear message."""
    w = Path(weights_dir)
    missing = [f for f in WEIGHT_FILES if not (w / f).is_file()]
    if missing:
        raise WeightsError(f"missing controller weight file(s) in {w}: {', '.join(missing)} "
                           "(run scripts/export_policy.py, or point --weights at the repository's model/ folder)")
    meta = json.loads((w / WEIGHT_FILES[0]).read_text())
    z = np.load(w / WEIGHT_FILES[1])
    need = ["scaler_mean", "scaler_scale", "stop_coef", "stop_intercept"] + [f"pg_theta_{m}" for m in MODES]
    absent = [k for k in need if k not in z.files]
    if absent:
        raise WeightsError(f"{w / WEIGHT_FILES[1]} lacks arrays: {', '.join(absent)}")
    mean, scale, coef = z["scaler_mean"], z["scaler_scale"], z["stop_coef"]
    d = mean.shape[0]
    if scale.shape != (d,) or coef.shape != (d,):
        raise WeightsError(f"inconsistent shapes: scaler_mean {mean.shape}, scaler_scale {scale.shape}, stop_coef {coef.shape}")
    if np.any(scale <= 0):
        raise WeightsError("scaler_scale must be positive")
    thetas = {m: z[f"pg_theta_{m}"] for m in MODES}
    for m, th in thetas.items():
        if th.shape != (d + 2,):
            raise WeightsError(f"pg_theta_{m} has shape {th.shape}, expected ({d + 2},) = features + rolling p_stop + bias")
    n_layers = len(meta.get("layers", (14, 21)))
    expected = n_layers * int(meta.get("pca_dim", 64)) + 6
    if d != expected:
        raise WeightsError(f"{d} features in the weights but the metadata implies {expected} "
                           f"({n_layers} layers x pca_dim + 6)")
    return PolicyWeights(meta, mean, scale, coef, float(np.ravel(z["stop_intercept"])[0]), thetas)


class StopRule:
    """Stateful per-question decision rule. Call `step(x_t)` once per answer token; it returns True to EXIT."""

    def __init__(self, weights: PolicyWeights, mode: str = "balanced"):
        self.w = weights
        self.theta = weights.theta(mode)
        self.p_hist: list[float] = []

    def p_stop(self, x: np.ndarray) -> float:
        z = (np.asarray(x, np.float64) - self.w.mean) / self.w.scale
        return float(1.0 / (1.0 + np.exp(-(z @ self.w.coef + self.w.intercept)))), z

    def step(self, x: np.ndarray) -> bool:
        x = np.asarray(x)
        if x.shape != (self.w.n_features,):
            raise ValueError(f"feature vector has shape {x.shape}, expected ({self.w.n_features},)")
        if not np.all(np.isfinite(x)):
            raise ValueError("feature vector contains NaN or inf")
        p, z = self.p_stop(x)
        self.p_hist.append(p)
        pbar = float(np.mean(self.p_hist[-ROLL_WINDOW:]))
        return float(np.r_[z, pbar, 1.0] @ self.theta) > 0


def decide_trajectory(weights: PolicyWeights, X: np.ndarray, mode: str = "balanced") -> int | None:
    """Vectorised offline version of StopRule over a whole trajectory X (n x d). Returns the first exit index or None."""
    X = np.asarray(X, np.float64)
    if X.ndim != 2 or X.shape[1] != weights.n_features:
        raise ValueError(f"X has shape {X.shape}, expected (n, {weights.n_features})")
    if len(X) == 0:
        return None
    Z = (X - weights.mean) / weights.scale
    p = 1.0 / (1.0 + np.exp(-(Z @ weights.coef + weights.intercept)))
    pbar = rolling_mean(p, ROLL_WINDOW)
    score = np.c_[Z, pbar, np.ones(len(X))] @ weights.theta(mode)
    hit = np.flatnonzero(score > 0)
    return int(hit[0]) if hit.size else None
