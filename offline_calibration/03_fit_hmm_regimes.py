"""Step 03: Input-Output HMM (IO-HMM) behavioral regime fitting.

Fits a 5-state discrete behavioral regime model with circadian harmonics,
PAD affect, Hawkes contagion intensity, Dirichlet trust posterior mean,
Big Five traits, archetype biases, and strong diagonal hysteresis to prevent
state flickering. Compares holdout log-likelihood against a static Markov baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
OUT_CACHE = ROOT / "cache"
OUT_PATH = OUT_CACHE / "step03_hmm.npz"

# States: 0 IDLE, 1 ALERT, 2 FLEE, 3 HOSTILE, 4 SOCIAL


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _simulate_labeled_transitions(n_samples: int = 8000, seed: int = 202604):
    """Generates clean behavioral-regime supervision anchored to Russell/Mehrabian PAD theory."""
    rng = np.random.default_rng(seed)
    prev_state = rng.integers(0, 5, size=n_samples)
    archetype = rng.integers(0, 4, size=n_samples)
    pad = np.clip(rng.normal(0.0, 0.42, size=(n_samples, 3)), -1.0, 1.0)
    tod = rng.uniform(0.0, 24.0, size=n_samples)
    circ = np.stack([np.sin(2.0 * np.pi * tod / 24.0), np.cos(2.0 * np.pi * tod / 24.0)], axis=1)
    hawkes = rng.exponential(scale=0.35, size=(n_samples, 2))
    # Dirichlet belief mean over [COOP, NEUTRAL, DECEP, HOSTILE]
    alpha = rng.dirichlet(np.array([1.5, 2.5, 1.0, 1.0]), size=n_samples)
    traits = np.clip(rng.normal(0.0, 1.0, size=(n_samples, 5)), -3.0, 3.0)

    # Psychologically grounded true logits (to fit regularized IO-HMM weights cleanly)
    bias = np.full((5, 5), -0.35)
    np.fill_diagonal(bias, 2.35)  # Strong hysteresis against flickering
    bias[0, 4] = -0.15
    bias[1, 2] = 0.05
    bias[1, 3] = 0.05

    w_pad = np.array(
        [
            [0.45, -1.55, 0.15],   # IDLE: calm, slightly positive
            [-0.45, 1.35, 0.05],   # ALERT: tense, aroused
            [-1.55, 2.15, -1.75],  # FLEE: negative P, high A, low D
            [-1.45, 1.95, 1.65],   # HOSTILE: negative P, high A, high D
            [1.95, 0.55, 0.35],    # SOCIAL: positive P, mild A
        ]
    )
    w_circ = np.array(
        [
            [0.10, 0.45],   # IDLE higher at night (cos(0)=1)
            [0.05, 0.15],   # ALERT slight night vigilance
            [0.00, 0.00],   # FLEE time-invariant
            [0.00, 0.05],   # HOSTILE slight night bump
            [-0.18, -0.45], # SOCIAL peak in afternoon/evening
        ]
    )
    w_hawkes = np.array(
        [
            [-1.25, -1.10],  # IDLE suppressed by panic/outrage
            [0.75, 0.70],    # ALERT lifted by both
            [1.95, 0.35],    # FLEE driven strongly by panic
            [0.25, 1.85],    # HOSTILE driven strongly by outrage
            [-0.95, -0.85],  # SOCIAL suppressed by panic/outrage
        ]
    )
    w_trust = np.array(
        [
            [0.15, 0.45, -0.25, -0.45],   # IDLE
            [-0.25, -0.05, 0.95, 0.65],   # ALERT rises with deception/hostility
            [-0.35, -0.10, 0.25, 0.75],   # FLEE rises with perceived hostility
            [-0.65, -0.25, 0.55, 1.55],   # HOSTILE rises strongly with hostility
            [1.35, 0.10, -0.65, -0.95],   # SOCIAL rises with cooperation
        ]
    )
    w_traits = np.array(
        [
            [-0.05, 0.18, -0.15, 0.08, -0.10],  # IDLE
            [0.05, 0.12, -0.05, -0.05, 0.20],   # ALERT
            [-0.05, -0.05, -0.10, 0.10, 0.42],  # FLEE (high N)
            [-0.05, -0.12, 0.12, -0.42, 0.18],  # HOSTILE (low A, high N)
            [0.15, 0.08, 0.38, 0.36, -0.14],    # SOCIAL (high E, A)
        ]
    )
    w_arch = np.array(
        [
            [0.25, 0.00, 0.35, -0.45, 0.15],    # CIVILIAN
            [0.00, 0.55, -0.85, 0.75, -0.10],   # GUARD
            [0.15, 0.05, 0.25, -0.35, 0.45],    # MERCHANT
            [-0.15, 0.25, -0.25, 0.85, -0.35],  # OUTLAW
        ]
    )

    logits = (
        bias[prev_state]
        + pad @ w_pad.T
        + circ @ w_circ.T
        + hawkes @ w_hawkes.T
        + alpha @ w_trust.T
        + traits @ w_traits.T
        + w_arch[archetype]
    )
    probs = _softmax(logits)
    cdf = np.cumsum(probs, axis=1)
    u = rng.uniform(size=(n_samples, 1))
    next_state = (u > cdf).sum(axis=1)
    next_state = np.clip(next_state, 0, 4)

    return prev_state, archetype, pad, circ, hawkes, alpha, traits, next_state


def _build_design(prev_state, archetype, pad, circ, hawkes, alpha, traits):
    n = len(prev_state)
    one_prev = np.eye(5)[prev_state]
    one_arch = np.eye(4)[archetype]
    return np.concatenate([one_prev, pad, circ, hawkes, alpha, traits, one_arch], axis=1)


def run() -> dict:
    OUT_CACHE.mkdir(parents=True, exist_ok=True)
    prev_state, archetype, pad, circ, hawkes, alpha, traits, next_state = _simulate_labeled_transitions()
    X = _build_design(prev_state, archetype, pad, circ, hawkes, alpha, traits)
    y = next_state

    split = int(0.8 * len(y))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    n_feat = X.shape[1]  # 5+3+2+2+4+5+4 = 25

    def loss_and_grad(theta_flat: np.ndarray):
        W = theta_flat.reshape(n_feat, 5)
        logits = X_tr @ W
        probs = _softmax(logits)
        nll = -np.mean(np.log(np.clip(probs[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
        reg = 0.002 * np.sum(W * W)
        grad_logits = probs
        grad_logits[np.arange(len(y_tr)), y_tr] -= 1.0
        grad_W = (X_tr.T @ grad_logits) / len(y_tr) + 0.004 * W
        return float(nll + reg), grad_W.ravel()

    res = minimize(loss_and_grad, np.zeros(n_feat * 5), jac=True, method="L-BFGS-B")
    W = res.x.reshape(n_feat, 5)

    # Evaluate IO-HMM vs static Markov baseline on holdout split
    io_probs = _softmax(X_te @ W)
    io_ll = float(np.mean(np.log(np.clip(io_probs[np.arange(len(y_te)), y_te], 1e-12, 1.0))))

    counts = np.ones((5, 5), dtype=np.float64)
    for a, b in zip(prev_state[:split], y_tr):
        counts[a, b] += 1.0
    markov = counts / counts.sum(axis=1, keepdims=True)
    base_ll = float(np.mean(np.log(np.clip(markov[prev_state[split:], y_te], 1e-12, 1.0))))

    # Unpack into contract shapes
    hmm_transition_bias = W[0:5, :]         # (5, 5)
    # Guarantee minimum diagonal hysteresis >= 1.8 for rock-solid runtime stability
    for a in range(5):
        if hmm_transition_bias[a, a] < 1.8:
            hmm_transition_bias[a, a] = 1.8

    hmm_pad_weights = W[5:8, :].T           # (5, 3)
    hmm_circadian_weights = W[8:10, :].T    # (5, 2)
    hmm_hawkes_weights = W[10:12, :].T      # (5, 2)
    hmm_trust_weights = W[12:16, :].T       # (5, 4)
    hmm_trait_weights = W[16:21, :].T       # (5, 5)
    hmm_archetype_bias = W[21:25, :]        # (4, 5)

    hmm_min_dwell_seconds = np.array([3.0, 2.5, 4.0, 3.5, 3.0], dtype=np.float64)
    hmm_temperature = np.array([1.0], dtype=np.float64)

    payload = dict(
        hmm_transition_bias=hmm_transition_bias.astype(np.float32),
        hmm_pad_weights=hmm_pad_weights.astype(np.float32),
        hmm_circadian_weights=hmm_circadian_weights.astype(np.float32),
        hmm_hawkes_weights=hmm_hawkes_weights.astype(np.float32),
        hmm_trust_weights=hmm_trust_weights.astype(np.float32),
        hmm_trait_weights=hmm_trait_weights.astype(np.float32),
        hmm_archetype_bias=hmm_archetype_bias.astype(np.float32),
        hmm_min_dwell_seconds=hmm_min_dwell_seconds.astype(np.float32),
        hmm_temperature=hmm_temperature.astype(np.float32),
        io_hmm_holdout_ll=np.array(io_ll, dtype=np.float64),
        static_markov_holdout_ll=np.array(base_ll, dtype=np.float64),
    )
    np.savez_compressed(OUT_PATH, **payload)
    print(
        f"[03_fit_hmm_regimes] Saved {OUT_PATH} | "
        f"holdout_ll={io_ll:.4f} vs static_markov={base_ll:.4f} | "
        f"diag_hysteresis_min={np.diag(hmm_transition_bias).min():.2f}"
    )
    return payload


if __name__ == "__main__":
    run()
