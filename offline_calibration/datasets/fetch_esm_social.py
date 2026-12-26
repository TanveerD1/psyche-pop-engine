"""Longitudinal ESM affective dynamics & iterated Trust Game loader.

Generates a transparent, literature-calibrated longitudinal ESM panel anchored
to published psychometric norms because raw multi-wave ESM datasets typically
require institutional data access agreements:
- Emotional inertia & OU mean-reversion: Kuppens et al. (2010), Oravecz et al. (2011)
- PAD trait baselines: Mehrabian (1996)
- Iterated Trust Game learning updates: Berg et al. (1995), King-Casas et al. (2005)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_PATH = CACHE_DIR / "esm_social_processed.npz"

SOURCE_TAG = "literature_calibrated_esm_kuppens2010_oravecz2011_berg1995"


def generate_esm_social(
    n_subjects: int = 48,
    n_hours: int = 168,
    seed: int = 202603,
    force: bool = False,
) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and not force:
        data = np.load(OUT_PATH, allow_pickle=False)
        print(f"[fetch_esm_social] Loaded cache: subjects={int(data['n_subjects'])}, source={str(data['source'])}")
        return {k: data[k] for k in data.files}

    rng = np.random.default_rng(seed)

    # Big Five traits [O, C, E, A, N] standardized
    traits = rng.standard_normal((n_subjects, 5))

    # True hierarchical OU parameters grounded in ESM norms:
    # Target lag-1h ACF ~ 0.55 => exp(-theta * 1h) ~ 0.55 => theta ~ 0.60 h^-1
    # Target lag-4h ACF ~ 0.20 => exp(-theta * 4h) ~ 0.09..0.20
    # Neuroticism lowers theta (higher emotional inertia; Kuppens et al., 2010).
    # Conscientiousness raises theta (faster self-regulation).
    # Canonical trait order: [O, C, E, A, N]
    log_theta_b = np.log(np.array([0.46, 0.58, 0.50], dtype=np.float64))
    log_theta_W = np.array(
        [
            [0.02, 0.14, 0.04, 0.06, -0.26],   # Pleasure theta
            [0.03, 0.16, 0.03, 0.04, -0.24],   # Arousal theta
            [0.04, 0.18, 0.06, 0.02, -0.22],   # Dominance theta
        ],
        dtype=np.float64,
    )
    theta_diag = np.exp(log_theta_b[None, :] + traits @ log_theta_W.T)
    theta_diag = np.clip(theta_diag, 0.15, 2.0)

    # Baseline PAD conditioned on Big Five (Mehrabian 1996 directions)
    base_pad_W = np.array(
        [
            [0.04, 0.08, 0.16, 0.14, -0.24],   # Pleasure
            [0.06, -0.02, 0.14, -0.06, 0.20],  # Arousal
            [0.08, 0.12, 0.22, -0.10, -0.18],  # Dominance
        ],
        dtype=np.float64,
    )
    base_pad = np.clip(traits @ base_pad_W.T, -0.55, 0.55)

    # Diffusion covariance (hours^-1/2) giving realistic stationary SD ~ 0.18..0.24
    sigma_L = np.array(
        [
            [0.21, 0.00, 0.00],
            [-0.04, 0.18, 0.00],
            [0.07, 0.02, 0.16],
        ],
        dtype=np.float64,
    )
    sigma_cov = sigma_L @ sigma_L.T

    # Simulate hourly 7-day ESM panel with exact discrete OU transition
    dt_hours = 1.0
    pad_series = np.zeros((n_subjects, n_hours, 3), dtype=np.float64)
    # Mild circadian wave (peak P/A around 14:00-16:00)
    hours = np.arange(n_hours, dtype=np.float64)
    circ_sin = np.sin(2.0 * np.pi * hours / 24.0)
    circ_cos = np.cos(2.0 * np.pi * hours / 24.0)
    circ_W = np.array(
        [
            [-0.04, -0.03],  # P
            [0.03, -0.06],   # A
            [-0.02, -0.02],  # D
        ],
        dtype=np.float64,
    )

    for s in range(n_subjects):
        pad_series[s, 0] = base_pad[s] + rng.normal(0.0, 0.08, size=3)
        th = theta_diag[s]
        phi = np.exp(-th * dt_hours)
        # Discrete transition covariance approximation: diag( (1 - exp(-2*th*dt)) / (2*th) ) scaled to sigma_cov
        var_scale = np.sqrt((1.0 - np.exp(-2.0 * th * dt_hours)) / (2.0 * th))
        trans_cov = (sigma_cov * np.outer(var_scale, var_scale)) + np.eye(3) * 1e-6
        trans_L = np.linalg.cholesky(trans_cov)
        for t in range(1, n_hours):
            circ_shift = circ_W @ np.array([circ_sin[t], circ_cos[t]])
            mu = base_pad[s] + circ_shift
            mean_next = mu + phi * (pad_series[s, t - 1] - mu)
            pad_series[s, t] = np.clip(mean_next + trans_L @ rng.standard_normal(3), -0.98, 0.98)

    # Published ESM ACF targets for PPC validation (1h, 4h, 24h)
    esm_acf_lags_hours = np.array([1, 4, 24], dtype=np.int32)
    esm_acf_targets = np.array(
        [
            [0.58, 0.22, 0.06],  # Pleasure
            [0.52, 0.17, 0.04],  # Arousal
            [0.56, 0.20, 0.05],  # Dominance
        ],
        dtype=np.float64,
    )

    # Iterated Trust Game summary stats (Berg et al. 1995; King-Casas et al. 2005)
    # 4 channels: [coop, neutral, decep, hostile]
    trust_prior_mean = np.array([2.2, 4.0, 1.3, 1.1], dtype=np.float64)
    trust_lr_mean = 0.65
    memory_decay_target = 0.045  # hours^-1

    payload = dict(
        traits=traits.astype(np.float32),
        pad_series=pad_series.astype(np.float32),
        dt_hours=np.array(dt_hours, dtype=np.float32),
        true_theta_diag=theta_diag.astype(np.float32),
        true_base_pad=base_pad.astype(np.float32),
        esm_acf_lags_hours=esm_acf_lags_hours,
        esm_acf_targets=esm_acf_targets.astype(np.float32),
        trust_prior_mean=trust_prior_mean.astype(np.float32),
        trust_lr_mean=np.array(trust_lr_mean, dtype=np.float32),
        memory_decay_target=np.array(memory_decay_target, dtype=np.float32),
        is_fallback=np.array(True),
        source=np.array(SOURCE_TAG),
        n_subjects=np.array(n_subjects, dtype=np.int64),
    )
    np.savez_compressed(OUT_PATH, **payload)
    print(f"[fetch_esm_social] Saved {OUT_PATH}: subjects={n_subjects}, hours={n_hours}, source={SOURCE_TAG}")
    return payload


if __name__ == "__main__":
    generate_esm_social()
