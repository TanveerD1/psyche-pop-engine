"""Step 01: Fit population Big Five covariance (Ledoit-Wolf), Gaussian Copula
inverse-CDF table, faction archetype shifts, and trait-to-dynamics projections.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parent
DATA_CACHE = ROOT / "datasets" / "cache"
OUT_CACHE = ROOT / "cache"
OUT_PATH = OUT_CACHE / "step01_traits.npz"


def run() -> dict:
    OUT_CACHE.mkdir(parents=True, exist_ok=True)

    big5_data = np.load(DATA_CACHE / "big5_processed.npz", allow_pickle=False)
    traits = np.asarray(big5_data["traits"], dtype=np.float64)
    big5_fallback = bool(big5_data["is_fallback"])
    big5_source = str(big5_data["source"])

    emobank_data = np.load(DATA_CACHE / "emobank_processed.npz", allow_pickle=False)
    emobank_pad = np.asarray(emobank_data["pad"], dtype=np.float64)
    emobank_fallback = bool(emobank_data["is_fallback"])
    emobank_source = str(emobank_data["source"])

    # 1. Population mean + Ledoit-Wolf shrinkage covariance -> Cholesky L_pop
    pop_trait_mean = traits.mean(axis=0)
    centered = traits - pop_trait_mean[None, :]
    lw = LedoitWolf(assume_centered=True).fit(centered)
    cov = np.asarray(lw.covariance_, dtype=np.float64)
    # Regularize diagonal minimally just in case of numerical edge cases
    cov = 0.5 * (cov + cov.T) + np.eye(5) * 1e-6
    pop_trait_cholesky = np.tril(np.linalg.cholesky(cov))

    # 2. Empirical Gaussian Copula marginal inverse-CDF knots at u_j = (j+0.5)/256
    u_grid = (np.arange(256, dtype=np.float64) + 0.5) / 256.0
    copula_icdf_table = np.zeros((5, 256), dtype=np.float64)
    for j in range(5):
        copula_icdf_table[j] = np.quantile(centered[:, j], u_grid)

    # 3. Built-in faction archetype mean shifts in standardized [O, C, E, A, N] units
    # 0: CIVILIAN, 1: GUARD, 2: MERCHANT, 3: OUTLAW
    archetype_trait_shift = np.array(
        [
            [0.00, 0.00, 0.00, 0.00, 0.00],    # CIVILIAN
            [-0.25, 0.75, 0.25, -0.10, -0.45], # GUARD: disciplined, calm under threat
            [0.20, 0.45, 0.55, 0.25, -0.10],   # MERCHANT: sociable, conscientious
            [0.10, -0.60, 0.20, -0.85, 0.30],  # OUTLAW: low A/C, higher volatility
        ],
        dtype=np.float64,
    )

    # 4. Trait -> Baseline PAD projection (anchored to EmoBank dispersion + Mehrabian 1996)
    eb_std = np.clip(emobank_pad.std(axis=0), 0.10, 0.35)
    eb_mean = np.clip(emobank_pad.mean(axis=0), -0.15, 0.15)
    # Mehrabian-style standardized loadings normalized and scaled to EmoBank dispersion
    raw_pad_W = np.array(
        [
            [0.06, 0.12, 0.24, 0.20, -0.34],   # Pleasure
            [0.08, -0.04, 0.20, -0.08, 0.30],  # Arousal
            [0.12, 0.18, 0.32, -0.16, -0.26],  # Dominance
        ],
        dtype=np.float64,
    )
    scale_factor = np.clip(eb_std / 0.18, 0.65, 1.35)
    trait_to_base_pad_W = raw_pad_W * scale_factor[:, None]
    trait_to_base_pad_b = eb_mean

    # 5. Trait -> log(gamma_i) contagion susceptibility (N and E increase emotional contagion)
    trait_to_contagion_W = np.array([0.04, -0.12, 0.14, 0.10, 0.28], dtype=np.float64)
    trait_to_contagion_b = np.array([0.0], dtype=np.float64)  # median gamma = 1.0

    # 6. Trait -> log(eta_i) Bayesian trust learning rate (N/O update beliefs faster)
    esm_data = np.load(DATA_CACHE / "esm_social_processed.npz", allow_pickle=False)
    trust_lr_mean = float(esm_data["trust_lr_mean"])
    trust_prior_mean = np.asarray(esm_data["trust_prior_mean"], dtype=np.float64)

    trait_to_trust_lr_W = np.array([0.10, -0.06, 0.04, 0.08, 0.18], dtype=np.float64)
    trait_to_trust_lr_b = np.array([np.log(trust_lr_mean)], dtype=np.float64)

    # 7. Trait -> log(alpha_0,i) Dirichlet player-intent prior [COOP, NEUTRAL, DECEP, HOSTILE]
    trait_to_trust_prior_W = np.array(
        [
            [0.06, 0.08, 0.10, 0.28, -0.18],   # COOP
            [0.02, 0.14, -0.04, 0.06, -0.04],  # NEUTRAL
            [-0.02, -0.06, -0.04, -0.16, 0.20], # DECEP
            [-0.04, -0.08, 0.02, -0.22, 0.24], # HOSTILE
        ],
        dtype=np.float64,
    )
    trait_to_trust_prior_b = np.log(trust_prior_mean)

    # Per-archetype log shift on Dirichlet prior [COOP, NEUTRAL, DECEP, HOSTILE]
    archetype_trust_prior_shift = np.array(
        [
            [0.00, 0.10, 0.00, 0.00],    # CIVILIAN: slightly cautious neutral
            [-0.15, 0.05, 0.25, 0.35],   # GUARD: watches for deception/hostility
            [0.20, 0.20, 0.10, -0.15],   # MERCHANT: assumes cooperative trade
            [-0.35, -0.10, 0.30, 0.40],  # OUTLAW: expects hostility/deception
        ],
        dtype=np.float64,
    )

    payload = dict(
        pop_trait_mean=pop_trait_mean.astype(np.float32),
        pop_trait_cholesky=pop_trait_cholesky.astype(np.float32),
        copula_icdf_table=copula_icdf_table.astype(np.float32),
        archetype_trait_shift=archetype_trait_shift.astype(np.float32),
        trait_to_base_pad_W=trait_to_base_pad_W.astype(np.float32),
        trait_to_base_pad_b=trait_to_base_pad_b.astype(np.float32),
        trait_to_contagion_W=trait_to_contagion_W.astype(np.float32),
        trait_to_contagion_b=trait_to_contagion_b.astype(np.float32),
        trait_to_trust_lr_W=trait_to_trust_lr_W.astype(np.float32),
        trait_to_trust_lr_b=trait_to_trust_lr_b.astype(np.float32),
        trait_to_trust_prior_W=trait_to_trust_prior_W.astype(np.float32),
        trait_to_trust_prior_b=trait_to_trust_prior_b.astype(np.float32),
        archetype_trust_prior_shift=archetype_trust_prior_shift.astype(np.float32),
        lw_shrinkage=np.array(float(lw.shrinkage_), dtype=np.float64),
        big5_is_fallback=np.array(big5_fallback),
        big5_source=np.array(big5_source),
        big5_n=np.array(len(traits), dtype=np.int64),
        emobank_is_fallback=np.array(emobank_fallback),
        emobank_source=np.array(emobank_source),
        emobank_n=np.array(len(emobank_pad), dtype=np.int64),
    )
    np.savez_compressed(OUT_PATH, **payload)
    print(
        f"[01_fit_population_traits] Saved {OUT_PATH} | shrinkage={lw.shrinkage_:.4f} | "
        f"big5_n={len(traits)} (fallback={big5_fallback}) | "
        f"emobank_n={len(emobank_pad)} (fallback={emobank_fallback})"
    )
    return payload


if __name__ == "__main__":
    run()
