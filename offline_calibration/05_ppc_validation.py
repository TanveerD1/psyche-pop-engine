"""Step 05: Posterior Predictive Checks (PPC) & crowd stability validation.

Simulates 200 NPCs for 7 days (168 hours) under the fitted hierarchical OU
dynamics and compares lag-1h, lag-4h, and lag-24h PAD autocorrelation functions
against empirical ESM targets. Also checks subcritical panic decay.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_CACHE = ROOT / "datasets" / "cache"
OUT_CACHE = ROOT / "cache"
OUT_PATH = OUT_CACHE / "step05_ppc.npz"


def _compute_mean_acf(series: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Computes population-averaged ACF at specified lags for (N, T, 3) array."""
    n, t, d = series.shape
    out = np.zeros((d, len(lags)), dtype=np.float64)
    for k, lag in enumerate(lags):
        vals = []
        for i in range(n):
            for ch in range(d):
                x = series[i, :, ch]
                x = x - x.mean()
                denom = float(np.sum(x * x))
                if denom > 1e-12:
                    vals.append((ch, float(np.sum(x[:-lag] * x[lag:]) / denom)))
        for ch in range(d):
            ch_vals = [v for c, v in vals if c == ch]
            out[ch, k] = float(np.mean(ch_vals)) if ch_vals else 0.0
    return out


def run() -> dict:
    OUT_CACHE.mkdir(parents=True, exist_ok=True)
    s1 = np.load(OUT_CACHE / "step01_traits.npz", allow_pickle=False)
    s2 = np.load(OUT_CACHE / "step02_ou.npz", allow_pickle=False)
    s4 = np.load(OUT_CACHE / "step04_hawkes_trust.npz", allow_pickle=False)
    esm = np.load(DATA_CACHE / "esm_social_processed.npz", allow_pickle=False)

    lags = np.asarray(esm["esm_acf_lags_hours"], dtype=np.int32)
    targets = np.asarray(esm["esm_acf_targets"], dtype=np.float64)

    L_pop = np.asarray(s1["pop_trait_cholesky"], dtype=np.float64)
    base_W = np.asarray(s1["trait_to_base_pad_W"], dtype=np.float64)
    base_b = np.asarray(s1["trait_to_base_pad_b"], dtype=np.float64)
    th_W = np.asarray(s2["trait_to_theta_diag_W"], dtype=np.float64)
    th_b = np.asarray(s2["trait_to_theta_diag_b"], dtype=np.float64)
    th_off = np.asarray(s2["trait_to_theta_offdiag"], dtype=np.float64)
    sigma_L = np.asarray(s2["ou_sigma_cholesky"], dtype=np.float64)
    circ_W = np.asarray(s2["circadian_pad_weights"], dtype=np.float64)
    th_min = float(s2["theta_diag_min"][0])
    th_max = float(s2["theta_diag_max"][0])

    rng = np.random.default_rng(202606)
    n_npcs = 200
    n_hours = 168
    substeps = 4
    dt = 1.0 / substeps
    sqrt_dt = np.sqrt(dt)

    z = rng.standard_normal((n_npcs, 5)) @ L_pop.T
    base_pad = np.clip(z @ base_W.T + base_b[None, :], -0.6, 0.6)
    theta_diag = np.clip(np.exp(z @ th_W.T + th_b[None, :]), th_min, th_max)

    x = base_pad.copy()
    traj = np.zeros((n_npcs, n_hours, 3), dtype=np.float64)
    for h in range(n_hours):
        traj[:, h, :] = x
        for sub in range(substeps):
            tod = h + sub * dt
            circ = np.array([np.sin(2.0 * np.pi * tod / 24.0), np.cos(2.0 * np.pi * tod / 24.0)])
            mu = base_pad + (circ_W @ circ)[None, :]
            decay = np.exp(-theta_diag * dt)
            err = mu - x
            # Diagonal exact decay + gentle off-diagonal drift + correlated Wiener noise
            x = mu + (x - mu) * decay + (err @ th_off.T) * dt + (rng.standard_normal((n_npcs, 3)) @ sigma_L.T) * sqrt_dt
            x = 0.98 * np.tanh(x / 0.98)

    sim_acf = _compute_mean_acf(traj, lags)
    acf_rmse = float(np.sqrt(np.mean((sim_acf - targets) ** 2)))

    # Crowd contagion decay verification (mean-field Hawkes check)
    beta = np.asarray(s4["hawkes_decay_beta"], dtype=np.float64)
    alpha_exc = np.asarray(s4["hawkes_alpha_exc"], dtype=np.float64)
    k_eff = float(s4["hawkes_ref_neighbor_density"][0])
    r = np.array([1.5, 0.6], dtype=np.float64)
    peak_r = float(r.sum())
    for _ in range(300):  # 30 seconds at 10 Hz
        r = r * np.exp(-beta * 0.1) + (k_eff * 0.1 * alpha_exc @ np.tanh(r))
        peak_r = max(peak_r, float(r.sum()))
    final_r = float(r.sum())
    hawkes_subsided = bool(final_r < 0.1 * peak_r)

    payload = dict(
        lags_hours=lags,
        acf_targets=targets,
        acf_simulated=sim_acf,
        acf_rmse=np.array(acf_rmse, dtype=np.float64),
        hawkes_peak_sum=np.array(peak_r, dtype=np.float64),
        hawkes_final_sum_30s=np.array(final_r, dtype=np.float64),
        hawkes_subsided=np.array(hawkes_subsided),
    )
    np.savez_compressed(OUT_PATH, **payload)
    print(
        f"[05_ppc_validation] Saved {OUT_PATH} | acf_rmse={acf_rmse:.4f} | "
        f"hawkes_peak={peak_r:.3f} -> 30s={final_r:.4f} (subsided={hawkes_subsided})"
    )
    return payload


if __name__ == "__main__":
    run()
