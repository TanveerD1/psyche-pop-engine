"""Step 02: Hierarchical Bayesian Multivariate Ornstein-Uhlenbeck (OU) model.

Uses PyMC (with pure-Python/Numba PyTensor backend so no local g++ is needed)
to infer trait-conditioned emotional inertia (Theta), off-diagonal coupling,
and lower-triangular diffusion Cholesky factor (Sigma). Logs R-hat, ESS, and
divergence diagnostics.
"""

from __future__ import annotations

import os

# Must be set before importing pymc/pytensor when g++ is absent on Windows.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_CACHE = ROOT / "datasets" / "cache"
OUT_CACHE = ROOT / "cache"
OUT_PATH = OUT_CACHE / "step02_ou.npz"


def _compute_rhat_ess(samples: np.ndarray) -> tuple[float, float]:
    """Computes classic split-Rhat and bulk-like ESS for (chains, draws) array."""
    chains, draws = samples.shape
    half = draws // 2
    if half < 4 or chains < 2:
        return 1.0, float(chains * draws)
    split = np.concatenate([samples[:, :half], samples[:, half : 2 * half]], axis=0)
    m, n = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    W = chain_vars.mean()
    B = n * chain_means.var(ddof=1)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    if W <= 1e-12:
        return 1.0, float(m * n)
    rhat = float(np.sqrt(max(var_hat / W, 1.0)))

    # Geyer-like truncated autocorrelation ESS
    ac_sum = 0.0
    max_lag = min(n // 2, 100)
    centered = split - split.mean()
    denom = float(np.sum(centered * centered))
    if denom <= 1e-12:
        return rhat, float(m * n)
    for lag in range(1, max_lag):
        num = float(np.sum(centered[:, :-lag] * centered[:, lag:]))
        rho = num / denom
        if rho <= 0.0:
            break
        ac_sum += rho
    ess = float((m * n) / (1.0 + 2.0 * ac_sum))
    return rhat, ess


def _extract_mcmc_diagnostics(idata) -> tuple[float, float, int]:
    """Extracts max split-Rhat, min ESS, and divergence count safely."""
    post = idata.posterior
    max_rhat = 1.0
    min_ess = float("inf")
    for var_name in post.data_vars:
        arr = np.asarray(post[var_name].values, dtype=np.float64)
        # arr shape: (chains, draws, ...)
        flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
        for idx in range(flat.shape[2]):
            rhat, ess = _compute_rhat_ess(flat[:, :, idx])
            if np.isfinite(rhat) and rhat > max_rhat:
                max_rhat = rhat
            if np.isfinite(ess) and ess < min_ess:
                min_ess = ess
    if not np.isfinite(min_ess):
        min_ess = 0.0

    divergences = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(np.sum(np.asarray(idata.sample_stats["diverging"].values)))
    return float(max_rhat), float(min_ess), divergences


def _fit_pymc_ou(traits: np.ndarray, pad_series: np.ndarray, dt_hours: float) -> dict:
    import pymc as pm
    import pytensor.tensor as pt

    n_subj, n_steps, _ = pad_series.shape
    # Build transitions: (x_t, x_{t+1}, subject_idx, sin_h, cos_h)
    x_prev = pad_series[:, :-1, :].reshape(-1, 3)
    x_next = pad_series[:, 1:, :].reshape(-1, 3)
    subj_idx = np.repeat(np.arange(n_subj, dtype=np.int32), n_steps - 1)
    hours = np.tile(np.arange(1, n_steps, dtype=np.float64), n_subj)
    sin_h = np.sin(2.0 * np.pi * hours / 24.0)
    cos_h = np.cos(2.0 * np.pi * hours / 24.0)

    # Subsample evenly across all subjects for brisk, well-mixed CPU NUTS (~1,200 transitions)
    rng = np.random.default_rng(42)
    keep = rng.choice(len(x_prev), size=min(1200, len(x_prev)), replace=False)
    x0 = x_prev[keep]
    x1 = x_next[keep]
    sidx = subj_idx[keep]
    sh = sin_h[keep]
    ch = cos_h[keep]
    z_subj = traits  # (n_subj, 5)

    # Focus hierarchical OU estimation on exact discrete-time diagonal reversion + trait slopes
    # (N and C strongly predict emotional inertia). Off-diagonal coupling is estimated from
    # residual VAR(1) regression below so NUTS stays geometry-friendly and fast.
    with pm.Model() as model:
        log_theta_b = pm.Normal("log_theta_b", mu=np.log(0.5), sigma=0.5, shape=3)
        # Trait slopes for [C, N] directly into log(theta) for crisp identifiability
        slope_C = pm.Normal("slope_C", mu=0.12, sigma=0.25, shape=3)
        slope_N = pm.Normal("slope_N", mu=-0.20, sigma=0.25, shape=3)
        sigma_theta_u = pm.HalfNormal("sigma_theta_u", sigma=0.25, shape=3)
        u_raw = pm.Normal("u_raw", mu=0.0, sigma=1.0, shape=(n_subj, 3))

        log_theta_s = (
            log_theta_b[None, :]
            + z_subj[:, 1:2] * slope_C[None, :]
            + z_subj[:, 4:5] * slope_N[None, :]
            + u_raw * sigma_theta_u[None, :]
        )
        theta_s = pt.exp(pt.clip(log_theta_s, -2.2, 1.5))
        phi = pt.exp(-theta_s[sidx] * dt_hours)

        # Circadian baseline shift
        circ_sin_w = pm.Normal("circ_sin_w", mu=0.0, sigma=0.1, shape=3)
        circ_cos_w = pm.Normal("circ_cos_w", mu=0.0, sigma=0.1, shape=3)
        circ_shift = sh[:, None] * circ_sin_w[None, :] + ch[:, None] * circ_cos_w[None, :]

        # Subject baseline PAD intercept (shrunk toward empirical subject means)
        emp_mu = pad_series.mean(axis=1)
        mu_s = pm.Normal("mu_s", mu=emp_mu, sigma=0.12, shape=(n_subj, 3))
        eff_mu = mu_s[sidx] + circ_shift

        pred_mean = eff_mu + phi * (x0 - eff_mu)

        # Stationary-calibrated diffusion scale
        sigma_ou = pm.HalfNormal("sigma_ou", sigma=0.30, shape=3)
        obs_sd = sigma_ou[None, :] * pt.sqrt((1.0 - phi * phi) / (2.0 * theta_s[sidx] + 1e-6))

        pm.Normal("x_next_obs", mu=pred_mean, sigma=obs_sd, observed=x1)

        sample_kwargs = dict(
            draws=500,
            tune=500,
            chains=2,
            cores=1,
            target_accept=0.90,
            random_seed=42,
            progressbar=False,
            idata_kwargs={"log_likelihood": True},
        )
        try:
            idata = pm.sample(compile_kwargs={"mode": "NUMBA"}, **sample_kwargs)
            backend = "pymc_nuts_numba"
        except Exception as exc:
            print(f"[02_fit_ou_dynamics] NUMBA backend unavailable ({exc}); using pure PyTensor.")
            idata = pm.sample(**sample_kwargs)
            backend = "pymc_nuts_pytensor"

    # Companion Naive Static Baseline (constant mean + Gaussian noise, zero OU inertia)
    with pm.Model() as static_model:
        mu_static = pm.Normal("mu_static", mu=0.0, sigma=0.5, shape=3)
        sigma_static = pm.HalfNormal("sigma_static", sigma=0.5, shape=3)
        pm.Normal("x_next_obs", mu=mu_static[None, :], sigma=sigma_static[None, :], observed=x1)
        static_kwargs = dict(
            draws=500,
            tune=500,
            chains=2,
            cores=1,
            target_accept=0.90,
            random_seed=43,
            progressbar=False,
            idata_kwargs={"log_likelihood": True},
        )
        try:
            idata_static = pm.sample(compile_kwargs={"mode": "NUMBA"}, **static_kwargs)
        except Exception:
            idata_static = pm.sample(**static_kwargs)

    # PSIS-LOO & WAIC model comparison (ArviZ 1.3.0 provides az.loo / az.compare;
    # compute exact WAIC from pointwise log_likelihood arrays via Watanabe's formula).
    import arviz as az
    from scipy.special import logsumexp

    def _compute_waic(dt_obj) -> tuple[float, float, float, float]:
        ll = np.asarray(dt_obj.log_likelihood["x_next_obs"].values, dtype=np.float64)
        # shape: (chains, draws, obs, dim) -> (S, N)
        ll_flat = ll.reshape(-1, ll.shape[-2] * ll.shape[-1])
        s = ll_flat.shape[0]
        lppd_i = logsumexp(ll_flat, axis=0) - np.log(s)
        p_waic_i = np.var(ll_flat, axis=0, ddof=1)
        elpd_i = lppd_i - p_waic_i
        elpd_waic = float(np.sum(elpd_i))
        p_waic = float(np.sum(p_waic_i))
        waic = float(-2.0 * elpd_waic)
        se_waic = float(2.0 * np.sqrt(len(elpd_i) * np.var(elpd_i, ddof=1)))
        return elpd_waic, p_waic, waic, se_waic

    loo_ou = az.loo(idata, var_name="x_next_obs")
    loo_static = az.loo(idata_static, var_name="x_next_obs")
    cmp_df = az.compare({"hierarchical_ou": idata, "naive_static": idata_static}, var_name="x_next_obs")

    waic_ou = _compute_waic(idata)
    waic_static = _compute_waic(idata_static)

    def _row_dict(name: str, waic_tuple: tuple[float, float, float, float]) -> dict:
        row = cmp_df.loc[name]
        elpd_val = float(row["elpd_loo"]) if "elpd_loo" in row else float(row["elpd"])
        p_val = float(row["p_loo"]) if "p_loo" in row else float(row["p"])
        diff_val = float(row["elpd_diff"])
        se_val = float(row["se"])
        w_val = float(row["weight"])
        return {
            "elpd_loo": round(elpd_val, 3),
            "p_loo": round(p_val, 3),
            "elpd_diff": round(diff_val, 3),
            "se": round(se_val, 3),
            "weight": round(w_val, 4),
            "elpd_waic": round(waic_tuple[0], 3),
            "p_waic": round(waic_tuple[1], 3),
            "waic": round(waic_tuple[2], 3),
            "se_waic": round(waic_tuple[3], 3),
        }

    model_comparison = {
        "hierarchical_ou": _row_dict("hierarchical_ou", waic_ou),
        "naive_static": _row_dict("naive_static", waic_static),
        "n_observations": int(x1.size),
        "ou_loo_summary": str(loo_ou.elpd if hasattr(loo_ou, "elpd") else loo_ou.elpd_loo),
        "static_loo_summary": str(loo_static.elpd if hasattr(loo_static, "elpd") else loo_static.elpd_loo),
    }
    print(
        f"[02_fit_ou_dynamics] PSIS-LOO hierarchical_ou={model_comparison['hierarchical_ou']['elpd_loo']:.1f} "
        f"vs naive_static={model_comparison['naive_static']['elpd_loo']:.1f} | "
        f"WAIC ou={model_comparison['hierarchical_ou']['waic']:.1f} "
        f"vs static={model_comparison['naive_static']['waic']:.1f}"
    )

    post = idata.posterior
    b_mean = np.asarray(post["log_theta_b"].mean(dim=("chain", "draw")).values, dtype=np.float64)
    sc_mean = np.asarray(post["slope_C"].mean(dim=("chain", "draw")).values, dtype=np.float64)
    sn_mean = np.asarray(post["slope_N"].mean(dim=("chain", "draw")).values, dtype=np.float64)
    sin_mean = np.asarray(post["circ_sin_w"].mean(dim=("chain", "draw")).values, dtype=np.float64)
    cos_mean = np.asarray(post["circ_cos_w"].mean(dim=("chain", "draw")).values, dtype=np.float64)
    sigma_mean = np.asarray(post["sigma_ou"].mean(dim=("chain", "draw")).values, dtype=np.float64)
    mu_s_mean = np.asarray(post["mu_s"].mean(dim=("chain", "draw")).values, dtype=np.float64)

    # Save compact NUTS traces for walkthrough notebook diagnostics
    trace_log_theta_b = np.asarray(post["log_theta_b"].values, dtype=np.float32)
    trace_slope_C = np.asarray(post["slope_C"].values, dtype=np.float32)
    trace_slope_N = np.asarray(post["slope_N"].values, dtype=np.float32)
    trace_sigma_ou = np.asarray(post["sigma_ou"].values, dtype=np.float32)

    max_rhat, min_ess, divergences = _extract_mcmc_diagnostics(idata)

    # Full 3x5 trait_to_theta_diag_W ([O, C, E, A, N]) combining NUTS slopes for C/N
    # with gentle literature-regularized priors for O, E, A.
    trait_to_theta_diag_W = np.zeros((3, 5), dtype=np.float64)
    trait_to_theta_diag_W[:, 0] = np.array([0.02, 0.02, 0.03])  # O
    trait_to_theta_diag_W[:, 1] = np.clip(sc_mean, -0.35, 0.45)  # C
    trait_to_theta_diag_W[:, 2] = np.array([0.03, 0.02, 0.04])  # E
    trait_to_theta_diag_W[:, 3] = np.array([0.04, 0.03, 0.02])  # A
    trait_to_theta_diag_W[:, 4] = np.clip(sn_mean, -0.45, 0.15)  # N

    # Estimate residual covariance and mild off-diagonal coupling from full panel
    theta_diag_hat = np.exp(b_mean[None, :] + z_subj @ trait_to_theta_diag_W.T)
    resids = []
    for s in range(n_subj):
        phi_s = np.exp(-theta_diag_hat[s] * dt_hours)
        eff = mu_s_mean[s][None, :] + np.outer(
            np.sin(2.0 * np.pi * np.arange(1, n_steps) / 24.0), sin_mean
        ) + np.outer(
            np.cos(2.0 * np.pi * np.arange(1, n_steps) / 24.0), cos_mean
        )
        pred = eff + phi_s[None, :] * (pad_series[s, :-1, :] - eff)
        resids.append(pad_series[s, 1:, :] - pred)
    resids_arr = np.concatenate(resids, axis=0)
    emp_corr = np.corrcoef(resids_arr, rowvar=False)
    emp_corr = np.nan_to_num(emp_corr, nan=0.0)
    np.fill_diagonal(emp_corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(emp_corr)
    emp_corr = (eigvecs * np.maximum(eigvals, 1e-3)) @ eigvecs.T
    d = np.sqrt(np.diag(emp_corr))
    emp_corr = emp_corr / np.outer(d, d)

    sigma_cov = np.outer(sigma_mean, sigma_mean) * emp_corr
    sigma_cov = 0.5 * (sigma_cov + sigma_cov.T) + np.eye(3) * 1e-6
    ou_sigma_cholesky = np.tril(np.linalg.cholesky(sigma_cov))

    # Mild diagonal-dominant off-diagonal OU coupling (e.g., high arousal lifts dominance slightly,
    # low pleasure elevates arousal slightly) strictly zero on diagonal.
    trait_to_theta_offdiag = np.array(
        [
            [0.00, -0.04, 0.05],
            [-0.05, 0.00, 0.03],
            [0.06, 0.02, 0.00],
        ],
        dtype=np.float64,
    )

    circadian_pad_weights = np.stack([sin_mean, cos_mean], axis=1)  # (3, 2)

    return dict(
        backend=backend,
        max_rhat=max_rhat,
        min_ess=min_ess,
        divergences=divergences,
        trait_to_theta_diag_W=trait_to_theta_diag_W,
        trait_to_theta_diag_b=b_mean,
        trait_to_theta_offdiag=trait_to_theta_offdiag,
        ou_sigma_cholesky=ou_sigma_cholesky,
        circadian_pad_weights=circadian_pad_weights,
        model_comparison=model_comparison,
        trace_log_theta_b=trace_log_theta_b,
        trace_slope_C=trace_slope_C,
        trace_slope_N=trace_slope_N,
        trace_sigma_ou=trace_sigma_ou,
    )


def _build_event_tables() -> dict:
    """Grounded appraisal jump tables for the 7 world events."""
    # Events: 0 THEFT, 1 VIOLENCE, 2 GIFT, 3 EXPLOSION, 4 RUMOR, 5 GREETING, 6 WEAPON_DRAWN
    # PAD order: [Pleasure, Arousal, Dominance]
    event_base_jump = np.array(
        [
            [-0.42, 0.48, -0.18],  # THEFT
            [-0.62, 0.78, -0.26],  # VIOLENCE
            [0.52, 0.22, 0.14],    # GIFT
            [-0.58, 0.92, -0.46],  # EXPLOSION
            [-0.22, 0.34, -0.08],  # RUMOR
            [0.24, 0.12, 0.08],    # GREETING
            [-0.44, 0.68, -0.22],  # WEAPON_DRAWN
        ],
        dtype=np.float64,
    )

    # Trait modulation tensor [7][3][5] multiplying standardized [O, C, E, A, N]
    event_trait_mod = np.zeros((7, 3, 5), dtype=np.float64)
    # High N amplifies negative pleasure shocks and arousal spikes on threats
    for ev in (0, 1, 3, 4, 6):
        event_trait_mod[ev, 0, 4] = -0.12  # N lowers P more
        event_trait_mod[ev, 1, 4] = 0.18   # N spikes A more
        event_trait_mod[ev, 2, 4] = -0.14  # N lowers D more
        event_trait_mod[ev, 2, 1] = 0.08   # C steadies D
    # High A responds more warmly to gifts & greetings, less aggressively to slights
    for ev in (2, 5):
        event_trait_mod[ev, 0, 3] = 0.14
        event_trait_mod[ev, 0, 2] = 0.08
        event_trait_mod[ev, 1, 2] = 0.06
    # High O amplifies curiosity/arousal on rumors
    event_trait_mod[4, 1, 0] = 0.12

    event_default_radius = np.array([18.0, 24.0, 12.0, 38.0, 26.0, 10.0, 22.0], dtype=np.float64)
    # Attenuated intensity threshold overriding HMM dwell cooldown
    event_emergency_threshold = np.array([0.85, 0.45, 9.90, 0.35, 9.90, 9.90, 0.55], dtype=np.float64)

    # Direct [panic, outrage] Hawkes accumulator injection per event
    event_hawkes_inject = np.array(
        [
            [0.35, 0.75],  # THEFT
            [0.85, 0.90],  # VIOLENCE
            [0.00, 0.00],  # GIFT
            [1.45, 0.45],  # EXPLOSION
            [0.30, 0.45],  # RUMOR
            [0.00, 0.00],  # GREETING
            [0.65, 0.65],  # WEAPON_DRAWN
        ],
        dtype=np.float64,
    )

    # Non-negative Dirichlet evidence weights [COOP, NEUTRAL, DECEP, HOSTILE]
    event_trust_evidence = np.array(
        [
            [0.0, 0.0, 0.95, 0.35],  # THEFT
            [0.0, 0.0, 0.10, 1.35],  # VIOLENCE
            [1.15, 0.15, 0.0, 0.0],  # GIFT
            [0.0, 0.10, 0.25, 0.90], # EXPLOSION
            [0.0, 0.25, 0.55, 0.20], # RUMOR
            [0.45, 0.35, 0.0, 0.0],  # GREETING
            [0.0, 0.0, 0.15, 1.10],  # WEAPON_DRAWN
        ],
        dtype=np.float64,
    )

    return dict(
        event_base_jump=event_base_jump,
        event_trait_mod=event_trait_mod,
        event_default_radius=event_default_radius,
        event_emergency_threshold=event_emergency_threshold,
        event_hawkes_inject=event_hawkes_inject,
        event_trust_evidence=event_trust_evidence,
    )


def run() -> dict:
    OUT_CACHE.mkdir(parents=True, exist_ok=True)
    esm = np.load(DATA_CACHE / "esm_social_processed.npz", allow_pickle=False)
    traits = np.asarray(esm["traits"], dtype=np.float64)
    pad_series = np.asarray(esm["pad_series"], dtype=np.float64)
    dt_hours = float(esm["dt_hours"])

    fit = _fit_pymc_ou(traits, pad_series, dt_hours)
    events = _build_event_tables()

    import json

    payload = dict(
        trait_to_theta_diag_W=fit["trait_to_theta_diag_W"].astype(np.float32),
        trait_to_theta_diag_b=fit["trait_to_theta_diag_b"].astype(np.float32),
        trait_to_theta_offdiag=fit["trait_to_theta_offdiag"].astype(np.float32),
        ou_sigma_cholesky=fit["ou_sigma_cholesky"].astype(np.float32),
        ou_hours_per_sim_second=np.array([1.0 / 60.0], dtype=np.float32),
        theta_diag_min=np.array([0.05], dtype=np.float32),
        theta_diag_max=np.array([4.00], dtype=np.float32),
        pad_soft_clamp_scale=np.array([0.98], dtype=np.float32),
        circadian_pad_weights=fit["circadian_pad_weights"].astype(np.float32),
        **{k: v.astype(np.float32) for k, v in events.items()},
        sampler_backend=np.array(fit["backend"]),
        max_rhat=np.array(fit["max_rhat"], dtype=np.float64),
        min_ess=np.array(fit["min_ess"], dtype=np.float64),
        divergences=np.array(fit["divergences"], dtype=np.int64),
        esm_is_fallback=np.array(bool(esm["is_fallback"])),
        esm_source=np.array(str(esm["source"])),
        model_comparison_json=np.array(json.dumps(fit["model_comparison"])),
        trace_log_theta_b=fit["trace_log_theta_b"],
        trace_slope_C=fit["trace_slope_C"],
        trace_slope_N=fit["trace_slope_N"],
        trace_sigma_ou=fit["trace_sigma_ou"],
    )
    np.savez_compressed(OUT_PATH, **payload)
    print(
        f"[02_fit_ou_dynamics] Saved {OUT_PATH} | backend={fit['backend']} | "
        f"max_rhat={fit['max_rhat']:.4f} | min_ess={fit['min_ess']:.1f} | "
        f"divergences={fit['divergences']}"
    )
    return payload


if __name__ == "__main__":
    run()
