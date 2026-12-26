"""Generates psyche-pop-engine/notebooks/empirical_walkthrough.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB_PATH = Path(__file__).resolve().parent / "empirical_walkthrough.ipynb"


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}

    cells = [
        nbf.v4.new_markdown_cell(
            """# `psyche-pop-engine` Empirical Walkthrough (v1.1)

This notebook walks through the empirical calibration artifacts and live C99 runtime behavior:

1. Empirical Big Five (`n=50,000`) correlation heatmap vs. C99 Cholesky/Copula sampling.
2. PyMC NUTS trace plots and rank histograms (`max_rhat`, `min_ess`, divergences).
3. `PSIS-LOO` and `WAIC` model comparison: Hierarchical OU vs. Naive Static baseline.
4. Posterior Predictive Checks (PAD ACF at 1h, 4h, 24h) and IO-HMM holdout log-likelihood.
5. Live C99 runtime demo via `psyche_py`: 500-NPC town square robbery showing Hawkes contagion, faction gossip spread, and Thompson sampling diversity."""
        ),
        nbf.v4.new_code_cell(
            """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path.cwd()
if not (REPO_ROOT / "artifacts").exists():
    REPO_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from psyche_py import Archetype, BehaviorState, EventType, ParamPack, PsycheWorld, TrustChannel

report = json.loads((REPO_ROOT / "artifacts" / "calibration_report.json").read_text(encoding="utf-8"))
big5 = np.load(REPO_ROOT / "offline_calibration" / "datasets" / "cache" / "big5_processed.npz", allow_pickle=False)
s2 = np.load(REPO_ROOT / "offline_calibration" / "cache" / "step02_ou.npz", allow_pickle=False)
s5 = np.load(REPO_ROOT / "offline_calibration" / "cache" / "step05_ppc.npz", allow_pickle=False)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})
print("Pack:", report["pack_file"], "| bytes:", report["total_bytes"], "| CRC32:", report["payload_crc32"])
print("Big Five source:", report["datasets"]["big5"]["source"], "| n =", report["datasets"]["big5"]["n_samples"])
print("EmoBank source:", report["datasets"]["emobank"]["source"], "| n =", report["datasets"]["emobank"]["n_samples"])"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Empirical Big Five Correlation vs. C99 Runtime Sampling

The runtime spawns NPCs from the Ledoit-Wolf Cholesky factor and 256-knot Gaussian Copula marginal table fitted on 50,000 real OpenPsychometrics IPIP-FFM responses. The side-by-side heatmaps verify that generated NPCs preserve empirical trait correlations."""
        ),
        nbf.v4.new_code_cell(
            """trait_labels = ["O", "C", "E", "A", "N"]
emp_corr = np.corrcoef(big5["traits"], rowvar=False)

with ParamPack.from_file(REPO_ROOT / "artifacts" / "default_human_prior.bin") as pack:
    with PsycheWorld(5000, pack, seed=42) as w:
        w.spawn_population(5000, Archetype.CIVILIAN, 100.0, 100.0)
        sim_corr = np.corrcoef(w.traits, rowvar=False)

max_abs_err = float(np.max(np.abs(emp_corr - sim_corr)))
print(f"Max absolute correlation error (n=5,000 C99 NPCs vs n=50,000 empirical): {max_abs_err:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, mat, title in zip(axes, [emp_corr, sim_corr], ["Empirical IPIP-FFM (n=50,000)", "C99 Runtime Sample (n=5,000)"]):
    im = ax.imshow(mat, vmin=-0.6, vmax=1.0, cmap="coolwarm")
    ax.set_xticks(range(5), trait_labels)
    ax.set_yticks(range(5), trait_labels)
    ax.set_title(title)
    for r in range(5):
        for c in range(5):
            ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=8.5, color="black")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. PyMC NUTS Trace Plots and Rank Histograms

Hierarchical OU parameters were sampled with PyMC NUTS (2 chains, 500 tune + 500 draw iterations each). Well-mixed chains overlap across iterations and produce roughly flat rank histograms."""
        ),
        nbf.v4.new_code_cell(
            """ou = report["bayesian_ou"]
print(f"Backend: {ou['sampler_backend']} | max_rhat={ou['max_rhat']:.5f} | min_ess={ou['min_ess']:.1f} | divergences={ou['divergences']}")

traces = {
    "log_theta_b[P]": s2["trace_log_theta_b"][:, :, 0],
    "slope_N[P]": s2["trace_slope_N"][:, :, 0],
    "slope_C[P]": s2["trace_slope_C"][:, :, 0],
    "sigma_ou[P]": s2["trace_sigma_ou"][:, :, 0],
}

fig, axes = plt.subplots(len(traces), 2, figsize=(11, 8.2))
for row, (name, arr) in enumerate(traces.items()):
    ax_t, ax_r = axes[row]
    for ch in range(arr.shape[0]):
        ax_t.plot(arr[ch], alpha=0.8, lw=0.9, label=f"Chain {ch}")
    ax_t.set_title(f"Trace: {name}")
    ax_t.set_ylabel("Value")
    if row == 0:
        ax_t.legend(loc="upper right", fontsize=8)

    # Pooled rank histogram (normalized to [0, 1])
    flat = arr.reshape(-1)
    ranks = np.argsort(np.argsort(flat)) / float(len(flat))
    n_draws = arr.shape[1]
    for ch in range(arr.shape[0]):
        r_ch = ranks[ch * n_draws : (ch + 1) * n_draws]
        ax_r.hist(r_ch, bins=16, range=(0, 1), histtype="step", lw=1.6, label=f"Chain {ch}")
    ax_r.set_title(f"Rank Histogram: {name}")
    ax_r.set_ylabel("Count")
axes[-1, 0].set_xlabel("Draw")
axes[-1, 1].set_xlabel("Normalized Rank")
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. PSIS-LOO & WAIC Model Comparison

Compare the **Hierarchical Bayesian OU** model against a **Naive Static Baseline** (constant mean + Gaussian noise, no emotional inertia) on the exact same longitudinal ESM panel."""
        ),
        nbf.v4.new_code_cell(
            """mc = report["model_comparison"]
names = ["hierarchical_ou", "naive_static"]
print(f"{'Model':<18} {'ELPD_LOO':>10} {'p_LOO':>8} {'ELPD_diff':>10} {'SE':>8} {'Weight':>8} {'WAIC':>10}")
print("-" * 78)
for name in names:
    r = mc[name]
    print(f"{name:<18} {r['elpd_loo']:>10.2f} {r['p_loo']:>8.2f} {r['elpd_diff']:>10.2f} {r['se']:>8.2f} {r['weight']:>8.3f} {r['waic']:>10.2f}")

fig, ax = plt.subplots(figsize=(7.2, 3.4))
y_pos = np.arange(len(names))
elpds = [mc[n]["elpd_loo"] for n in names]
ses = [mc[n]["se"] for n in names]
colors = ["#2563eb", "#94a3b8"]
ax.barh(y_pos, elpds, xerr=ses, color=colors, height=0.5, capsize=5)
ax.set_yticks(y_pos, ["Hierarchical OU", "Naive Static Baseline"])
ax.set_xlabel("PSIS-LOO ELPD (higher is better)")
ax.set_title(f"Out-of-Sample Predictive Accuracy (n={mc['n_observations']} observations)")
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 4. Posterior Predictive Checks (PPC) & IO-HMM Holdout

Check whether simulated 7-day PAD trajectories match published ESM autocorrelation targets at 1 h, 4 h, and 24 h lags, and compare the 5-state IO-HMM holdout log-likelihood against a static Markov transition matrix."""
        ),
        nbf.v4.new_code_cell(
            """lags = s5["lags_hours"]
targets = s5["acf_targets"]
sim = s5["acf_simulated"]
dims = ["Pleasure", "Arousal", "Dominance"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
ax = axes[0]
for ch, dname in enumerate(dims):
    ax.plot(lags, targets[ch], "o--", label=f"{dname} target")
    ax.plot(lags, sim[ch], "s-", label=f"{dname} simulated")
ax.set_xticks(lags, [f"{int(l)}h" for l in lags])
ax.set_ylabel("Autocorrelation")
ax.set_title(f"7-Day PAD ACF PPC (RMSE = {float(s5['acf_rmse']):.4f})")
ax.legend(fontsize=7.5, ncol=2)

hmm = report["io_hmm"]
ax2 = axes[1]
bars = ax2.bar(
    ["Static Markov", "IO-HMM (v1.1)"],
    [hmm["static_markov_log_likelihood"], hmm["holdout_log_likelihood"]],
    color=["#94a3b8", "#10b981"],
    width=0.52,
)
ax2.set_ylabel("Mean Holdout Log-Likelihood (higher is better)")
ax2.set_title("Behavioral Regime Holdout Fit")
for bar in bars:
    val = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 5. Live C99 Kernel Demo: Robbery, Hawkes Contagion, Gossip & Thompson Sampling

Run a 500-NPC town square directly through the compiled C99 shared library (`psyche_py`):
- Measure the Hawkes panic/outrage wave after a robbery at `(50, 50)` and confirm subcritical decay.
- Compare un-witnessed listener guards near the scene with `gossip=True` vs. `gossip=False`.
- Inspect behavioral state diversity across seeds with Thompson sampling enabled vs. disabled."""
        ),
        nbf.v4.new_code_cell(
            """with ParamPack.from_file(REPO_ROOT / "artifacts" / "default_human_prior.bin") as pack:
    # A) 500-NPC town square Hawkes contagion wave
    with PsycheWorld(500, pack, seed=42) as w:
        w.spawn_population(300, Archetype.CIVILIAN, 100.0, 100.0)
        w.spawn_population(100, Archetype.GUARD, 100.0, 100.0)
        w.spawn_population(100, Archetype.MERCHANT, 100.0, 100.0)
        times, mean_panic, mean_outrage, flee_share = [], [], [], []
        for t in range(180):
            if t == 15:
                w.inject_event(EventType.THEFT, 50.0, 50.0, 22.0, 1.8)
            w.step(0.2, 14.0)
            st = w.stats
            times.append(t * 0.2)
            mean_panic.append(st.mean_hawkes_panic)
            mean_outrage.append(st.mean_hawkes_outrage)
            flee_share.append(st.state_counts[BehaviorState.FLEE_DEFENSIVE] / 500.0)

    # B) Gossip propagation to nearby un-witnessed guards
    def run_gossip(enabled: bool):
        with PsycheWorld(100, pack, seed=123) as wg:
            wg.set_gossip_enabled(enabled)
            wg.spawn_population(50, Archetype.GUARD, 100.0, 100.0)
            wg.spawn_population(50, Archetype.CIVILIAN, 100.0, 100.0)
            px, py = wg.positions
            px[:15], py[:15] = 20.0, 20.0   # witnesses
            px[15:35], py[15:35] = 29.0, 20.0 # un-witnessed guard listeners
            px[50:70], py[50:70] = 29.0, 20.0 # un-witnessed civilian listeners
            base = wg.trust.copy()
            for _ in range(4):
                wg.inject_event(EventType.VIOLENCE, 20.0, 20.0, 2.0, 2.0)
                wg.step(1.0, 12.0)
            for _ in range(6):
                wg.step(1.0, 12.0)
            post = wg.trust.copy()
            g_delta = float((post[15:35, TrustChannel.HOSTILE] - base[15:35, TrustChannel.HOSTILE]).mean())
            c_delta = float((post[50:70, TrustChannel.HOSTILE] - base[50:70, TrustChannel.HOSTILE]).mean())
            return g_delta, c_delta

    g_on = run_gossip(True)
    g_off = run_gossip(False)
    print(f"Hostile belief delta (un-witnessed guards / civilians) | gossip=ON: {g_on[0]:.3f} / {g_on[1]:.3f} | gossip=OFF: {g_off[0]:.3f} / {g_off[1]:.3f}")

    # C) Thompson sampling state diversity across seeds
    ts_counts = np.zeros(5, dtype=np.float64)
    det_counts = np.zeros(5, dtype=np.float64)
    for sd in range(1, 21):
        for flag, bucket in [(True, ts_counts), (False, det_counts)]:
            with PsycheWorld(100, pack, seed=sd) as wt:
                wt.set_thompson_sampling(flag)
                wt.spawn_population(100, Archetype.CIVILIAN, 80.0, 80.0)
                for _ in range(10):
                    wt.step(1.0, 14.0)
                bucket += np.array(wt.stats.state_counts)
    ts_probs = ts_counts / ts_counts.sum()
    det_probs = det_counts / det_counts.sum()
    print("State distribution (Thompson=ON):", np.round(ts_probs, 3))
    print("State distribution (Thompson=OFF):", np.round(det_probs, 3))

fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
axes[0].plot(times, mean_panic, label="Mean panic R", color="#ef4444")
axes[0].plot(times, mean_outrage, label="Mean outrage R", color="#f59e0b")
axes[0].axvline(3.0, color="#0f172a", ls=":", label="Robbery")
axes[0].set_xlabel("Simulated seconds")
axes[0].set_ylabel("Mean Hawkes intensity")
axes[0].set_title("500-NPC Hawkes Contagion Wave")
axes[0].legend(fontsize=8)

labels = ["Guard listeners", "Civilian listeners"]
x = np.arange(2)
axes[1].bar(x - 0.18, g_off, width=0.35, label="Gossip OFF", color="#94a3b8")
axes[1].bar(x + 0.18, g_on, width=0.35, label="Gossip ON", color="#2563eb")
axes[1].set_xticks(x, labels)
axes[1].set_ylabel("Mean hostile alpha delta")
axes[1].set_title("Faction Gossip Propagation")
axes[1].legend(fontsize=8)

st_names = ["Idle", "Alert", "Flee", "Hostile", "Social"]
xs = np.arange(5)
axes[2].bar(xs - 0.18, det_probs, width=0.35, label="Deterministic", color="#94a3b8")
axes[2].bar(xs + 0.18, ts_probs, width=0.35, label="Thompson Sampling", color="#10b981")
axes[2].set_xticks(xs, st_names)
axes[2].set_ylabel("Fraction of NPCs")
axes[2].set_title("Uncertain-Belief State Distribution")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()"""
        ),
    ]

    nb.cells = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
