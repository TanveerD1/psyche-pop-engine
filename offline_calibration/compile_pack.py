"""Compile calibrated parameters into artifacts/default_human_prior.bin and
artifacts/calibration_report.json following schema/param_pack_v1.md byte-for-byte.
"""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "offline_calibration" / "cache"
ARTIFACTS = ROOT / "artifacts"
BIN_PATH = ARTIFACTS / "default_human_prior.bin"
REPORT_PATH = ARTIFACTS / "calibration_report.json"

HEADER_FMT = "<4sHHIIIIIIfIQ16s"
SEC_HDR_FMT = "<II"
SEC1_FMT = "<1427f"
SEC2_FMT = "<201f"
SEC3_FMT = "<131f"
SEC4_FMT = "<30f"

EXPECTED_TOTAL = 7252
EXPECTED_PAYLOAD = 7188
DIMS_SIG_1 = 0x07050305
DIMS_SIG_2 = 0x00020404
HAWKES_CAP = 0.85


def _flatten_f32(*arrays: np.ndarray) -> np.ndarray:
    parts = [np.asarray(a, dtype="<f4").ravel(order="C") for a in arrays]
    out = np.concatenate(parts)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite float detected while packing binary artifact.")
    return out


def compile_pack() -> tuple[Path, Path]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    s1 = np.load(CACHE / "step01_traits.npz", allow_pickle=False)
    s2 = np.load(CACHE / "step02_ou.npz", allow_pickle=False)
    s3 = np.load(CACHE / "step03_hmm.npz", allow_pickle=False)
    s4 = np.load(CACHE / "step04_hawkes_trust.npz", allow_pickle=False)
    s5 = np.load(CACHE / "step05_ppc.npz", allow_pickle=False)

    sec1_vals = _flatten_f32(
        s1["pop_trait_mean"],
        s1["pop_trait_cholesky"],
        s1["copula_icdf_table"],
        s1["archetype_trait_shift"],
        s1["trait_to_base_pad_W"],
        s1["trait_to_base_pad_b"],
        s2["trait_to_theta_diag_W"],
        s2["trait_to_theta_diag_b"],
        s2["trait_to_theta_offdiag"],
        s1["trait_to_contagion_W"],
        s1["trait_to_contagion_b"],
        s1["trait_to_trust_lr_W"],
        s1["trait_to_trust_lr_b"],
        s1["trait_to_trust_prior_W"],
        s1["trait_to_trust_prior_b"],
        s1["archetype_trust_prior_shift"],
    )
    assert sec1_vals.size == 1427, f"Section 1 float count mismatch: {sec1_vals.size}"

    sec2_vals = _flatten_f32(
        s2["ou_sigma_cholesky"],
        s2["ou_hours_per_sim_second"],
        s2["theta_diag_min"],
        s2["theta_diag_max"],
        s2["pad_soft_clamp_scale"],
        s2["circadian_pad_weights"],
        s2["event_base_jump"],
        s2["event_trait_mod"],
        s2["event_default_radius"],
        s2["event_emergency_threshold"],
        s2["event_hawkes_inject"],
        s2["event_trust_evidence"],
    )
    assert sec2_vals.size == 201, f"Section 2 float count mismatch: {sec2_vals.size}"

    sec3_vals = _flatten_f32(
        s3["hmm_transition_bias"],
        s3["hmm_pad_weights"],
        s3["hmm_circadian_weights"],
        s3["hmm_hawkes_weights"],
        s3["hmm_trust_weights"],
        s3["hmm_trait_weights"],
        s3["hmm_archetype_bias"],
        s3["hmm_min_dwell_seconds"],
        s3["hmm_temperature"],
    )
    assert sec3_vals.size == 131, f"Section 3 float count mismatch: {sec3_vals.size}"

    sec4_vals = _flatten_f32(
        s4["hawkes_decay_beta"],
        s4["hawkes_alpha_exc"],
        s4["hawkes_radius"],
        s4["hawkes_max_intensity"],
        s4["hawkes_state_emission"],
        s4["hawkes_pad_feedback"],
        s4["hawkes_spectral_radius_cap"],
        s4["hawkes_ref_neighbor_density"],
        s4["memory_decay_rate"],
        s4["memory_arousal_retention"],
        s4["peak_arousal_decay_rate"],
        s4["reserved_0"],
    )
    assert sec4_vals.size == 30, f"Section 4 float count mismatch: {sec4_vals.size}"

    # Structural validations before writing
    chol_pop = np.asarray(s1["pop_trait_cholesky"], dtype=np.float32)
    chol_sig = np.asarray(s2["ou_sigma_cholesky"], dtype=np.float32)
    assert np.all(np.diag(chol_pop) > 0) and np.all(np.triu(chol_pop, 1) == 0)
    assert np.all(np.diag(chol_sig) > 0) and np.all(np.triu(chol_sig, 1) == 0)
    assert np.all(np.diag(np.asarray(s2["trait_to_theta_offdiag"])) == 0)
    assert np.all(np.asarray(s2["event_default_radius"]) > 0)
    assert np.all(np.asarray(s2["event_trust_evidence"]) >= 0)
    assert np.all(np.asarray(s3["hmm_min_dwell_seconds"]) >= 0)
    assert float(s3["hmm_temperature"][0]) > 0.05
    assert np.all(np.asarray(s4["hawkes_decay_beta"]) > 0)
    assert np.all(np.asarray(s4["hawkes_alpha_exc"]) >= 0)
    assert float(s4["reserved_0"][0]) == 0.0

    rho = float(s4["hawkes_spectral_radius"])
    if not (math.isfinite(rho) and 0.0 <= rho < HAWKES_CAP):
        raise ValueError(f"Hawkes spectral radius {rho} violates < {HAWKES_CAP} stability gate.")

    # Build payload bytes
    payload = b"".join(
        [
            struct.pack(SEC_HDR_FMT, 1, 5708),
            struct.pack(SEC1_FMT, *sec1_vals.tolist()),
            struct.pack(SEC_HDR_FMT, 2, 804),
            struct.pack(SEC2_FMT, *sec2_vals.tolist()),
            struct.pack(SEC_HDR_FMT, 3, 524),
            struct.pack(SEC3_FMT, *sec3_vals.tolist()),
            struct.pack(SEC_HDR_FMT, 4, 120),
            struct.pack(SEC4_FMT, *sec4_vals.tolist()),
        ]
    )
    assert len(payload) == EXPECTED_PAYLOAD, f"Payload size {len(payload)} != {EXPECTED_PAYLOAD}"

    crc = zlib.crc32(payload) & 0xFFFFFFFF

    flags = 0
    if bool(s1["big5_is_fallback"]):
        flags |= 1 << 0
    if bool(s1["emobank_is_fallback"]):
        flags |= 1 << 1
    if bool(s2["esm_is_fallback"]):
        flags |= 1 << 2

    pack_name = b"human_prior_v1".ljust(16, b"\x00")
    ts_utc = int(time.time())
    header = struct.pack(
        HEADER_FMT,
        b"PSYC",
        1,
        0,
        64,
        len(payload),
        crc,
        flags,
        4,
        DIMS_SIG_1,
        rho,
        DIMS_SIG_2,
        ts_utc,
        pack_name,
    )
    assert len(header) == 64

    blob = header + payload
    assert len(blob) == EXPECTED_TOTAL, f"Total size {len(blob)} != {EXPECTED_TOTAL}"
    BIN_PATH.write_bytes(blob)

    lags = [int(x) for x in s5["lags_hours"].tolist()]
    targets = np.asarray(s5["acf_targets"], dtype=np.float64)
    simulated = np.asarray(s5["acf_simulated"], dtype=np.float64)
    pad_names = ["pleasure", "arousal", "dominance"]
    acf_table = {}
    for ch, pname in enumerate(pad_names):
        acf_table[pname] = {
            f"lag_{lag}h": {
                "target": round(float(targets[ch, k]), 4),
                "simulated": round(float(simulated[ch, k]), 4),
            }
            for k, lag in enumerate(lags)
        }

    report = {
        "pack_file": str(BIN_PATH.name),
        "total_bytes": len(blob),
        "payload_bytes": len(payload),
        "payload_crc32": f"0x{crc:08X}",
        "flags": flags,
        "build_timestamp_utc": ts_utc,
        "datasets": {
            "big5": {
                "source": str(s1["big5_source"]),
                "is_fallback": bool(s1["big5_is_fallback"]),
                "n_samples": int(s1["big5_n"]),
                "ledoit_wolf_shrinkage": round(float(s1["lw_shrinkage"]), 6),
            },
            "emobank": {
                "source": str(s1["emobank_source"]),
                "is_fallback": bool(s1["emobank_is_fallback"]),
                "n_samples": int(s1["emobank_n"]),
            },
            "esm_social": {
                "source": str(s2["esm_source"]),
                "is_fallback": bool(s2["esm_is_fallback"]),
                "note": "Longitudinal ESM panel & iterated Trust Game anchored to Kuppens et al. (2010), Oravecz et al. (2011), and Berg et al. (1995).",
            },
        },
        "bayesian_ou": {
            "sampler_backend": str(s2["sampler_backend"]),
            "max_rhat": round(float(s2["max_rhat"]), 5),
            "min_ess": round(float(s2["min_ess"]), 1),
            "divergences": int(s2["divergences"]),
            "converged_rhat_lt_1_05": bool(float(s2["max_rhat"]) < 1.05),
        },
        "io_hmm": {
            "holdout_log_likelihood": round(float(s3["io_hmm_holdout_ll"]), 4),
            "static_markov_log_likelihood": round(float(s3["static_markov_holdout_ll"]), 4),
            "min_diagonal_hysteresis": round(float(np.diag(s3["hmm_transition_bias"]).min()), 4),
        },
        "hawkes_contagion": {
            "spectral_radius": round(rho, 5),
            "spectral_radius_cap": HAWKES_CAP,
            "subcritical_gate_passed": bool(0.0 <= rho < HAWKES_CAP),
            "decay_beta": [round(float(x), 4) for x in s4["hawkes_decay_beta"].tolist()],
            "ref_neighbor_density": round(float(s4["hawkes_ref_neighbor_density"][0]), 3),
        },
        "ppc_validation": {
            "acf_rmse": round(float(s5["acf_rmse"]), 4),
            "acf_by_dimension": acf_table,
            "hawkes_peak_sum": round(float(s5["hawkes_peak_sum"]), 4),
            "hawkes_final_sum_30s": round(float(s5["hawkes_final_sum_30s"]), 4),
            "hawkes_subsided": bool(s5["hawkes_subsided"]),
        },
        "model_comparison": json.loads(str(s2["model_comparison_json"]))
        if "model_comparison_json" in s2.files
        else {},
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[compile_pack] Wrote {BIN_PATH} ({len(blob)} bytes, CRC32=0x{crc:08X}, "
        f"rho={rho:.4f}, flags={flags}) and {REPORT_PATH}"
    )
    return BIN_PATH, REPORT_PATH


if __name__ == "__main__":
    compile_pack()
