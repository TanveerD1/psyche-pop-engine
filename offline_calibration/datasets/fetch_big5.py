"""OpenPsychometrics IPIP-FFM Big Five dataset loader.

Attempts to fetch real OpenPsychometrics IPIP-FFM responses first (from
openpsychometrics.org or HuggingFace). If the host is unreachable, offline, or
rate-limited, falls back transparently to a literature-calibrated generator
based on van der Linden et al. (2010) Big Five intercorrelations.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_PATH = CACHE_DIR / "big5_processed.npz"

OPENPSYCH_URL = "https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip"
HF_API_URL = (
    "https://huggingface.co/datasets/Tetratics/"
    "2018-11-08-OpenPsychometrics-IPIP-FFM/resolve/main/data/data-final.csv"
)

MAX_ROWS = 50_000

# Canonical order: [O, C, E, A, N]
# OpenPsychometrics 50-item IPIP-FFM scoring key (1..5 Likert).
SCORING_KEY = {
    "OPN": {"pos": [1, 3, 5, 7, 8, 9, 10], "neg": [2, 4, 6]},
    "CSN": {"pos": [1, 3, 5, 7, 9, 10], "neg": [2, 4, 6, 8]},
    "EXT": {"pos": [1, 3, 5, 7, 9], "neg": [2, 4, 6, 8, 10]},
    "AGR": {"pos": [2, 4, 6, 8, 9, 10], "neg": [1, 3, 5, 7]},
    # OpenPsychometrics codes Emotional Stability as EST where high EST means
    # low Neuroticism; wait - standard IPIP-50 key: EST1,3,5,6,7,8,9,10 are
    # anxiety/stress items ("I get stressed out easily"), so summing +EST1,3,5..10
    # and -EST2,4 gives Neuroticism directly.
    "EST": {"pos": [1, 3, 5, 6, 7, 8, 9, 10], "neg": [2, 4]},
}

ITEM_COLS = [
    f"{prefix}{i}"
    for prefix in ("EXT", "EST", "AGR", "CSN", "OPN")
    for i in range(1, 11)
]


def _score_ipip_dataframe(df: pd.DataFrame) -> np.ndarray:
    """Scores a raw OpenPsychometrics IPIP-FFM dataframe into standardized [O, C, E, A, N]."""
    cols_upper = {c.upper(): c for c in df.columns}
    selected = []
    for col in ITEM_COLS:
        if col not in cols_upper:
            raise ValueError(f"Missing expected IPIP column: {col}")
        selected.append(cols_upper[col])

    raw = df[selected].apply(pd.to_numeric, errors="coerce")
    # Keep only valid 1..5 complete responses
    valid_mask = raw.notna().all(axis=1) & (raw >= 1).all(axis=1) & (raw <= 5).all(axis=1)
    raw = raw.loc[valid_mask]
    if len(raw) < 1000:
        raise ValueError(f"Too few complete IPIP-FFM rows: {len(raw)}")

    if "IPC" in cols_upper:
        ipc = pd.to_numeric(df.loc[valid_mask, cols_upper["IPC"]], errors="coerce")
        single_ip = ipc == 1
        if single_ip.sum() >= 5000:
            raw = raw.loc[single_ip]

    if len(raw) > MAX_ROWS:
        raw = raw.sample(n=MAX_ROWS, random_state=42)

    raw.columns = ITEM_COLS
    scored = np.zeros((len(raw), 5), dtype=np.float64)
    for dim_idx, prefix in enumerate(("OPN", "CSN", "EXT", "AGR", "EST")):
        key = SCORING_KEY[prefix]
        total = np.zeros(len(raw), dtype=np.float64)
        for i in key["pos"]:
            total += raw[f"{prefix}{i}"].to_numpy(dtype=np.float64)
        for i in key["neg"]:
            total += 6.0 - raw[f"{prefix}{i}"].to_numpy(dtype=np.float64)
        mean_score = total / 10.0
        scored[:, dim_idx] = (mean_score - mean_score.mean()) / (mean_score.std(ddof=0) + 1e-8)

    return scored


def _try_download_real() -> tuple[np.ndarray, str] | None:
    headers = {"User-Agent": "psyche-pop-engine/1.0 (empirical calibration)"}
    # Attempt 1: Official OpenPsychometrics zip (stream up to 50k rows cleanly)
    try:
        resp = requests.get(OPENPSYCH_URL, headers=headers, timeout=30, stream=True)
        if resp.status_code == 200:
            buf = io.BytesIO()
            max_bytes = 250 * 1024 * 1024
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                buf.write(chunk)
                if buf.tell() > max_bytes:
                    raise RuntimeError("Zip exceeded safety cap")
            buf.seek(0)
            with zipfile.ZipFile(buf) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".tsv"))]
                if not csv_names:
                    raise RuntimeError("No CSV/TSV inside OpenPsychometrics zip")
                target = sorted(csv_names, key=lambda n: zf.getinfo(n).file_size, reverse=True)[0]
                with zf.open(target) as fh:
                    sample_line = fh.readline().decode("utf-8", errors="replace")
                    sep = "\t" if sample_line.count("\t") > sample_line.count(",") else ","
                    fh.seek(0)
                    df = pd.read_csv(
                        fh,
                        sep=sep,
                        usecols=lambda c: c.upper() in ITEM_COLS or c.upper() == "IPC",
                        nrows=120_000,
                        low_memory=False,
                    )
            traits = _score_ipip_dataframe(df)
            return traits, f"openpsychometrics_ipip_ffm_real:{OPENPSYCH_URL}"
    except Exception as exc:
        print(f"[fetch_big5] OpenPsychometrics download failed: {exc}")

    # Attempt 2: HuggingFace mirror CSV (streamed line prefix)
    try:
        resp = requests.get(HF_API_URL, headers=headers, timeout=25, stream=True)
        if resp.status_code == 200:
            lines = []
            for idx, line in enumerate(resp.iter_lines(decode_unicode=True)):
                if line:
                    lines.append(line)
                if idx >= 60_000:
                    break
            text = "\n".join(lines)
            sep = "\t" if lines[0].count("\t") > lines[0].count(",") else ","
            df = pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)
            traits = _score_ipip_dataframe(df)
            return traits, f"huggingface_ipip_ffm_real:{HF_API_URL}"
    except Exception as exc:
        print(f"[fetch_big5] HuggingFace mirror download failed: {exc}")

    return None


def _generate_fallback(n_samples: int = 20_000, seed: int = 202601) -> tuple[np.ndarray, str]:
    """Literature-calibrated Big Five fallback (van der Linden et al., 2010)."""
    rng = np.random.default_rng(seed)
    # Canonical order: [O, C, E, A, N]
    # Meta-analytic correlation matrix (van der Linden et al., 2010, J. Res. Personality)
    corr = np.array(
        [
            [1.00, 0.20, 0.43, 0.21, -0.17],
            [0.20, 1.00, 0.29, 0.43, -0.43],
            [0.43, 0.29, 1.00, 0.26, -0.36],
            [0.21, 0.43, 0.26, 1.00, -0.36],
            [-0.17, -0.43, -0.36, -0.36, 1.00],
        ],
        dtype=np.float64,
    )
    # Ensure exact positive definiteness
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    corr = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)

    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_samples, 5)) @ chol.T

    # Apply mild realistic skew reflecting online IPIP-FFM ceiling effects
    # (negative skew on O, A, C; near-symmetric E; mild positive skew on N).
    skew_params = np.array([-0.22, -0.14, 0.04, -0.28, 0.12])
    out = np.empty_like(z)
    for j in range(5):
        s = skew_params[j]
        warped = z[:, j] + 0.12 * s * (z[:, j] ** 2 - 1.0)
        out[:, j] = (warped - warped.mean()) / (warped.std(ddof=0) + 1e-8)

    return out, "literature_calibrated_fallback_vanderlinden2010"


def fetch_big5(force: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and not force:
        data = np.load(OUT_PATH, allow_pickle=False)
        print(
            f"[fetch_big5] Loaded cache: n={int(data['n_samples'])}, "
            f"fallback={bool(data['is_fallback'])}, source={str(data['source'])}"
        )
        return {k: data[k] for k in data.files}

    real = _try_download_real()
    if real is not None:
        traits, source = real
        is_fallback = False
    else:
        traits, source = _generate_fallback()
        is_fallback = True

    np.savez_compressed(
        OUT_PATH,
        traits=traits.astype(np.float32),
        is_fallback=np.array(is_fallback),
        source=np.array(source),
        n_samples=np.array(len(traits), dtype=np.int64),
    )
    print(f"[fetch_big5] Saved {OUT_PATH}: n={len(traits)}, fallback={is_fallback}, source={source}")
    return {
        "traits": traits.astype(np.float32),
        "is_fallback": np.array(is_fallback),
        "source": np.array(source),
        "n_samples": np.array(len(traits), dtype=np.int64),
    }


if __name__ == "__main__":
    fetch_big5()
