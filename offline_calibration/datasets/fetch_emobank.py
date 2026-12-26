"""JULIELab EmoBank VAD corpus loader.

Attempts to fetch the real EmoBank CSV from GitHub. Falls back transparently
to a literature-calibrated VAD distribution (Buechel & Hahn 2017) if offline.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_PATH = CACHE_DIR / "emobank_processed.npz"

EMOBANK_URL = "https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv"


def _try_download_real() -> tuple[np.ndarray, str] | None:
    headers = {"User-Agent": "psyche-pop-engine/1.0 (empirical calibration)"}
    try:
        resp = requests.get(EMOBANK_URL, headers=headers, timeout=20)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        df = pd.read_csv(io.StringIO(resp.text))
        for col in ("V", "A", "D"):
            if col not in df.columns:
                raise ValueError(f"Missing column {col} in EmoBank CSV")
        vad = df[["V", "A", "D"]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(vad) < 1000:
            raise ValueError(f"Too few EmoBank rows: {len(vad)}")
        # Map [1, 5] Likert ratings -> [-1, 1] PAD space
        pad = np.clip((vad.to_numpy(dtype=np.float64) - 3.0) / 2.0, -1.0, 1.0)
        return pad, f"julielab_emobank_real:{EMOBANK_URL}"
    except Exception as exc:
        print(f"[fetch_emobank] Download failed: {exc}")
        return None


def _generate_fallback(n_samples: int = 10_000, seed: int = 202602) -> tuple[np.ndarray, str]:
    """Literature-calibrated VAD norms reflecting Buechel & Hahn (2017) EmoBank stats."""
    rng = np.random.default_rng(seed)
    # Approximate EmoBank means/SDs mapped from [1,5] to [-1,1]:
    # V ~ 3.00 (SD 0.35), A ~ 3.04 (SD 0.25), D ~ 3.06 (SD 0.24)
    mean = np.array([0.00, 0.02, 0.03], dtype=np.float64)
    stds = np.array([0.175, 0.125, 0.120], dtype=np.float64)
    # Modest positive V-D correlation, slight negative V-A correlation in news/blog text
    corr = np.array(
        [
            [1.00, -0.10, 0.42],
            [-0.10, 1.00, 0.08],
            [0.42, 0.08, 1.00],
        ],
        dtype=np.float64,
    )
    cov = np.outer(stds, stds) * corr
    pad = rng.multivariate_normal(mean, cov, size=n_samples)
    pad = np.clip(pad, -1.0, 1.0)
    return pad, "literature_calibrated_fallback_buechel_hahn_2017"


def fetch_emobank(force: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and not force:
        data = np.load(OUT_PATH, allow_pickle=False)
        print(
            f"[fetch_emobank] Loaded cache: n={int(data['n_samples'])}, "
            f"fallback={bool(data['is_fallback'])}, source={str(data['source'])}"
        )
        return {k: data[k] for k in data.files}

    real = _try_download_real()
    if real is not None:
        pad, source = real
        is_fallback = False
    else:
        pad, source = _generate_fallback()
        is_fallback = True

    np.savez_compressed(
        OUT_PATH,
        pad=pad.astype(np.float32),
        is_fallback=np.array(is_fallback),
        source=np.array(source),
        n_samples=np.array(len(pad), dtype=np.int64),
    )
    print(f"[fetch_emobank] Saved {OUT_PATH}: n={len(pad)}, fallback={is_fallback}, source={source}")
    return {
        "pad": pad.astype(np.float32),
        "is_fallback": np.array(is_fallback),
        "source": np.array(source),
        "n_samples": np.array(len(pad), dtype=np.int64),
    }


if __name__ == "__main__":
    fetch_emobank()
