"""Phase 4 (Step 4.2-4.3): Degradation grid, Whisper-timestamp realistic segmentation, and stats."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import soundfile as sf

from src.acoustic.a1_xlsr_probe import read_audio_16k
from src.degrade.corrupt import apply_amr_nb, apply_telephone_band, mix_at_snr
from src.eval.metrics import compute_lid_metrics
from src.eval.stats import cluster_bootstrap_ci, holm_bonferroni


def build_degraded_audio(
    clean_wav: np.ndarray,
    condition: str,
    noise_files: list[Path],
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Apply named degradation condition and return (degraded_wav, noise_file_used)."""
    if condition == "clean":
        return clean_wav, ""
    if condition == "tel_8k":
        return apply_telephone_band(clean_wav, sr=16000), ""
    if condition == "amr_nb_12k2":
        return apply_amr_nb(clean_wav, sr=16000, bitrate="12.2k"), ""
    if condition.startswith("snr_"):
        if not noise_files:
            raise RuntimeError("No MUSAN noise files found for SNR mixing.")
        snr_db = float(condition.split("_")[1])
        nf = noise_files[int(rng.integers(0, len(noise_files)))]
        noise, sr = sf.read(nf, dtype="float32")
        if noise.ndim > 1:
            noise = noise.mean(axis=1)
        return mix_at_snr(clean_wav, noise, snr_db=snr_db, rng=rng), str(nf)
    raise ValueError(f"Unknown condition: {condition}")


def available_conditions(musan_dir: Path | None) -> list[str]:
    """Return core conditions supported by local environment (MUSAN & ffmpeg)."""
    conds = ["clean", "tel_8k"]
    if musan_dir and musan_dir.exists() and any(musan_dir.rglob("*.wav")):
        conds.extend(["snr_20", "snr_10", "snr_5"])
    if shutil.which("ffmpeg") is not None:
        conds.append("amr_nb_12k2")
    return conds


def evaluate_oracle_vs_realistic(
    y_true: list[str],
    clusters: list[str],
    pred_oracle: list[str],
    pred_realistic: list[str],
) -> dict[str, Any]:
    """Compare Oracle (MMS_FA) vs Realistic (Whisper-timestamp) acoustic segmentation with bootstrap."""
    m_or = compute_lid_metrics(y_true, pred_oracle)
    m_re = compute_lid_metrics(y_true, pred_realistic)
    acc_or = [float(t == p) for t, p in zip(y_true, pred_oracle) if t in ("HI", "EN")]
    acc_re = [float(t == p) for t, p in zip(y_true, pred_realistic) if t in ("HI", "EN")]
    cl_f = [c for t, c in zip(y_true, clusters) if t in ("HI", "EN")]
    ci = cluster_bootstrap_ci(cl_f, acc_or, acc_re, n_boot=1000, seed=42)
    return {
        "oracle_segmentation": m_or,
        "realistic_segmentation": m_re,
        "paired_acc_diff_bootstrap": ci,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check available degradation conditions and run stats.")
    parser.add_argument("--musan-dir", type=Path, default=Path("data/raw/musan/noise"))
    parser.add_argument("--out-json", type=Path, default=Path("results/phase4/conditions_check.json"))
    args = parser.parse_args()

    conds = available_conditions(args.musan_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "available_conditions": conds,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "musan_noise_available": args.musan_dir.exists(),
    }
    args.out_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
