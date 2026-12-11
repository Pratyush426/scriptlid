"""Phase 4 (Step 4.1): Audio degradations (SNR, telephone band, AMR-NB) + codec delay compensation (F9)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt


def estimate_speech_rms(wav: np.ndarray, frame_len: int = 400, top_pct: float = 70.0) -> float:
    """Estimate RMS over speech-active frames (top energy frames above silence)."""
    if len(wav) < frame_len:
        return float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    n_frames = len(wav) // frame_len
    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    thresh = np.percentile(frame_rms, 100.0 - top_pct)
    active = frame_rms[frame_rms >= thresh]
    return float(np.sqrt(np.mean(active ** 2) + 1e-12))


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix noise into clean speech at target SNR (dB) computed over speech-active regions."""
    if len(noise) < len(clean):
        reps = int(np.ceil(len(clean) / max(1, len(noise))))
        noise = np.tile(noise, reps)
    max_start = len(noise) - len(clean)
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    noise_seg = noise[start : start + len(clean)].astype(np.float32)

    s_rms = estimate_speech_rms(clean)
    n_rms = float(np.sqrt(np.mean(noise_seg ** 2) + 1e-12))
    target_n_rms = s_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_seg * (target_n_rms / n_rms)
    mixed = clean.astype(np.float32) + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed


def apply_telephone_band(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Apply 300-3400 Hz bandpass at 8 kHz and resample back to 16 kHz."""
    wav_8k = resample_poly(wav, 1, 2).astype(np.float32)
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=8000, output="sos")
    filt_8k = sosfiltfilt(sos, wav_8k).astype(np.float32)
    out_16k = resample_poly(filt_8k, 2, 1).astype(np.float32)
    if len(out_16k) > len(wav):
        out_16k = out_16k[: len(wav)]
    elif len(out_16k) < len(wav):
        out_16k = np.pad(out_16k, (0, len(wav) - len(out_16k)))
    return out_16k


def compensate_codec_delay(ref: np.ndarray, degraded: np.ndarray, max_lag_samples: int = 1600) -> tuple[np.ndarray, int]:
    """Estimate lag via cross-correlation and shift degraded signal to align with ref (F9)."""
    n = min(len(ref), len(degraded))
    r = ref[:n] - np.mean(ref[:n])
    d = degraded[:n] - np.mean(degraded[:n])
    corr = correlate(d, r, mode="full")
    lags = np.arange(-(n - 1), n)
    mask = np.abs(lags) <= max_lag_samples
    best_lag = int(lags[mask][np.argmax(corr[mask])])

    aligned = np.zeros_like(ref, dtype=np.float32)
    if best_lag > 0:
        copy_len = min(len(ref), len(degraded) - best_lag)
        if copy_len > 0:
            aligned[:copy_len] = degraded[best_lag : best_lag + copy_len]
    elif best_lag < 0:
        shift = -best_lag
        copy_len = min(len(ref) - shift, len(degraded))
        if copy_len > 0:
            aligned[shift : shift + copy_len] = degraded[:copy_len]
    else:
        copy_len = min(len(ref), len(degraded))
        aligned[:copy_len] = degraded[:copy_len]
    return aligned, best_lag


def apply_amr_nb(wav: np.ndarray, sr: int = 16000, bitrate: str = "12.2k") -> np.ndarray:
    """Encode/decode via ffmpeg libopencore_amrnb and compensate codec delay."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; install ffmpeg with libopencore_amrnb.")
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        in_wav = Path(tmp) / "in.wav"
        amr_file = Path(tmp) / "out.amr"
        out_wav = Path(tmp) / "out.wav"
        sf.write(in_wav, wav, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(in_wav), "-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", bitrate, str(amr_file)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(amr_file), "-ar", str(sr), "-ac", "1", str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        dec, _ = sf.read(out_wav, dtype="float32")
    aligned, _ = compensate_codec_delay(wav, dec)
    return aligned
