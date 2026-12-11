"""Unit tests for Phase 4 degradations: SNR mixing, telephone band, and codec delay < 10 ms (F9)."""

import numpy as np

from src.degrade.corrupt import apply_telephone_band, compensate_codec_delay, mix_at_snr


def test_mix_at_snr_matches_target_db() -> None:
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    clean = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    noise = rng.normal(0, 0.05, size=32000).astype(np.float32)

    mixed = mix_at_snr(clean, noise, snr_db=10.0, rng=rng)
    residual_noise = mixed - clean
    measured_snr = 20.0 * np.log10(
        np.sqrt(np.mean(clean ** 2)) / np.sqrt(np.mean(residual_noise ** 2))
    )
    assert abs(measured_snr - 10.0) < 0.5


def test_telephone_band_preserves_length() -> None:
    wav = np.random.default_rng(0).normal(0, 0.1, size=16000).astype(np.float32)
    out = apply_telephone_band(wav, sr=16000)
    assert out.shape == wav.shape


def test_codec_delay_compensation_residual_under_10ms() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 0.2, size=16000).astype(np.float32)
    # Simulate a 320-sample (20 ms) codec delay
    delayed = np.concatenate([np.zeros(320, dtype=np.float32), ref[:-320]])
    aligned, lag = compensate_codec_delay(ref, delayed)
    assert lag == 320
    # Residual lag after compensation must be < 10 ms (160 samples)
    _, residual_lag = compensate_codec_delay(ref, aligned)
    assert abs(residual_lag) < 160
