"""Unit tests on toy cases for src/eval/metrics.py."""

from src.eval.metrics import (
    compute_asr_script_policy,
    compute_lid_metrics,
    compute_sdr,
    levenshtein_align_words,
)


def test_lid_metrics_excludes_other() -> None:
    y_true = ["HI", "EN", "OTHER", "HI", "EN"]
    y_pred = ["HI", "EN", "EN", "HI", "HI"]
    m = compute_lid_metrics(y_true, y_pred)
    assert m["n"] == 4
    assert m["recall_hi"] == 1.0
    assert m["recall_en"] == 0.5


def test_compute_sdr_and_script_gap() -> None:
    y_true = ["HI", "EN", "HI", "EN"]
    pred_nat = ["HI", "EN", "HI", "EN"]
    pred_swap = ["EN", "HI", "HI", "EN"]  # 2 out of 4 flipped
    s = compute_sdr(y_true, pred_nat, pred_swap)
    assert s["sdr"] == 0.5
    assert s["sdr_en_to_dev"] == 0.5
    assert s["sdr_hi_to_lat"] == 0.5
    assert s["script_gap"] == 0.5


def test_levenshtein_and_asr_script_policy() -> None:
    gold = ["HI", "EN", "EN"]
    ref_rom = ["aba", "file", "open"]
    hyp_words = ["अब", "फाइल"]  # 'open' deleted, 'file' written in Devanagari!
    hyp_rom = ["aba", "file"]
    pairs = levenshtein_align_words(ref_rom, hyp_rom)
    assert pairs == [(0, 0), (1, 1), (2, None)]

    pol = compute_asr_script_policy(gold, ref_rom, hyp_words, hyp_rom)
    assert pol["en_matched"] == 1
    assert pol["en_in_dev_rate"] == 1.0
    assert pol["hi_in_lat_rate"] == 0.0
    assert pol["deletion_rate"] == round(1 / 3, 4)
