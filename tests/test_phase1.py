"""Unit and manifest-integrity tests for Phase 1."""

import csv
import json
from pathlib import Path

import pytest

from src.data.check_overlap import compute_overlap, normalise_for_overlap
from src.data.cluster_speakers import assert_no_speaker_leakage


def test_normalise_preserves_devanagari_vowel_signs() -> None:
    text = "नमस्ते, World! किताबें"
    norm = normalise_for_overlap(text)
    assert "किताबें" in norm
    assert "world" in norm
    assert "," not in norm and "!" not in norm


def test_compute_overlap_detects_text_and_hash() -> None:
    rows = [
        {"split": "mucs_blind", "utt_id": "b1", "transcript": "Hello दुनिया!", "audio_sha256": "aaa"},
        {"split": "mucs_train", "utt_id": "t1", "transcript": "hello दुनिया", "audio_sha256": "bbb"},
        {"split": "mucs_train", "utt_id": "t2", "transcript": "unique", "audio_sha256": "aaa"},
        {"split": "mucs_train", "utt_id": "t3", "transcript": "clean", "audio_sha256": "ccc"},
    ]
    report = compute_overlap(rows)
    assert report["splits"]["mucs_train"]["norm_text_overlap_count"] == 1
    assert report["splits"]["mucs_train"]["audio_hash_overlap_count"] == 1
    assert report["splits"]["mucs_train"]["overlap_utt_ids"] == ["t1", "t2"]


def test_assert_no_speaker_leakage() -> None:
    assert_no_speaker_leakage({"spk_0001"}, {"spk_0002"})
    with pytest.raises(AssertionError):
        assert_no_speaker_leakage({"spk_0001", "spk_0002"}, {"spk_0002", "spk_0003"})


@pytest.mark.skipif(
    not Path("data/manifests/mucs_core.jsonl").exists(),
    reason="mucs_core.jsonl not generated yet",
)
def test_mucs_core_integrity_and_zero_leakage() -> None:
    core = [json.loads(l) for l in Path("data/manifests/mucs_core.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_split = {"train": [], "dev": [], "blind": []}
    for r in core:
        by_split[r["core_split"]].append(r)

    assert len(by_split["train"]) > 0
    assert len(by_split["dev"]) > 0
    assert len(by_split["blind"]) > 0

    # Speaker-disjointness
    spks = {k: {r["speaker_cluster"] for r in v} for k, v in by_split.items()}
    assert_no_speaker_leakage(spks["train"], spks["dev"])
    assert_no_speaker_leakage(spks["train"] | spks["dev"], spks["blind"])

    # Normalised-text & audio-hash disjointness vs blind
    blind_texts = {normalise_for_overlap(r["transcript"]) for r in by_split["blind"]}
    blind_hashes = {r["audio_sha256"] for r in by_split["blind"]}
    for s in ("train", "dev"):
        assert not ({normalise_for_overlap(r["transcript"]) for r in by_split[s]} & blind_texts)
        assert not ({r["audio_sha256"] for r in by_split[s]} & blind_hashes)

    # Zero contradiction with exclusions.csv
    core_keys = {(r["split"], r["utt_id"]) for r in core}
    with Path("results/phase1/exclusions.csv").open("r", encoding="utf-8", newline="") as f:
        excl_keys = {(row["split"], row["utt_id"]) for row in csv.DictReader(f)}
    assert not (core_keys & excl_keys), "Core manifest contains utterances listed in exclusions.csv!"


@pytest.mark.skipif(
    not Path("data/manifests/comi_lingua_clean.jsonl").exists(),
    reason="comi_lingua_clean.jsonl not generated yet",
)
def test_comi_lingua_clean_zero_overlap() -> None:
    cl = [json.loads(l) for l in Path("data/manifests/comi_lingua_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr = {normalise_for_overlap(r["sentence"]) for r in cl if r["split"] == "train"}
    te = {normalise_for_overlap(r["sentence"]) for r in cl if r["split"] == "test"}
    assert len(tr) > 10000 and len(te) > 1000
    assert not (tr & te)

    core = [json.loads(l) for l in Path("data/manifests/mucs_core.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    blind = {normalise_for_overlap(r["transcript"]) for r in core if r["core_split"] == "blind"}
    assert not ((tr | te) & blind)
