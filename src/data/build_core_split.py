"""Phase 1 (Step 1.4b): Build speaker-disjoint Core split & deterministic exclusions.csv."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from src.data.check_overlap import compute_overlap, load_manifest
from src.data.cluster_speakers import assert_no_speaker_leakage


def main() -> None:
    parser = argparse.ArgumentParser(description="Build speaker-disjoint Core split from ECAPA clusters.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--dev-hours-target", type=float, default=1.5)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    rec_to_spk: dict[tuple[str, str], str] = {}
    with (results_dir / "speaker_clusters.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rec_to_spk[(row["split"], row["rec_id"])] = row["speaker_cluster"]

    audited_rows = load_manifest(manifests_dir / "mucs_audited.jsonl")
    clean_rows = load_manifest(manifests_dir / "mucs_clean.jsonl")
    clean_keys = {(r["split"], r["utt_id"]) for r in clean_rows}

    for r in clean_rows:
        r["speaker_cluster"] = rec_to_spk[(r["split"], r["rec_id"])]

    blind_spks = {r["speaker_cluster"] for r in clean_rows if r["split"] == "mucs_blind"}
    train_spks = {r["speaker_cluster"] for r in clean_rows if r["split"] == "mucs_train"}
    non_blind_train_spks = sorted(train_spks - blind_spks)
    if len(non_blind_train_spks) < 2:
        raise RuntimeError(
            f"Need at least 2 non-blind speaker clusters to split train/dev, got {non_blind_train_spks}"
        )

    spk_hours = sorted(
        (
            (
                s,
                sum(
                    r["duration_sec"]
                    for r in clean_rows
                    if r["split"] == "mucs_train" and r["speaker_cluster"] == s
                )
                / 3600.0,
            )
            for s in non_blind_train_spks
        ),
        key=lambda x: x[1],
    )

    # Assign smallest unseen speakers to dev up to target, keeping largest speaker(s) for train
    core_dev_spks: set[str] = set()
    dev_h = 0.0
    for spk, h in spk_hours[:-1]:
        if dev_h < args.dev_hours_target or not core_dev_spks:
            core_dev_spks.add(spk)
            dev_h += h
    core_train_spks = set(non_blind_train_spks) - core_dev_spks

    assert_no_speaker_leakage(core_train_spks, core_dev_spks)
    assert_no_speaker_leakage(core_train_spks | core_dev_spks, blind_spks)

    core_rows: list[dict[str, Any]] = []
    for r in clean_rows:
        if r["split"] == "mucs_blind":
            r["core_split"] = "blind"
            core_rows.append(r)
        elif r["split"] == "mucs_train" and r["speaker_cluster"] in core_dev_spks:
            r["core_split"] = "dev"
            core_rows.append(r)
        elif r["split"] == "mucs_train" and r["speaker_cluster"] in core_train_spks:
            r["core_split"] = "train"
            core_rows.append(r)

    with (manifests_dir / "mucs_core.jsonl").open("w", encoding="utf-8") as f:
        for r in core_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Deterministically rebuild exclusions.csv from raw/audited -> clean -> core
    core_keys = {(r["split"], r["utt_id"]) for r in core_rows}
    overlap_report = compute_overlap(audited_rows)
    text_overlap_keys = {
        (split_name, uid)
        for split_name, info in overlap_report["splits"].items()
        for uid in info["overlap_utt_ids"]
    }

    # Preserve initial audit exclusions (e.g. empty_transcript in mucs_blind)
    excl_path = results_dir / "exclusions.csv"
    initial_excl: list[dict[str, str]] = []
    if excl_path.exists():
        with excl_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["reason"] not in (
                    "norm_text_overlap_with_blind",
                    "speaker_overlap_with_blind",
                    "optional_dev_split_not_in_core",
                ):
                    initial_excl.append(row)

    all_excl = list(initial_excl)
    for r in audited_rows:
        k = (r["split"], r["utt_id"])
        if k in core_keys:
            continue
        if k in text_overlap_keys:
            all_excl.append({"split": r["split"], "utt_id": r["utt_id"], "reason": "norm_text_overlap_with_blind"})
        elif r["split"] == "mucs_test":
            all_excl.append({"split": r["split"], "utt_id": r["utt_id"], "reason": "optional_dev_split_not_in_core"})
        elif k in clean_keys and r["split"] == "mucs_train":
            all_excl.append({"split": r["split"], "utt_id": r["utt_id"], "reason": "speaker_overlap_with_blind"})

    with excl_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "utt_id", "reason"])
        writer.writeheader()
        writer.writerows(all_excl)

    train_h = sum(r["duration_sec"] for r in core_rows if r["core_split"] == "train") / 3600.0
    dev_h = sum(r["duration_sec"] for r in core_rows if r["core_split"] == "dev") / 3600.0
    blind_h = sum(r["duration_sec"] for r in core_rows if r["core_split"] == "blind") / 3600.0

    summary = {
        "blind_speaker_clusters": sorted(blind_spks),
        "core_train_speakers": sorted(core_train_spks),
        "core_train_hours": round(train_h, 4),
        "core_train_utts": sum(1 for r in core_rows if r["core_split"] == "train"),
        "core_dev_speakers": sorted(core_dev_spks),
        "core_dev_hours": round(dev_h, 4),
        "core_dev_utts": sum(1 for r in core_rows if r["core_split"] == "dev"),
        "blind_hours": round(blind_h, 4),
        "blind_utts": sum(1 for r in core_rows if r["core_split"] == "blind"),
    }
    (results_dir / "speaker_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
