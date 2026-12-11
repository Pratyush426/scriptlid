"""Phase 1: Audit MUCS train, test, and blindtest (Hindi-English only) Kaldi manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml


SPLIT_SUBDIRS = {
    "mucs_train": Path("mucs_train/train"),
    "mucs_test": Path("mucs_test/test"),
    "mucs_blind": Path("mucs_blind/subtask2_blindtest_wReadme/hindi"),
}


def audio_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_kv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
        elif len(parts) == 1 and parts[0]:
            out[parts[0]] = ""
    return out


def parse_segments(path: Path) -> dict[str, tuple[str, float, float]]:
    out: dict[str, tuple[str, float, float]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 4:
            utt_id, rec_id = parts[0], parts[1]
            out[utt_id] = (rec_id, float(parts[2]), float(parts[3]))
    return out


def resolve_wav(wav_ref: str, meta_dir: Path, split_root: Path) -> Path | None:
    if not wav_ref:
        return None
    p = Path(wav_ref)
    for cand in (p, split_root / p.name, meta_dir / wav_ref, meta_dir.parent / wav_ref):
        if cand.exists():
            return cand
    return None


def audit_split(split_name: str, split_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (valid_rows, exclusion_rows) for a Kaldi-formatted MUCS Hindi-English split."""
    wav_scps = list(split_root.rglob("wav.scp"))
    if not wav_scps:
        raise FileNotFoundError(f"No wav.scp found under {split_root}")

    valid: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    audio_cache: dict[Path, dict[str, Any]] = {}

    for wav_scp in wav_scps:
        meta_dir = wav_scp.parent
        wav_map = parse_kv_file(wav_scp)
        text_map = parse_kv_file(meta_dir / "text")
        utt2spk = parse_kv_file(meta_dir / "utt2spk")
        seg_map = parse_segments(meta_dir / "segments")

        all_utts = sorted(set(text_map) | set(seg_map))
        for utt_id in all_utts:
            transcript = text_map.get(utt_id, "").strip()
            if not transcript:
                excluded.append({"split": split_name, "utt_id": utt_id, "reason": "empty_transcript"})
                continue

            if seg_map:
                if utt_id not in seg_map:
                    excluded.append({"split": split_name, "utt_id": utt_id, "reason": "missing_segment"})
                    continue
                rec_id, start_sec, end_sec = seg_map[utt_id]
            else:
                rec_id, start_sec, end_sec = utt_id, 0.0, -1.0

            wav_ref = wav_map.get(rec_id, "")
            wav_path = resolve_wav(wav_ref, meta_dir, split_root)
            if wav_path is None:
                excluded.append({"split": split_name, "utt_id": utt_id, "reason": "missing_audio"})
                continue

            if wav_path not in audio_cache:
                try:
                    info = sf.info(str(wav_path))
                    audio_cache[wav_path] = {
                        "ok": True,
                        "samplerate": info.samplerate,
                        "channels": info.channels,
                        "file_duration": info.duration,
                        "sha256": audio_sha256(wav_path),
                    }
                except Exception as exc:
                    audio_cache[wav_path] = {"ok": False, "error": str(exc)}

            ainfo = audio_cache[wav_path]
            if not ainfo["ok"]:
                excluded.append(
                    {"split": split_name, "utt_id": utt_id, "reason": f"unreadable_audio:{ainfo['error']}"}
                )
                continue

            if end_sec < 0:
                end_sec = ainfo["file_duration"]

            dur = end_sec - start_sec
            if dur <= 0 or start_sec < 0 or end_sec > ainfo["file_duration"] + 0.05:
                excluded.append({"split": split_name, "utt_id": utt_id, "reason": "invalid_segment_bounds"})
                continue

            valid.append(
                {
                    "split": split_name,
                    "utt_id": utt_id,
                    "rec_id": rec_id,
                    "spk_id": utt2spk.get(utt_id, ""),
                    "wav_path": str(wav_path),
                    "start_sec": round(start_sec, 4),
                    "end_sec": round(min(end_sec, ainfo["file_duration"]), 4),
                    "duration_sec": round(dur, 4),
                    "samplerate": ainfo["samplerate"],
                    "channels": ainfo["channels"],
                    "audio_sha256": ainfo["sha256"],
                    "transcript": transcript,
                }
            )
    return valid, excluded


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MUCS splits and log exclusions.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["paths"]["data_dir"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    all_valid: list[dict[str, Any]] = []
    all_excluded: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for split_name, rel_sub in SPLIT_SUBDIRS.items():
        split_root = raw_dir / rel_sub
        if not split_root.exists():
            print(f"[warn] Split directory not found, skipping: {split_root}")
            continue
        valid, excluded = audit_split(split_name, split_root)
        all_valid.extend(valid)
        all_excluded.extend(excluded)
        total_hours = sum(r["duration_sec"] for r in valid) / 3600.0
        summary[split_name] = {
            "valid_utterances": len(valid),
            "excluded_utterances": len(excluded),
            "valid_hours": round(total_hours, 4),
            "unique_recordings": len({r["rec_id"] for r in valid}),
            "unique_spk_ids": len({r["spk_id"] for r in valid if r["spk_id"]}),
            "sample_rates": sorted({r["samplerate"] for r in valid}),
            "channels": sorted({r["channels"] for r in valid}),
        }

    manifest_path = manifests_dir / "mucs_audited.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in all_valid:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    excl_path = results_dir / "exclusions.csv"
    with excl_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "utt_id", "reason"])
        writer.writeheader()
        writer.writerows(all_excluded)

    (results_dir / "mucs_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
