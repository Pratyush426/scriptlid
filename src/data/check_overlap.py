"""Phase 1: Check normalised-text and audio-hash overlap (F2)."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml


_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalise_for_overlap(text: str) -> str:
    """NFC-normalise, lowercase, strip punctuation (preserving Devanagari vowel signs)."""
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compute_overlap(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report exact/normalised text and audio-hash overlap against mucs_blind."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_split.setdefault(r["split"], []).append(r)

    blind = by_split.get("mucs_blind", [])
    blind_texts = {normalise_for_overlap(r["transcript"]) for r in blind}
    blind_hashes = {r["audio_sha256"] for r in blind}

    report: dict[str, Any] = {
        "blind_utterances": len(blind),
        "blind_unique_norm_texts": len(blind_texts),
        "splits": {},
    }

    for split_name in ("mucs_train", "mucs_test"):
        split_rows = by_split.get(split_name, [])
        text_hits = [
            r["utt_id"]
            for r in split_rows
            if normalise_for_overlap(r["transcript"]) in blind_texts
        ]
        hash_hits = [
            r["utt_id"] for r in split_rows if r["audio_sha256"] in blind_hashes
        ]
        report["splits"][split_name] = {
            "total_utterances": len(split_rows),
            "norm_text_overlap_count": len(text_hits),
            "audio_hash_overlap_count": len(hash_hits),
            "overlap_utt_ids": sorted(set(text_hits) | set(hash_hits)),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check text and audio-hash overlap.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path = Path(cfg["paths"]["manifests_dir"]) / "mucs_audited.jsonl"
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(manifest_path)
    report = compute_overlap(rows)

    out_path = results_dir / "overlap_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote overlap report to {out_path}")


if __name__ == "__main__":
    main()
