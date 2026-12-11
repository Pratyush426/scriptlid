"""Phase 1 (Step 1.3): Remove blind-overlapping utterances and write clean COMI-LINGUA."""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from datasets import load_from_disk

from src.data.check_overlap import compute_overlap, load_manifest, normalise_for_overlap


_LABEL_NORM = {"e": "en", "en": "en", "h": "hi", "hi": "hi"}


def _parse_ann(raw: str) -> list[tuple[str, str]]:
    items = ast.literal_eval(raw)
    out: list[tuple[str, str]] = []
    for item in items:
        if isinstance(item, dict):
            tok, val = str(item["key"]), str(item["value"]).strip().lower()
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            tok, val = str(item[0]), str(item[1]).strip().lower()
        else:
            continue
        out.append((tok, _LABEL_NORM.get(val, val)))
    return out


def majority_vote_tokens(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute per-token majority vote across COMI-LINGUA's 3 human annotators."""
    a1 = _parse_ann(row["Annotated by: Annotator 1"])
    a2 = _parse_ann(row["Annotated by: Annotator 2"])
    a3 = _parse_ann(row["Annotated by: Annotator 3"])
    tokens = []
    for (tok, v1), (_, v2), (_, v3) in zip(a1, a2, a3):
        label = Counter([v1, v2, v3]).most_common(1)[0][0]
        tokens.append({"token": tok, "label": label})
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter overlaps and write clean manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    raw_dir = Path(cfg["paths"]["data_dir"])

    rows = load_manifest(manifests_dir / "mucs_audited.jsonl")
    report = compute_overlap(rows)

    drop_pairs: set[tuple[str, str]] = set()
    for split_name, info in report["splits"].items():
        for uid in info["overlap_utt_ids"]:
            drop_pairs.add((split_name, uid))

    clean_rows = [r for r in rows if (r["split"], r["utt_id"]) not in drop_pairs]

    recheck = compute_overlap(clean_rows)
    for split_name, info in recheck["splits"].items():
        assert info["norm_text_overlap_count"] == 0, f"{split_name} still has text overlap!"
        assert info["audio_hash_overlap_count"] == 0, f"{split_name} still has hash overlap!"

    clean_path = manifests_dir / "mucs_clean.jsonl"
    with clean_path.open("w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Deduplicate COMI-LINGUA: remove test-shared and blind-shared sentences from train,
    # and any blind-shared sentences from test.
    cl = load_from_disk(str(raw_dir / "comi_lingua"))
    cl_test_norm = {normalise_for_overlap(s) for s in cl["test"]["Sentences"]}
    blind_norm = {
        normalise_for_overlap(r["transcript"])
        for r in clean_rows
        if r["split"] == "mucs_blind"
    }

    cl_clean_path = manifests_dir / "comi_lingua_clean.jsonl"
    kept_train = 0
    kept_test = 0
    dropped_cl_train = 0
    dropped_cl_test = 0
    seen_train: set[str] = set()
    seen_test: set[str] = set()

    with cl_clean_path.open("w", encoding="utf-8") as f:
        for row in cl["train"]:
            norm = normalise_for_overlap(row["Sentences"])
            if not norm or norm in cl_test_norm or norm in blind_norm or norm in seen_train:
                dropped_cl_train += 1
                continue
            seen_train.add(norm)
            kept_train += 1
            f.write(
                json.dumps(
                    {
                        "split": "train",
                        "sentence": row["Sentences"],
                        "tokens": majority_vote_tokens(row),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        for row in cl["test"]:
            norm = normalise_for_overlap(row["Sentences"])
            if not norm or norm in blind_norm or norm in seen_test:
                dropped_cl_test += 1
                continue
            seen_test.add(norm)
            kept_test += 1
            f.write(
                json.dumps(
                    {
                        "split": "test",
                        "sentence": row["Sentences"],
                        "tokens": majority_vote_tokens(row),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    cl_summary = {
        "comi_lingua_train_raw": len(cl["train"]),
        "comi_lingua_test_raw": len(cl["test"]),
        "comi_lingua_train_kept": kept_train,
        "comi_lingua_train_dropped": dropped_cl_train,
        "comi_lingua_test_kept": kept_test,
        "comi_lingua_test_dropped": dropped_cl_test,
        "mucs_clean_counts": {
            s: sum(1 for r in clean_rows if r["split"] == s)
            for s in ("mucs_train", "mucs_test", "mucs_blind")
        },
    }
    (results_dir / "clean_filter_summary.json").write_text(
        json.dumps(cl_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(cl_summary, indent=2))


if __name__ == "__main__":
    main()
