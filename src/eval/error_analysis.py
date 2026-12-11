"""Phase 5 (Step 5.2): Sample 50 failure cases across models/conditions for listening error analysis."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import joblib

from src.text.baselines import build_word_context_strings


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample 50 failure cases for error analysis.")
    parser.add_argument("--mucs-labeled", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--split", default="dev", choices=["dev", "blind"])
    parser.add_argument("--t1-model", type=Path, default=Path("cache/t1_clean.joblib"))
    parser.add_argument("--t3-model", type=Path, default=Path("cache/t3_script_rand.joblib"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/phase5/error_analysis_50.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    b1 = joblib.load(args.t1_model)
    b3 = joblib.load(args.t3_model)

    rows = [json.loads(l) for l in args.mucs_labeled.open("r", encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["core_split"] == args.split]

    failures = []
    for r in rows:
        words = r["words"]
        labels = r["word_labels"]
        ctx_lat = build_word_context_strings(words, romanise=True)
        p1_lat = b1["clf"].predict(b1["vec"].transform(ctx_lat)).tolist()
        p3_lat = b3["clf"].predict(b3["vec"].transform(ctx_lat)).tolist()

        for i, (w, lbl, p1, p3) in enumerate(zip(words, labels, p1_lat, p3_lat)):
            if lbl not in ("HI", "EN"):
                continue
            if p1 != lbl or p3 != lbl:
                failures.append(
                    {
                        "split": args.split,
                        "utt_id": r["utt_id"],
                        "wav_path": r["wav_path"],
                        "start_sec": r["start_sec"],
                        "end_sec": r["end_sec"],
                        "word_idx": i,
                        "word": w,
                        "gold_label": lbl,
                        "t1_all_latin_pred": p1,
                        "t3_all_latin_pred": p3,
                        "context": r["transcript"],
                        "error_category": "",  # script_collapse / aligner / accent / noise / loanword
                    }
                )

    rng = random.Random(args.seed)
    sample = rng.sample(failures, min(50, len(failures)))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample[0].keys()))
        writer.writeheader()
        writer.writerows(sample)
    print(f"Sampled {len(sample)}/{len(failures)} failure cases -> {args.out_csv}")


if __name__ == "__main__":
    main()
