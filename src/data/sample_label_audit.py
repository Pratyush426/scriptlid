"""Phase 1 (Step 1.5): Stratified 500-word Gate G1 audit sample from mucs_core.jsonl."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import yaml


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
# Common Devanagari-transliterated English cues in Spoken Tutorials (for pre-screening stratum)
_EN_IN_DEV_HINTS = (
    "़", "ॉ", "ॅ", "फाइल", "फोल्डर", "क्लिक", "टाइप", "टर्मिनल", "कंप्यूटर",
    "प्रोग्राम", "सिस्टम", "लिंक", "बटन", "विंडो", "मेनू", "स्क्रीन", "कोड",
    "वेब", "इंटरनेट", "सॉफ्टवेयर", "हार्डवेयर", "ट्यूटोरियल", "स्पोकन", "डाउनलोड",
    "इंस्टॉल", "ओपन", "सेव", "कॉपी", "पेस्ट", "डिलीट", "लिस्ट", "टेबल",
)
# Common Hindi words in Latin (for pre-screening HI_in_Latin stratum)
_HI_IN_LAT_HINTS = {
    "hai", "hain", "ke", "ka", "ki", "ko", "mein", "me", "aur", "se", "par",
    "hum", "aap", "yeh", "ye", "woh", "wo", "kya", "kaise", "liye", "karna",
    "karein", "karenge", "dekhenge", "seekhenge", "namaskar", "dhanyawad",
    "ab", "toh", "bhi", "nahi", "nahin", "ek", "do", "teen", "chaliye",
}


def word_script(word: str) -> str:
    if _DEVANAGARI_RE.search(word):
        return "Devanagari"
    if re.search(r"[A-Za-z]", word):
        return "Latin"
    return "Other"


def pre_screen_stratum(word: str, script: str) -> str:
    w_low = word.lower().strip(".,?!|\"'()[]{}:;")
    if script == "Devanagari":
        if any(h in w_low for h in _EN_IN_DEV_HINTS):
            return "cand_EN_in_Devanagari"
        return "Devanagari_general"
    if script == "Latin":
        if w_low in _HI_IN_LAT_HINTS:
            return "cand_HI_in_Latin"
        return "Latin_general"
    return "Other"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample 500 words from mucs_core for Gate G1 audit.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path = Path(cfg["paths"]["manifests_dir"]) / "mucs_core.jsonl"
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(cfg["label_audit"]["seed"]))
    sample_size = int(cfg["label_audit"]["sample_size"])

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            csplit = row["core_split"]
            for idx, word in enumerate(row["transcript"].split()):
                scr = word_script(word)
                if scr == "Other":
                    continue
                stratum = pre_screen_stratum(word, scr)
                buckets.setdefault((csplit, stratum), []).append(
                    {
                        "core_split": csplit,
                        "utt_id": row["utt_id"],
                        "word_idx": idx,
                        "word": word,
                        "script": scr,
                        "pre_stratum": stratum,
                        "context": row["transcript"],
                        "gold_label_audit": "",  # HI / EN / OTHER / ERROR
                        "stratum_note": "",      # EN_in_Devanagari / HI_in_Latin
                    }
                )

    sampled: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()

    def take(key: tuple[str, str], n: int) -> None:
        pool = [x for x in buckets.get(key, []) if (x["core_split"], x["utt_id"], x["word_idx"]) not in seen]
        k = min(n, len(pool))
        for item in rng.sample(pool, k):
            seen.add((item["core_split"], item["utt_id"], item["word_idx"]))
            sampled.append(item)

    # Guarantee >= 50 candidate EN_in_Devanagari and >= 50 candidate HI_in_Latin
    take(("train", "cand_EN_in_Devanagari"), 40)
    take(("dev", "cand_EN_in_Devanagari"), 25)
    take(("blind", "cand_EN_in_Devanagari"), 15)

    take(("train", "cand_HI_in_Latin"), 35)
    take(("dev", "cand_HI_in_Latin"), 20)
    take(("blind", "cand_HI_in_Latin"), 15)

    # Fill remainder evenly across (train, dev, blind) x (Devanagari_general, Latin_general)
    rem_keys = [
        (s, st)
        for s in ("train", "dev", "blind")
        for st in ("Devanagari_general", "Latin_general")
    ]
    remaining_needed = sample_size - len(sampled)
    per_key = max(1, remaining_needed // len(rem_keys))
    for k in rem_keys:
        take(k, per_key)

    if len(sampled) < sample_size:
        all_pool = [
            x
            for pool in buckets.values()
            for x in pool
            if (x["core_split"], x["utt_id"], x["word_idx"]) not in seen
        ]
        need = min(sample_size - len(sampled), len(all_pool))
        sampled.extend(rng.sample(all_pool, need))

    out_csv = results_dir / "label_audit_500.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "core_split",
                "utt_id",
                "word_idx",
                "word",
                "script",
                "pre_stratum",
                "context",
                "gold_label_audit",
                "stratum_note",
            ],
        )
        writer.writeheader()
        writer.writerows(sampled[:sample_size])
    print(f"Wrote {min(len(sampled), sample_size)} audit words to {out_csv}")


if __name__ == "__main__":
    main()
