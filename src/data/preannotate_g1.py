"""Pre-annotate label_audit_500.csv (AI-assisted draft for human author review)."""

from __future__ import annotations

import csv
from pathlib import Path

EN_IN_DEV = {
    "एंटर", "कीज़", "कॉन्फ़िगर", "कॉपी", "क्लिक", "ज़ीरो", "टाइप", "टीम",
    "ट्यूटोरियल", "डाउनलोड", "डायलॉग", "डिज़ाइन", "डिलीट", "प्रोटॉन", "प्लॉट",
    "प्लॉट्स", "फ़ायरफ़ॉक्स", "फाइल", "फॉर्म", "फोल्डर", "बटन", "बॉक्स",
    "बॉम्बे", "रेसीड्यूज़", "लिंक", "विंडो", "सिस्टम", "सेव", "स्पोकन",
}
OTHER_DEV = {"एमएचआरडी", "श्रुति"}
ERROR_DEV = {"लेकिनr", "क्लिकसक्षम"}

OTHER_LATIN = {"kyle", "mhrd", "nmeict", "f", "n", "x", "ab", "file2", "sample2"}


def classify(word: str, script: str) -> tuple[str, str]:
    if script == "Devanagari":
        if word in ERROR_DEV:
            return "ERROR", ""
        if word in OTHER_DEV:
            return "OTHER", ""
        if word in EN_IN_DEV:
            return "EN", "EN_in_Devanagari"
        return "HI", ""
    if script == "Latin":
        if word.lower() in OTHER_LATIN:
            return "OTHER", ""
        return "EN", ""
    return "OTHER", ""


def main() -> None:
    path = Path("results/phase1/label_audit_500.csv")
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())

    for r in rows:
        label, note = classify(r["word"], r["script"])
        r["gold_label_audit"] = label
        r["stratum_note"] = note

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Pre-annotated {len(rows)} rows in {path}")


if __name__ == "__main__":
    main()
