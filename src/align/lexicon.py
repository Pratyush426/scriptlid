"""Phase 2 (Step 2.1b): Transliteration lexicon & label correction for mucs_core (F4, F6)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate as sans_transliterate

from src.align.normalise import tokenise_words, word_script


_LATIN_CLEAN_RE = re.compile(r"[^a-z]")


def romanise_itran_clean(word: str) -> str:
    """Fast deterministic Devanagari -> simplified ASCII romanisation (for alignment/matching)."""
    rom = sans_transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS).lower()
    return _LATIN_CLEAN_RE.sub("", rom)


_HINGLISH_SUBS = {
    "jJ": "gy",
    "z2": "z",
    "ch": "chh",
    "c": "ch",
    "S": "sh",
    "z": "sh",
    "M": "n",
    "H": "h",
    "R": "ri",
    "G": "ng",
    "J": "ny",
}
_HINGLISH_RE = re.compile("|".join(sorted(_HINGLISH_SUBS, key=len, reverse=True)))


def romanise_hinglish(word: str) -> str:
    """Human-style Hinglish romanisation via Harvard-Kyoto with final schwa deletion & single-pass mapping."""
    norm = (
        word.replace("\u0911", "\u0913")  # ऑ -> ओ
        .replace("\u0949", "\u094b")      # ॉ -> ो
        .replace("\u090d", "\u090f")      # ऍ -> ए
        .replace("\u0945", "\u0947")      # ॅ -> े
    )
    hk = sans_transliterate(norm, sanscript.DEVANAGARI, sanscript.HK)
    # Strip implicit word-final short schwa 'a' (explicit 'aa'/'ा' is uppercase 'A' in HK)
    if len(hk) > 2 and hk.endswith("a") and hk[-2] not in "aAiIuUeEoOMH":
        hk = hk[:-1]
    elif len(hk) > 3 and hk.endswith("aM") and hk[-3] not in "aAiIuUeEoOMH":
        hk = hk[:-2] + "n"
    hk = _HINGLISH_RE.sub(lambda m: _HINGLISH_SUBS[m.group(0)], hk)
    return _LATIN_CLEAN_RE.sub("", hk.lower())


def build_comi_lingua_priors(
    cl_path: Path,
) -> tuple[dict[str, str], set[str], set[str]]:
    """Extract majority-label Devanagari words and English/Hindi vocabularies from COMI-LINGUA train only."""
    dev_counts: dict[str, Counter[str]] = defaultdict(Counter)
    en_vocab: set[str] = set()
    hi_vocab: set[str] = set()

    with cl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            for tok in row["tokens"]:
                w = tok["token"].strip(".,?!|\"'()[]{}:;")
                lbl = tok["label"]
                scr = word_script(w)
                if scr == "Devanagari" and lbl in ("hi", "en"):
                    dev_counts[w][lbl] += 1
                    if lbl == "hi":
                        hi_vocab.add(w)
                elif scr == "Latin" and lbl == "en":
                    en_vocab.add(w.lower())

    dev_prior: dict[str, str] = {}
    for w, cnt in dev_counts.items():
        if cnt["en"] > cnt["hi"] and cnt["en"] >= 2:
            dev_prior[w] = "EN"
        elif cnt["hi"] > cnt["en"]:
            dev_prior[w] = "HI"
    return dev_prior, en_vocab, hi_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Build transliteration lexicon and label mucs_core.")
    parser.add_argument("--mucs-core", type=Path, default=Path("data/manifests/mucs_core.jsonl"))
    parser.add_argument("--comi-lingua", type=Path, default=Path("data/manifests/comi_lingua_clean.jsonl"))
    parser.add_argument("--out-manifest", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase2"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    dev_prior, en_vocab, _ = build_comi_lingua_priors(args.comi_lingua)

    core_rows = [
        json.loads(line)
        for line in args.mucs_core.open("r", encoding="utf-8")
        if line.strip()
    ]

    # Collect Latin English words from mucs_core train only (no dev/blind leakage)
    for r in core_rows:
        if r["core_split"] == "train":
            for w in tokenise_words(r["transcript"]):
                if word_script(w) == "Latin" and len(w) >= 3:
                    en_vocab.add(w.lower())

    # Identify unique Devanagari words in train not already in dev_prior
    unknown_dev: set[str] = set()
    for r in core_rows:
        if r["core_split"] == "train":
            for w in tokenise_words(r["transcript"]):
                if word_script(w) == "Devanagari" and w not in dev_prior:
                    unknown_dev.add(w)

    # Transliterate unknown Devanagari words with indicate.hindi2english (neural) + sanscript (rule)
    from indicate import transliterate as ind_trans

    lexicon_candidates: dict[str, dict[str, str]] = {}
    for w in sorted(unknown_dev):
        rom_neural = ind_trans.hindi2english(w).strip().lower()
        rom_rule = romanise_itran_clean(w)
        if rom_neural in en_vocab and len(rom_neural) >= 3:
            lexicon_candidates[w] = {
                "devanagari": w,
                "indicate_en": rom_neural,
                "itrans_rom": rom_rule,
                "source": "indicate+en_vocab",
                "assigned_label": "EN",
            }

    # Combine COMI-LINGUA EN_in_Devanagari prior + indicate matches into final EN_in_Devanagari lexicon
    en_in_dev_lexicon: dict[str, dict[str, str]] = {}
    for w, lbl in dev_prior.items():
        if lbl == "EN":
            en_in_dev_lexicon[w] = {
                "devanagari": w,
                "indicate_en": ind_trans.hindi2english(w).strip().lower(),
                "itrans_rom": romanise_itran_clean(w),
                "source": "comi_lingua_human",
                "assigned_label": "EN",
            }
    en_in_dev_lexicon.update(lexicon_candidates)

    # Save full lexicon
    lex_path = args.results_dir / "en_in_dev_lexicon.json"
    lex_path.write_text(json.dumps(en_in_dev_lexicon, indent=2, ensure_ascii=False), encoding="utf-8")

    # Sample 200 pairs for F6 audit (preserve existing human-audited sample if present)
    rng = random.Random(args.seed)
    all_pairs = list(en_in_dev_lexicon.values())
    sample_200 = rng.sample(all_pairs, min(200, len(all_pairs)))
    audit_path = args.results_dir / "lexicon_audit_200.csv"
    if not audit_path.exists():
        with audit_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["devanagari", "indicate_en", "itrans_rom", "source", "assigned_label", "human_ok"],
            )
            writer.writeheader()
            for item in sample_200:
                row = dict(item)
                row["human_ok"] = ""
                writer.writerow(row)

    # Label every word in mucs_core (train/dev corrected by lexicon; blind untouched except OTHER tagging)
    stats: Counter[str] = Counter()
    with args.out_manifest.open("w", encoding="utf-8") as f:
        for r in core_rows:
            words = tokenise_words(r["transcript"], lowercase_latin=False)
            labels = []
            roman_words = []
            for w in words:
                scr = word_script(w)
                if scr == "Devanagari":
                    if r["core_split"] in ("train", "dev") and w in en_in_dev_lexicon:
                        labels.append("EN")
                        stats[f"{r['core_split']}_corrected_EN_in_Dev"] += 1
                    else:
                        labels.append("HI")
                        stats[f"{r['core_split']}_HI"] += 1
                    roman_words.append(romanise_itran_clean(w) or w)
                elif scr == "Latin":
                    labels.append("EN")
                    stats[f"{r['core_split']}_EN"] += 1
                    roman_words.append(w.lower())
                else:
                    labels.append("OTHER")
                    stats[f"{r['core_split']}_OTHER"] += 1
                    roman_words.append(w)

            out_r = dict(r)
            out_r["words"] = words
            out_r["word_labels"] = labels
            out_r["romanised_words"] = roman_words
            f.write(json.dumps(out_r, ensure_ascii=False) + "\n")

    summary = {
        "en_in_dev_lexicon_size": len(en_in_dev_lexicon),
        "from_comi_lingua_human": sum(1 for v in en_in_dev_lexicon.values() if v["source"] == "comi_lingua_human"),
        "from_indicate_en_vocab": sum(1 for v in en_in_dev_lexicon.values() if v["source"] == "indicate+en_vocab"),
        "audit_sample_size": len(sample_200),
        "token_stats": dict(sorted(stats.items())),
    }
    (args.results_dir / "lexicon_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
