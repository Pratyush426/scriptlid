"""Phase 5 (Step 5.1): T3 script-randomised training & H2 evaluation on dev."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib

from src.align.lexicon import romanise_itran_clean
from src.align.normalise import word_script
from src.eval.metrics import compute_lid_metrics, compute_sdr
from src.text.baselines import build_word_context_strings, train_t1


def build_en_to_dev_map(lexicon_path: Path) -> dict[str, str]:
    """Invert EN_in_Devanagari lexicon (English word -> Devanagari spelling), preferring human spellings."""
    lex = json.loads(lexicon_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    out_src: dict[str, str] = {}
    for dev_w, info in lex.items():
        en_w = info.get("indicate_en", "").strip().lower()
        src = info.get("source", "")
        if not en_w:
            continue
        if en_w not in out or (out_src[en_w] != "comi_lingua_human" and src == "comi_lingua_human"):
            out[en_w] = dev_w
            out_src[en_w] = src
    return out


def script_randomise_tokens(
    words: list[str],
    en_to_dev: dict[str, str],
    rng: random.Random,
    p_swap: float = 0.5,
) -> list[str]:
    """Independently render each word in Devanagari or Latin regardless of label."""
    out = []
    for w in words:
        scr = word_script(w)
        if rng.random() < p_swap:
            if scr == "Devanagari":
                out.append(romanise_itran_clean(w) or w)
            elif scr == "Latin" and w.lower() in en_to_dev:
                out.append(en_to_dev[w.lower()])
            else:
                out.append(w)
        else:
            out.append(w)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train T3 (script-randomised T1) and test on dev.")
    parser.add_argument("--comi-lingua", type=Path, default=Path("data/manifests/comi_lingua_clean.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=Path("results/phase2/en_in_dev_lexicon.json"))
    parser.add_argument("--mucs-labeled", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase3"))
    parser.add_argument("--model-out", type=Path, default=Path("cache/t3_script_rand.joblib"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    en_to_dev = build_en_to_dev_map(args.lexicon)
    rng = random.Random(args.seed)

    X_tr, y_tr = [], []
    with args.comi_lingua.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != "train":
                continue
            words = [t["token"] for t in row["tokens"]]
            labels = [t["label"].upper() for t in row["tokens"]]
            rand_words = script_randomise_tokens(words, en_to_dev, rng, p_swap=0.5)
            ctx = build_word_context_strings(rand_words, romanise=False)
            for c, lbl in zip(ctx, labels):
                if lbl in ("HI", "EN"):
                    X_tr.append(c)
                    y_tr.append(lbl)

    vec, clf = train_t1(X_tr, y_tr, seed=args.seed)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vec": vec, "clf": clf}, args.model_out)

    dev_rows = [
        json.loads(l)
        for l in args.mucs_labeled.open("r", encoding="utf-8")
        if l.strip()
    ]
    dev_rows = [r for r in dev_rows if r["core_split"] == "dev"]

    y_true_all, t3_nat, t3_lat = [], [], []
    for r in dev_rows:
        words = r["words"]
        y_true_all.extend(r["word_labels"])
        t3_nat.extend(clf.predict(vec.transform(build_word_context_strings(words, romanise=False))).tolist())
        t3_lat.extend(clf.predict(vec.transform(build_word_context_strings(words, romanise=True))).tolist())

    report = {
        "t3_natural": compute_lid_metrics(y_true_all, t3_nat),
        "t3_all_latin_romanised": compute_lid_metrics(y_true_all, t3_lat),
        "t3_sdr_nat_vs_all_latin": compute_sdr(y_true_all, t3_nat, t3_lat),
    }
    out_path = args.results_dir / "t3_dev.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
