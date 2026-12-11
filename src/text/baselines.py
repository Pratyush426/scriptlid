"""Phase 2-3: Text LID baselines T0 (script rule) and T1 (char n-gram LR + context)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.align.lexicon import romanise_itran_clean
from src.align.normalise import word_script
from src.eval.metrics import compute_lid_metrics, compute_sdr


def predict_t0(words: Sequence[str]) -> list[str]:
    """T0 diagnostic: Devanagari -> HI, everything else -> EN."""
    return ["HI" if word_script(w) == "Devanagari" else "EN" for w in words]


def build_word_context_strings(
    words: Sequence[str], romanise: bool = False
) -> list[str]:
    """Format each word with prev/next word context for char n-gram TF-IDF."""
    proc = [
        (romanise_itran_clean(w) or w.lower()) if romanise else w.lower()
        for w in words
    ]
    out = []
    n = len(proc)
    for i, cur in enumerate(proc):
        prev_w = proc[i - 1] if i > 0 else "<BOS>"
        next_w = proc[i + 1] if i + 1 < n else "<EOS>"
        out.append(f"{prev_w} || {cur} || {next_w}")
    return out


def extract_comi_lingua_xy(
    cl_path: Path, split: str, romanise: bool = False
) -> tuple[list[str], list[str]]:
    X, y = [], []
    with cl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != split:
                continue
            words = [t["token"] for t in row["tokens"]]
            labels = [t["label"].upper() for t in row["tokens"]]
            ctx = build_word_context_strings(words, romanise=romanise)
            for c, lbl in zip(ctx, labels):
                if lbl in ("HI", "EN"):
                    X.append(c)
                    y.append(lbl)
    return X, y


def train_t1(X_train: list[str], y_train: list[str], seed: int = 42) -> tuple[Any, LogisticRegression]:
    vec = FeatureUnion(
        [
            ("word_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=60000)),
        ]
    )
    X_mat = vec.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000, C=2.0, random_state=seed)
    clf.fit(X_mat, y_train)
    return vec, clf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T0 & T1 pilot on COMI-LINGUA + mucs_core dev.")
    parser.add_argument("--comi-lingua", type=Path, default=Path("data/manifests/comi_lingua_clean.jsonl"))
    parser.add_argument("--mucs-labeled", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase2"))
    parser.add_argument("--model-out", type=Path, default=Path("cache/t1_pilot.joblib"))
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    # 1. Train T1 on natural COMI-LINGUA train
    X_tr, y_tr = extract_comi_lingua_xy(args.comi_lingua, "train", romanise=False)
    vec, clf = train_t1(X_tr, y_tr, seed=42)
    joblib.dump({"vec": vec, "clf": clf}, args.model_out)

    # 2. Evaluate on mucs_core dev (natural vs all-Latin romanised)
    dev_rows = [
        json.loads(l)
        for l in args.mucs_labeled.open("r", encoding="utf-8")
        if l.strip()
    ]
    dev_rows = [r for r in dev_rows if r["core_split"] == "dev"]

    y_true_all: list[str] = []
    t0_nat: list[str] = []
    t1_nat: list[str] = []
    t1_lat: list[str] = []

    for r in dev_rows:
        words = r["words"]
        labels = r["word_labels"]
        ctx_nat = build_word_context_strings(words, romanise=False)
        ctx_lat = build_word_context_strings(words, romanise=True)

        p_t0 = predict_t0(words)
        p_t1_nat = clf.predict(vec.transform(ctx_nat)).tolist()
        p_t1_lat = clf.predict(vec.transform(ctx_lat)).tolist()

        y_true_all.extend(labels)
        t0_nat.extend(p_t0)
        t1_nat.extend(p_t1_nat)
        t1_lat.extend(p_t1_lat)

    report = {
        "dev_utts": len(dev_rows),
        "t0_natural": compute_lid_metrics(y_true_all, t0_nat),
        "t1_natural": compute_lid_metrics(y_true_all, t1_nat),
        "t1_all_latin_romanised": compute_lid_metrics(y_true_all, t1_lat),
        "t1_sdr_nat_vs_all_latin": compute_sdr(y_true_all, t1_nat, t1_lat),
    }
    out_path = args.results_dir / "pilot_t0_t1_dev.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
