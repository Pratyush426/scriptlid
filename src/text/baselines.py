"""Phase 2-3: Text LID baselines T0, T1 (char n-gram LR + context), and Gate G4 (romanised)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.align.lexicon import romanise_itran_clean
from src.align.normalise import word_script
from src.eval.metrics import compute_lid_metrics, compute_sdr


class FieldSelector(BaseEstimator, TransformerMixin):
    """Picklable transformer extracting a dict field from a list of dicts."""

    def __init__(self, field: str) -> None:
        self.field = field

    def fit(self, X: Any, y: Any = None) -> "FieldSelector":
        return self

    def transform(self, X: Sequence[dict[str, str]]) -> list[str]:
        return [r[self.field] for r in X]


def predict_t0(words: Sequence[str]) -> list[str]:
    """T0 diagnostic: Devanagari -> HI, everything else -> EN."""
    return ["HI" if word_script(w) == "Devanagari" else "EN" for w in words]


def build_word_context_strings(
    words: Sequence[str], romanise: bool = False
) -> list[dict[str, str]]:
    """Build separate target, prev, and next strings for char n-gram TF-IDF."""
    proc = [
        (romanise_itran_clean(w) or w.lower()) if romanise else w.lower()
        for w in words
    ]
    out = []
    n = len(proc)
    for i, cur in enumerate(proc):
        prev_w = proc[i - 1] if i > 0 else "<BOS>"
        next_w = proc[i + 1] if i + 1 < n else "<EOS>"
        out.append({"cur": cur, "prev": prev_w, "next": next_w})
    return out


def extract_comi_lingua_xy(
    cl_path: Path, split: str, romanise: bool = False
) -> tuple[list[dict[str, str]], list[str]]:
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


def train_t1(X_train: list[dict[str, str]], y_train: list[str], seed: int = 42) -> tuple[Any, LogisticRegression]:
    from src.text.baselines import FieldSelector as ImportedFieldSelector

    vec = FeatureUnion(
        [
            ("cur", Pipeline([("sel", ImportedFieldSelector("cur")), ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=50000))])),
            ("prev", Pipeline([("sel", ImportedFieldSelector("prev")), ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=15000))])),
            ("next", Pipeline([("sel", ImportedFieldSelector("next")), ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=15000))])),
        ],
        transformer_weights={"cur": 1.0, "prev": 0.4, "next": 0.4},
    )
    X_mat = vec.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=seed)
    clf.fit(X_mat, y_train)
    return vec, clf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T0, T1, and Gate G4 (romanised) on dev.")
    parser.add_argument("--comi-lingua", type=Path, default=Path("data/manifests/comi_lingua_clean.jsonl"))
    parser.add_argument("--mucs-labeled", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase3"))
    parser.add_argument("--model-out", type=Path, default=Path("cache/t1_clean.joblib"))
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

        t0_nat.extend(predict_t0(words))
        t1_nat.extend(clf.predict(vec.transform(ctx_nat)).tolist())
        t1_lat.extend(clf.predict(vec.transform(ctx_lat)).tolist())
        y_true_all.extend(labels)

    # 3. Gate G4: Train & evaluate T1 on romanised (script-neutral) text (Flaw 2 fix)
    X_tr_rom, y_tr_rom = extract_comi_lingua_xy(args.comi_lingua, "train", romanise=True)
    vec_rom, clf_rom = train_t1(X_tr_rom, y_tr_rom, seed=42)
    t1_rom_dev = []
    for r in dev_rows:
        ctx_lat = build_word_context_strings(r["words"], romanise=True)
        t1_rom_dev.extend(clf_rom.predict(vec_rom.transform(ctx_lat)).tolist())
    g4_metrics = compute_lid_metrics(y_true_all, t1_rom_dev)

    report = {
        "dev_utts": len(dev_rows),
        "t0_natural": compute_lid_metrics(y_true_all, t0_nat),
        "t1_natural": compute_lid_metrics(y_true_all, t1_nat),
        "t1_all_latin_romanised": compute_lid_metrics(y_true_all, t1_lat),
        "t1_sdr_nat_vs_all_latin": compute_sdr(y_true_all, t1_nat, t1_lat),
        "gate_g4_romanised_t1": {
            **g4_metrics,
            "pass_ge_0.85": g4_metrics["macro_f1"] >= 0.85,
        },
    }
    out_path = args.results_dir / "t0_t1_dev_gate_g4.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
