"""Phase 3-4 (RQ1, F6): Script intervention in 4 renderings x 2 modes + natural-pair check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib

from src.align.lexicon import romanise_hinglish, romanise_itran_clean
from src.align.normalise import word_script
from src.eval.metrics import compute_lid_metrics, compute_sdr
from src.text.baselines import build_word_context_strings
from src.text.script_randomised import build_en_to_dev_map


def render_word(
    word: str,
    mode: str,
    en_to_dev: dict[str, str],
    romaniser: str = "hinglish",
) -> str:
    """Render a word under natural, all_dev, all_lat, or swapped."""
    if mode == "natural":
        return word
    scr = word_script(word)
    rom_fn = romanise_hinglish if romaniser == "hinglish" else romanise_itran_clean
    if mode == "all_dev":
        return en_to_dev.get(word.lower(), word) if scr == "Latin" else word
    if mode == "all_lat":
        return (rom_fn(word) or word) if scr == "Devanagari" else word
    if mode == "swapped":
        if scr == "Devanagari":
            return rom_fn(word) or word
        if scr == "Latin":
            return en_to_dev.get(word.lower(), word)
        return word
    raise ValueError(f"Unknown mode: {mode}")


def predict_utterance_modes(
    words: list[str],
    vec: Any,
    clf: Any,
    en_to_dev: dict[str, str],
    romaniser: str = "hinglish",
) -> dict[str, list[str]]:
    """Predict word labels under natural, full-utterance interventions, and target-word-only interventions."""
    modes = ("natural", "all_dev", "all_lat", "swapped")
    preds: dict[str, list[str]] = {}
    if not words:
        for m in modes:
            preds[f"full_{m}"] = []
        for m in ("all_dev", "all_lat", "swapped"):
            preds[f"target_only_{m}"] = []
        return preds

    # Full-utterance interventions
    for m in modes:
        rw = [render_word(w, m, en_to_dev, romaniser=romaniser) for w in words]
        ctx = build_word_context_strings(rw, romanise=False)
        preds[f"full_{m}"] = clf.predict(vec.transform(ctx)).tolist()

    # Target-word-only interventions (keep surrounding context natural)
    for m in ("all_dev", "all_lat", "swapped"):
        ctx_batch = []
        for i in range(len(words)):
            rw = list(words)
            rw[i] = render_word(words[i], m, en_to_dev, romaniser=romaniser)
            ctx_batch.append(build_word_context_strings(rw, romanise=False)[i])
        preds[f"target_only_{m}"] = clf.predict(vec.transform(ctx_batch)).tolist()

    return preds


def evaluate_model_interventions(
    rows: list[dict[str, Any]],
    model_path: Path,
    en_to_dev: dict[str, str],
    romaniser: str = "hinglish",
) -> dict[str, Any]:
    bundle = joblib.load(model_path)
    vec, clf = bundle["vec"], bundle["clf"]

    y_true: list[str] = []
    agg: dict[str, list[str]] = {}
    for r in rows:
        y_true.extend(r["word_labels"])
        p = predict_utterance_modes(r["words"], vec, clf, en_to_dev, romaniser=romaniser)
        for k, v in p.items():
            agg.setdefault(k, []).extend(v)

    out: dict[str, Any] = {"n_tokens": sum(1 for y in y_true if y in ("HI", "EN"))}
    nat = agg["full_natural"]
    out["full_natural"] = compute_lid_metrics(y_true, nat)
    for k, pred in sorted(agg.items()):
        if k == "full_natural":
            continue
        out[k] = {
            "metrics": compute_lid_metrics(y_true, pred),
            "sdr_vs_natural": compute_sdr(y_true, nat, pred),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ1 script intervention evaluation.")
    parser.add_argument("--mucs-labeled", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--split", default="dev", choices=["dev", "blind"])
    parser.add_argument("--lexicon", type=Path, default=Path("results/phase2/en_in_dev_lexicon.json"))
    parser.add_argument("--t1-model", type=Path, default=Path("cache/t1_clean.joblib"))
    parser.add_argument("--t3-model", type=Path, default=Path("cache/t3_script_rand.joblib"))
    parser.add_argument("--romaniser", default="hinglish", choices=["hinglish", "itrans"])
    parser.add_argument("--out-json", type=Path, default=Path("results/phase4/rq1_interventions_dev.json"))
    args = parser.parse_args()

    en_to_dev = build_en_to_dev_map(args.lexicon)
    rows = [
        json.loads(l)
        for l in args.mucs_labeled.open("r", encoding="utf-8")
        if l.strip()
    ]
    rows = [r for r in rows if r["core_split"] == args.split]

    report = {
        "split": args.split,
        "romaniser": args.romaniser,
        "num_utts": len(rows),
        "t1": evaluate_model_interventions(rows, args.t1_model, en_to_dev, romaniser=args.romaniser),
        "t3": evaluate_model_interventions(rows, args.t3_model, en_to_dev, romaniser=args.romaniser),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
