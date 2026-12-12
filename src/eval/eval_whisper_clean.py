"""Evaluate Whisper ASR script policy and downstream T0/T1/T3 LID on matched ASR words."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib

from src.align.lexicon import romanise_itran_clean
from src.eval.metrics import compute_asr_script_policy, compute_lid_metrics, levenshtein_align_words
from src.text.baselines import build_word_context_strings, predict_t0


def eval_whisper_jsonl(
    whisper_jsonl: Path,
    manifest_path: Path,
    t1_path: Path,
    t3_path: Path,
) -> dict[str, Any]:
    ref_map: dict[str, dict[str, Any]] = {}
    for line in manifest_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        ref_map[r["utt_id"]] = r

    t1_b = joblib.load(t1_path)
    t3_b = joblib.load(t3_path)

    all_gold: list[str] = []
    all_ref_rom: list[str] = []
    all_hyp_words: list[str] = []
    all_hyp_rom: list[str] = []

    matched_gold: list[str] = []
    matched_t0: list[str] = []
    matched_t1: list[str] = []
    matched_t3: list[str] = []
    n_utts = 0

    for line in whisper_jsonl.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        h = json.loads(line)
        uid = h["utt_id"]
        ref = ref_map.get(uid)
        if not ref:
            continue
        n_utts += 1

        ref_words = ref["words"]
        gold_labels = ref["word_labels"]
        hyp_words = [w for w in h.get("text", "").strip().split() if w]

        ref_rom = [romanise_itran_clean(w) or w.lower() for w in ref_words]
        hyp_rom = [romanise_itran_clean(w) or w.lower() for w in hyp_words]

        all_gold.extend(gold_labels)
        all_ref_rom.extend(ref_rom)
        all_hyp_words.extend(hyp_words)
        all_hyp_rom.extend(hyp_rom)

        if not hyp_words:
            continue

        p0 = predict_t0(hyp_words)
        ctx = build_word_context_strings(hyp_words, romanise=False)
        p1 = t1_b["clf"].predict(t1_b["vec"].transform(ctx)).tolist()
        p3 = t3_b["clf"].predict(t3_b["vec"].transform(ctx)).tolist()

        for r_idx, h_idx in levenshtein_align_words(ref_rom, hyp_rom):
            if r_idx is None or h_idx is None:
                continue
            lbl = gold_labels[r_idx]
            if lbl not in ("HI", "EN"):
                continue
            matched_gold.append(lbl)
            matched_t0.append(p0[h_idx])
            matched_t1.append(p1[h_idx])
            matched_t3.append(p3[h_idx])

    policy = compute_asr_script_policy(all_gold, all_ref_rom, all_hyp_words, all_hyp_rom)
    return {
        "whisper_jsonl": str(whisper_jsonl),
        "num_utts": n_utts,
        "asr_script_policy": policy,
        "matched_lid": {
            "n_matched": len(matched_gold),
            "t0": compute_lid_metrics(matched_gold, matched_t0),
            "t1": compute_lid_metrics(matched_gold, matched_t1),
            "t3": compute_lid_metrics(matched_gold, matched_t3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Whisper ASR script policy and downstream LID.")
    parser.add_argument("--dev-jsonl", type=Path, default=Path("cache/whisper_dev_auto_clean.jsonl"))
    parser.add_argument("--blind-jsonl", type=Path, default=Path("cache/whisper_blind_auto_clean.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--t1-model", type=Path, default=Path("cache/t1_clean.joblib"))
    parser.add_argument("--t3-model", type=Path, default=Path("cache/t3_script_rand.joblib"))
    parser.add_argument("--out-json", type=Path, default=Path("results/phase5/whisper_auto_eval.json"))
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.dev_jsonl.exists():
        out["dev"] = eval_whisper_jsonl(args.dev_jsonl, args.manifest, args.t1_model, args.t3_model)
    if args.blind_jsonl.exists():
        out["blind"] = eval_whisper_jsonl(args.blind_jsonl, args.manifest, args.t1_model, args.t3_model)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
