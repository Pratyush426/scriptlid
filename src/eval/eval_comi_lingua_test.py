"""Evaluate T0, T1, and T3 on natural COMI-LINGUA test split, stratified by script-match vs script-mismatch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from src.align.normalise import word_script
from src.eval.metrics import compute_lid_metrics
from src.text.baselines import build_word_context_strings, predict_t0


def main() -> None:
    cl_path = Path("data/manifests/comi_lingua_clean.jsonl")
    t1_b = joblib.load("cache/t1_clean.joblib")
    t3_b = joblib.load("cache/t3_script_rand.joblib")

    y_true: list[str] = []
    strata: list[str] = []
    p_t0: list[str] = []
    p_t1: list[str] = []
    p_t3: list[str] = []

    n_utts = 0
    ctx_all: list[dict[str, str]] = []
    with cl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != "test":
                continue
            n_utts += 1
            words = [t["token"] for t in row["tokens"]]
            labels = [t["label"].upper() for t in row["tokens"]]
            ctx = build_word_context_strings(words, romanise=False)
            t0_u = predict_t0(words)
            for w, lbl, c, t0_p in zip(words, labels, ctx, t0_u):
                if lbl not in ("HI", "EN"):
                    continue
                scr = word_script(w)
                if lbl == "EN" and scr == "Devanagari":
                    st = "EN_in_Devanagari"
                elif lbl == "HI" and scr == "Latin":
                    st = "HI_in_Latin"
                elif lbl == "HI" and scr == "Devanagari":
                    st = "HI_in_Devanagari"
                elif lbl == "EN" and scr == "Latin":
                    st = "EN_in_Latin"
                else:
                    st = "Other_Script"
                y_true.append(lbl)
                strata.append(st)
                ctx_all.append(c)
                p_t0.append(t0_p)

    p_t1 = t1_b["clf"].predict(t1_b["vec"].transform(ctx_all)).tolist()
    p_t3 = t3_b["clf"].predict(t3_b["vec"].transform(ctx_all)).tolist()

    def _acc_for_stratum(st_name: str) -> dict[str, Any]:
        idx = [i for i, s in enumerate(strata) if s == st_name]
        n = len(idx)
        if n == 0:
            return {"n": 0, "t0_acc": 0.0, "t1_acc": 0.0, "t3_acc": 0.0}
        return {
            "n": n,
            "t0_acc": round(sum(y_true[i] == p_t0[i] for i in idx) / n, 4),
            "t1_acc": round(sum(y_true[i] == p_t1[i] for i in idx) / n, 4),
            "t3_acc": round(sum(y_true[i] == p_t3[i] for i in idx) / n, 4),
        }

    mismatched_idx = [i for i, s in enumerate(strata) if s in ("EN_in_Devanagari", "HI_in_Latin")]
    report = {
        "split": "comi_lingua_test",
        "num_utts": n_utts,
        "n_tokens": len(y_true),
        "overall": {
            "t0": compute_lid_metrics(y_true, p_t0),
            "t1": compute_lid_metrics(y_true, p_t1),
            "t3": compute_lid_metrics(y_true, p_t3),
        },
        "by_stratum": {
            "HI_in_Devanagari": _acc_for_stratum("HI_in_Devanagari"),
            "EN_in_Latin": _acc_for_stratum("EN_in_Latin"),
            "EN_in_Devanagari": _acc_for_stratum("EN_in_Devanagari"),
            "HI_in_Latin": _acc_for_stratum("HI_in_Latin"),
            "Other_Script": _acc_for_stratum("Other_Script"),
        },
        "script_mismatched_combined": {
            "n": len(mismatched_idx),
            "t0": compute_lid_metrics([y_true[i] for i in mismatched_idx], [p_t0[i] for i in mismatched_idx]),
            "t1": compute_lid_metrics([y_true[i] for i in mismatched_idx], [p_t1[i] for i in mismatched_idx]),
            "t3": compute_lid_metrics([y_true[i] for i in mismatched_idx], [p_t3[i] for i in mismatched_idx]),
        },
    }

    out_path = Path("results/phase5/comi_lingua_test_strata.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
