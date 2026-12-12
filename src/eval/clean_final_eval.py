"""Phase 4-5: Clean-only final evaluation on dev context ablation and mucs_blind with cluster bootstrap & Holm-Bonferroni."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from src.acoustic.a1_xlsr_probe import eval_probe
from src.eval.metrics import compute_lid_metrics, compute_sdr
from src.eval.stats import cluster_bootstrap_ci, holm_bonferroni
from src.text.baselines import build_word_context_strings, predict_t0
from src.text.script_intervention import render_word
from src.text.script_randomised import build_en_to_dev_map


def macro_f1_cluster_bootstrap(
    clusters: Sequence[str],
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute 95% lecture-level cluster bootstrap CI for Macro-F1 (or paired Macro-F1 diff)."""
    cl_arr = np.asarray(clusters)
    yt_hi = np.asarray(y_true) == "HI"
    yt_en = np.asarray(y_true) == "EN"
    valid = yt_hi | yt_en

    def _cluster_counts(preds: Sequence[str]) -> np.ndarray:
        pa_hi = np.asarray(preds) == "HI"
        pa_en = np.asarray(preds) == "EN"
        # Columns: tp_hi, fp_hi, fn_hi, tp_en, fp_en, fn_en
        tp_hi = valid & yt_hi & pa_hi
        fp_hi = valid & (~yt_hi) & pa_hi
        fn_hi = valid & yt_hi & (~pa_hi)
        tp_en = valid & yt_en & pa_en
        fp_en = valid & (~yt_en) & pa_en
        fn_en = valid & yt_en & (~pa_en)
        stacked = np.column_stack([tp_hi, fp_hi, fn_hi, tp_en, fp_en, fn_en]).astype(np.int64)
        _, inv = np.unique(cl_arr, return_inverse=True)
        k = int(inv.max()) + 1
        out = np.zeros((k, 6), dtype=np.int64)
        np.add.at(out, inv, stacked)
        return out

    def _f1_from_counts(c: np.ndarray) -> np.ndarray:
        tp_hi, fp_hi, fn_hi, tp_en, fp_en, fn_en = (c[..., i] for i in range(6))
        d_hi = 2 * tp_hi + fp_hi + fn_hi
        d_en = 2 * tp_en + fp_en + fn_en
        f1_hi = np.where(d_hi > 0, (2.0 * tp_hi) / np.maximum(1, d_hi), 0.0)
        f1_en = np.where(d_en > 0, (2.0 * tp_en) / np.maximum(1, d_en), 0.0)
        return 0.5 * (f1_hi + f1_en)

    ca = _cluster_counts(pred_a)
    cb = _cluster_counts(pred_b) if pred_b is not None else None
    k = ca.shape[0]
    point = float(_f1_from_counts(ca.sum(axis=0))) - (float(_f1_from_counts(cb.sum(axis=0))) if cb is not None else 0.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot = _f1_from_counts(ca[idx].sum(axis=1))
    if cb is not None:
        boot = boot - _f1_from_counts(cb[idx].sum(axis=1))

    lo = float(np.percentile(boot, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    out = {"estimate": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
    if cb is not None:
        p_pos = float(np.mean(boot >= 0.0))
        p_neg = float(np.mean(boot <= 0.0))
        out["p_value"] = round(min(1.0, 2.0 * min(p_pos, p_neg)), 4)
    return out


def _load_manifest_rows(manifest_path: Path, split: str) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in manifest_path.open("r", encoding="utf-8") if l.strip()]
    return [r for r in rows if r["core_split"] == split]


def _predict_text_split(
    rows: list[dict[str, Any]],
    t1_path: Path,
    t3_path: Path,
    en_to_dev: dict[str, str],
) -> dict[str, Any]:
    t1_b = joblib.load(t1_path)
    t3_b = joblib.load(t3_path)

    y_true: list[str] = []
    clusters: list[str] = []
    preds: dict[str, list[str]] = {
        "t0_nat": [],
        "t0_lat": [],
        "t1_nat": [],
        "t1_lat": [],
        "t1_dev": [],
        "t1_swap": [],
        "t3_nat": [],
        "t3_lat": [],
        "t3_dev": [],
        "t3_swap": [],
    }

    for r in rows:
        words = r["words"]
        if not words:
            continue
        labels = r["word_labels"]
        rec_id = str(r.get("rec_id") or r["utt_id"])
        lat_w = [render_word(w, "all_lat", en_to_dev) for w in words]
        dev_w = [render_word(w, "all_dev", en_to_dev) for w in words]
        swp_w = [render_word(w, "swapped", en_to_dev) for w in words]

        ctx_nat = build_word_context_strings(words, romanise=False)
        ctx_lat = build_word_context_strings(lat_w, romanise=False)
        ctx_dev = build_word_context_strings(dev_w, romanise=False)
        ctx_swp = build_word_context_strings(swp_w, romanise=False)

        p_t0_nat = predict_t0(words)
        p_t0_lat = predict_t0(lat_w)
        p_t1_nat = t1_b["clf"].predict(t1_b["vec"].transform(ctx_nat)).tolist()
        p_t1_lat = t1_b["clf"].predict(t1_b["vec"].transform(ctx_lat)).tolist()
        p_t1_dev = t1_b["clf"].predict(t1_b["vec"].transform(ctx_dev)).tolist()
        p_t1_swp = t1_b["clf"].predict(t1_b["vec"].transform(ctx_swp)).tolist()
        p_t3_nat = t3_b["clf"].predict(t3_b["vec"].transform(ctx_nat)).tolist()
        p_t3_lat = t3_b["clf"].predict(t3_b["vec"].transform(ctx_lat)).tolist()
        p_t3_dev = t3_b["clf"].predict(t3_b["vec"].transform(ctx_dev)).tolist()
        p_t3_swp = t3_b["clf"].predict(t3_b["vec"].transform(ctx_swp)).tolist()

        for i, lbl in enumerate(labels):
            if lbl not in ("HI", "EN"):
                continue
            y_true.append(lbl)
            clusters.append(rec_id)
            preds["t0_nat"].append(p_t0_nat[i])
            preds["t0_lat"].append(p_t0_lat[i])
            preds["t1_nat"].append(p_t1_nat[i])
            preds["t1_lat"].append(p_t1_lat[i])
            preds["t1_dev"].append(p_t1_dev[i])
            preds["t1_swap"].append(p_t1_swp[i])
            preds["t3_nat"].append(p_t3_nat[i])
            preds["t3_lat"].append(p_t3_lat[i])
            preds["t3_dev"].append(p_t3_dev[i])
            preds["t3_swap"].append(p_t3_swp[i])

    return {"y_true": y_true, "clusters": clusters, "preds": preds}


def _eval_probe_with_clusters(
    model_joblib: Path,
    eval_npz: Path,
    utt_to_rec: dict[str, str],
) -> dict[str, Any]:
    bundle = joblib.load(model_joblib)
    layer = int(bundle["layer"])
    ev = np.load(eval_npz)
    X_ev = bundle["scaler"].transform(ev[f"layer_{layer}"])
    y_ev = ev["labels"].tolist()
    utt_ids = ev["utt_ids"].tolist()
    clusters = [utt_to_rec.get(str(u), str(u)) for u in utt_ids]
    lr_preds = bundle["lr"].predict(X_ev).tolist()
    mlp_preds = bundle["mlp_label_encoder"].inverse_transform(bundle["mlp"].predict(X_ev)).tolist()
    return {
        "layer": layer,
        "n": len(y_ev),
        "y_true": y_ev,
        "clusters": clusters,
        "lr_preds": lr_preds,
        "mlp_preds": mlp_preds,
        "lr": compute_lid_metrics(y_ev, lr_preds),
        "mlp": compute_lid_metrics(y_ev, mlp_preds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run clean-only final dev ablation and blind evaluation.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=Path("results/phase2/en_in_dev_lexicon.json"))
    parser.add_argument("--t1-model", type=Path, default=Path("cache/t1_clean.joblib"))
    parser.add_argument("--t3-model", type=Path, default=Path("cache/t3_script_rand.joblib"))
    parser.add_argument("--a1-joblib", type=Path, default=Path("results/phase4/a1_layer18.joblib"))
    parser.add_argument("--dev-full-npz", type=Path, default=Path("cache/xlsr_dev_full.npz"))
    parser.add_argument("--dev-iso-npz", type=Path, default=Path("cache/xlsr_dev_isolated.npz"))
    parser.add_argument("--blind-full-npz", type=Path, default=Path("cache/xlsr_blind_full.npz"))
    parser.add_argument("--blind-iso-npz", type=Path, default=Path("cache/xlsr_blind_isolated.npz"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 1. Dev isolated-word context ablation
    dev_full = eval_probe(args.a1_joblib, args.dev_full_npz)
    dev_iso = eval_probe(args.a1_joblib, args.dev_iso_npz)
    dev_ablation = {
        "layer": dev_full["layer"],
        "full_utterance": dev_full,
        "isolated_word": dev_iso,
        "delta_macro_f1_lr": round(dev_full["lr"]["macro_f1"] - dev_iso["lr"]["macro_f1"], 4),
        "delta_macro_f1_mlp": round(dev_full["mlp"]["macro_f1"] - dev_iso["mlp"]["macro_f1"], 4),
    }
    Path("results/phase4/a1_dev_context_ablation.json").write_text(
        json.dumps(dev_ablation, indent=2), encoding="utf-8"
    )
    print("Saved results/phase4/a1_dev_context_ablation.json")

    # 2. Blind text evaluation + cluster bootstrap
    en_to_dev = build_en_to_dev_map(args.lexicon)
    blind_rows = _load_manifest_rows(args.manifest, "blind")
    utt_to_rec = {str(r["utt_id"]): str(r.get("rec_id") or r["utt_id"]) for r in blind_rows}

    txt = _predict_text_split(blind_rows, args.t1_model, args.t3_model, en_to_dev)
    yt = txt["y_true"]
    cl = txt["clusters"]
    p = txt["preds"]

    t0_nat_m = compute_lid_metrics(yt, p["t0_nat"])
    t0_lat_m = compute_lid_metrics(yt, p["t0_lat"])
    t1_nat_m = compute_lid_metrics(yt, p["t1_nat"])
    t1_lat_m = compute_lid_metrics(yt, p["t1_lat"])
    t1_dev_m = compute_lid_metrics(yt, p["t1_dev"])
    t1_swp_m = compute_lid_metrics(yt, p["t1_swap"])
    t3_nat_m = compute_lid_metrics(yt, p["t3_nat"])
    t3_lat_m = compute_lid_metrics(yt, p["t3_lat"])
    t3_dev_m = compute_lid_metrics(yt, p["t3_dev"])
    t3_swp_m = compute_lid_metrics(yt, p["t3_swap"])

    t1_sdr_lat = compute_sdr(yt, p["t1_nat"], p["t1_lat"])
    t1_sdr_swp = compute_sdr(yt, p["t1_nat"], p["t1_swap"])
    t3_sdr_lat = compute_sdr(yt, p["t3_nat"], p["t3_lat"])
    t3_sdr_swp = compute_sdr(yt, p["t3_nat"], p["t3_swap"])

    t1_flips_lat = [int(a != b) for a, b in zip(p["t1_nat"], p["t1_lat"])]
    t3_flips_lat = [int(a != b) for a, b in zip(p["t3_nat"], p["t3_lat"])]
    t1_flips_swp = [int(a != b) for a, b in zip(p["t1_nat"], p["t1_swap"])]
    t3_flips_swp = [int(a != b) for a, b in zip(p["t3_nat"], p["t3_swap"])]

    # 3. Blind acoustic probe evaluation (full vs isolated)
    a1_full = _eval_probe_with_clusters(args.a1_joblib, args.blind_full_npz, utt_to_rec)
    a1_iso = _eval_probe_with_clusters(args.a1_joblib, args.blind_iso_npz, utt_to_rec)

    # 4. Cluster bootstrap CIs & Holm-Bonferroni family
    ci_t1_nat_f1 = macro_f1_cluster_bootstrap(cl, yt, p["t1_nat"], n_boot=args.n_boot, seed=args.seed)
    ci_t1_lat_f1 = macro_f1_cluster_bootstrap(cl, yt, p["t1_lat"], n_boot=args.n_boot, seed=args.seed)
    ci_t3_nat_f1 = macro_f1_cluster_bootstrap(cl, yt, p["t3_nat"], n_boot=args.n_boot, seed=args.seed)
    ci_t3_lat_f1 = macro_f1_cluster_bootstrap(cl, yt, p["t3_lat"], n_boot=args.n_boot, seed=args.seed)
    ci_a1_full_f1 = macro_f1_cluster_bootstrap(
        a1_full["clusters"], a1_full["y_true"], a1_full["mlp_preds"], n_boot=args.n_boot, seed=args.seed
    )
    ci_a1_iso_f1 = macro_f1_cluster_bootstrap(
        a1_iso["clusters"], a1_iso["y_true"], a1_iso["mlp_preds"], n_boot=args.n_boot, seed=args.seed
    )

    ci_t1_sdr_lat = cluster_bootstrap_ci(cl, t1_flips_lat, n_boot=args.n_boot, seed=args.seed)
    ci_t3_sdr_lat = cluster_bootstrap_ci(cl, t3_flips_lat, n_boot=args.n_boot, seed=args.seed)
    diff_sdr_lat = cluster_bootstrap_ci(cl, t1_flips_lat, t3_flips_lat, n_boot=args.n_boot, seed=args.seed)
    diff_sdr_swp = cluster_bootstrap_ci(cl, t1_flips_swp, t3_flips_swp, n_boot=args.n_boot, seed=args.seed)

    diff_t1_script_gap = macro_f1_cluster_bootstrap(
        cl, yt, p["t1_nat"], p["t1_lat"], n_boot=args.n_boot, seed=args.seed
    )
    diff_t3_nat_loss = macro_f1_cluster_bootstrap(
        cl, yt, p["t1_nat"], p["t3_nat"], n_boot=args.n_boot, seed=args.seed
    )
    diff_t3_vs_t1_lat = macro_f1_cluster_bootstrap(
        cl, yt, p["t3_lat"], p["t1_lat"], n_boot=args.n_boot, seed=args.seed
    )
    diff_a1_ctx = macro_f1_cluster_bootstrap(
        a1_full["clusters"], a1_full["y_true"], a1_full["mlp_preds"], a1_iso["mlp_preds"], n_boot=args.n_boot, seed=args.seed
    )

    family_tests = [
        ("H1_T1_script_gap_nat_vs_all_lat", diff_t1_script_gap["p_value"]),
        ("H2_SDR_reduction_all_lat_T1_vs_T3", diff_sdr_lat["p_value"]),
        ("H2_SDR_reduction_swapped_T1_vs_T3", diff_sdr_swp["p_value"]),
        ("H2_MacroF1_gain_all_lat_T3_vs_T1", diff_t3_vs_t1_lat["p_value"]),
        ("RQ4_A1_context_ablation_full_vs_iso", diff_a1_ctx["p_value"]),
    ]
    holm = holm_bonferroni([pv for _, pv in family_tests])
    holm_report = {name: h for (name, _), h in zip(family_tests, holm)}

    summary = {
        "split": "blind",
        "num_utts": len(blind_rows),
        "num_lectures": len(set(cl)),
        "n_tokens_text": len(yt),
        "n_tokens_aligned": a1_full["n"],
        "text_metrics": {
            "t0_natural": t0_nat_m,
            "t0_all_latin": t0_lat_m,
            "t1_natural": {**t1_nat_m, **ci_t1_nat_f1},
            "t1_all_latin": {**t1_lat_m, **ci_t1_lat_f1},
            "t1_all_dev": t1_dev_m,
            "t1_swapped": t1_swp_m,
            "t3_natural": {**t3_nat_m, **ci_t3_nat_f1},
            "t3_all_latin": {**t3_lat_m, **ci_t3_lat_f1},
            "t3_all_dev": t3_dev_m,
            "t3_swapped": t3_swp_m,
        },
        "sdr": {
            "t1_nat_vs_all_latin": {**t1_sdr_lat, **ci_t1_sdr_lat},
            "t1_nat_vs_swapped": t1_sdr_swp,
            "t3_nat_vs_all_latin": {**t3_sdr_lat, **ci_t3_sdr_lat},
            "t3_nat_vs_swapped": t3_sdr_swp,
        },
        "acoustic_probe": {
            "layer": a1_full["layer"],
            "full_utterance": {"lr": a1_full["lr"], "mlp": {**a1_full["mlp"], **ci_a1_full_f1}},
            "isolated_word": {"lr": a1_iso["lr"], "mlp": {**a1_iso["mlp"], **ci_a1_iso_f1}},
        },
        "paired_tests": {
            "t1_script_gap_nat_minus_all_lat": diff_t1_script_gap,
            "t1_minus_t3_natural_f1": diff_t3_nat_loss,
            "t3_minus_t1_all_lat_f1": diff_t3_vs_t1_lat,
            "t1_minus_t3_sdr_all_lat": diff_sdr_lat,
            "t1_minus_t3_sdr_swapped": diff_sdr_swp,
            "a1_full_minus_isolated_mlp_f1": diff_a1_ctx,
        },
        "holm_bonferroni": holm_report,
        "hypotheses": {
            "H1_t1_sdr_ge_0.10": t1_sdr_lat["sdr"] >= 0.10,
            "H2_t3_halves_sdr_all_lat": t3_sdr_lat["sdr"] <= 0.5 * t1_sdr_lat["sdr"],
            "H2_t3_nat_f1_loss_le_0.02": (t1_nat_m["macro_f1"] - t3_nat_m["macro_f1"]) <= 0.02,
        },
    }

    out_path = Path("results/phase5/clean_blind_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
