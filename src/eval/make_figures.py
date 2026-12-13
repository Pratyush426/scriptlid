"""Generate publication-ready figures for the manuscript from results/ JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Blind Script Interventions (T1, T3, XLM-R, XLM-R-Rand)
    rq1 = json.loads(Path("results/phase5/rq1_interventions_blind.json").read_text(encoding="utf-8"))
    xlmr = json.loads(Path("results/phase5/xlmr_blind_summary.json").read_text(encoding="utf-8"))

    models = ["T1\n(TF-IDF)", "T3\n(TF-IDF Rand)", "XLM-R\n(Natural)", "XLM-R\n(Rand)"]
    nat_vals = [
        rq1["t1"]["full_natural"]["macro_f1"],
        rq1["t3"]["full_natural"]["macro_f1"],
        xlmr["natural_trained"]["mucs_blind"]["natural"]["macro_f1"],
        xlmr["script_randomised"]["mucs_blind"]["natural"]["macro_f1"],
    ]
    lat_vals = [
        rq1["t1"]["full_all_lat"]["metrics"]["macro_f1"],
        rq1["t3"]["full_all_lat"]["metrics"]["macro_f1"],
        xlmr["natural_trained"]["mucs_blind"]["all_latin"]["macro_f1"],
        xlmr["script_randomised"]["mucs_blind"]["all_latin"]["macro_f1"],
    ]
    swp_vals = [
        rq1["t1"]["full_swapped"]["metrics"]["macro_f1"],
        rq1["t3"]["full_swapped"]["metrics"]["macro_f1"],
        xlmr["natural_trained"]["mucs_blind"]["swapped"]["macro_f1"],
        xlmr["script_randomised"]["mucs_blind"]["swapped"]["macro_f1"],
    ]

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(x - w, nat_vals, w, label="Natural", color="#2b5c8f")
    ax.bar(x, lat_vals, w, label="All-Latin", color="#e07a5f")
    ax.bar(x + w, swp_vals, w, label="Swapped", color="#81b29a")
    ax.set_ylim(0.65, 1.03)
    ax.set_ylabel("Macro-F1 (mucs_blind)")
    ax.set_title("Script Robustness on mucs_blind (n = 46,711 tokens)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_script_interventions.png", dpi=300)
    plt.close(fig)

    # Figure 2: Acoustic Probe A1 Layer Sweep (Dev) & Context Ablation (Blind)
    layers = [6, 12, 18, 24]
    lr_means, mlp_means = [], []
    for L in layers:
        d = json.loads(Path(f"results/phase4/a1_dev_layer{L}.json").read_text(encoding="utf-8"))
        lr_means.append(sum(r["macro_f1"] for r in d["lr"]) / len(d["lr"]))
        mlp_means.append(sum(r["macro_f1"] for r in d["mlp"]) / len(d["mlp"]))
    blind = json.loads(Path("results/phase5/clean_blind_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.6))
    ax1.plot(layers, mlp_means, marker="o", lw=2, label="MLP (3-seed mean)", color="#2b5c8f")
    ax1.plot(layers, lr_means, marker="s", lw=2, ls="--", label="Logistic Reg.", color="#e07a5f")
    ax1.axhline(0.80, color="gray", ls=":", lw=1, label="Gate G3 (0.80)")
    ax1.set_xticks(layers)
    ax1.set_ylim(0.75, 0.92)
    ax1.set_xlabel("XLS-R-300M Layer")
    ax1.set_ylabel("Macro-F1 (core_dev)")
    ax1.set_title("(a) Layer Sweep (core_dev)")
    ax1.legend(frameon=False, fontsize=8)

    ctx_labels = ["Full-Utt\n(MLP)", "Isolated\n(MLP)", "Full-Utt\n(LR)", "Isolated\n(LR)"]
    ap = blind["acoustic_probe"]
    ctx_vals = [
        ap["full_utterance"]["mlp"]["macro_f1"],
        ap["isolated_word"]["mlp"]["macro_f1"],
        ap["full_utterance"]["lr"]["macro_f1"],
        ap["isolated_word"]["lr"]["macro_f1"],
    ]
    colors = ["#2b5c8f", "#e07a5f", "#3d7ea6", "#f2a68d"]
    bars = ax2.bar(ctx_labels, ctx_vals, color=colors, width=0.55)
    ax2.set_ylim(0.60, 0.98)
    ax2.set_ylabel("Macro-F1 (mucs_blind)")
    ax2.set_title("(b) Context Ablation (Layer 18, blind)")
    ax2.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_acoustic_ablation.png", dpi=300)
    plt.close(fig)

    # Figure 3: Natural Script Mismatch (COMI-LINGUA) & Whisper ASR Downstream LID
    cl = json.loads(Path("results/phase5/comi_lingua_test_strata.json").read_text(encoding="utf-8"))
    wh_p = Path("results/phase5/whisper_auto_eval.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))

    cats = ["T0\n(Rule)", "T1\n(TF-IDF)", "T3\n(Rand)", "XLM-R\n(Nat)", "XLM-R\n(Rand)"]
    mismatch_f1 = [
        cl["script_mismatched_combined"]["t0"]["macro_f1"],
        cl["script_mismatched_combined"]["t1"]["macro_f1"],
        cl["script_mismatched_combined"]["t3"]["macro_f1"],
        xlmr["natural_trained"]["comi_lingua_test"]["script_mismatched_combined"]["macro_f1"],
        xlmr["script_randomised"]["comi_lingua_test"]["script_mismatched_combined"]["macro_f1"],
    ]
    b1 = ax1.bar(cats, mismatch_f1, color=["#999999", "#e07a5f", "#2b5c8f", "#81b29a", "#3d405b"], width=0.55)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Macro-F1")
    ax1.set_title("(a) COMI-LINGUA Script-Mismatched (n=16,734)")
    ax1.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)

    if wh_p.exists():
        wh = json.loads(wh_p.read_text(encoding="utf-8"))["blind"]
        ml = wh["matched_lid"]
        w_cats = ["T0\n(Rule)", "T1\n(TF-IDF)", "T3\n(Rand)"]
        w_vals = [ml["t0"]["macro_f1"], ml["t1"]["macro_f1"], ml["t3"]["macro_f1"]]
        b2 = ax2.bar(w_cats, w_vals, color=["#999999", "#e07a5f", "#2b5c8f"], width=0.5)
        ax2.set_ylim(0.65, 1.02)
        ax2.set_ylabel("Macro-F1 (Matched ASR Words)")
        ax2.set_title(f"(b) Whisper-medium Auto (blind, n={ml['n_matched']})")
        ax2.bar_label(b2, fmt="%.4f", fontsize=8, padding=2)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_natural_mismatch_and_whisper.png", dpi=300)
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
