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

    # Figure 1: Blind Script Interventions (ITRANS vs Unseen Hinglish)
    hg_path = Path("results/phase5/rq1_interventions_blind_hinglish.json")
    if not hg_path.exists():
        hg_path = Path("results/phase5/rq1_interventions_blind.json")
    rq1_hg = json.loads(hg_path.read_text(encoding="utf-8"))
    rq1_it = json.loads(Path("results/phase5/rq1_interventions_blind_itrans.json").read_text(encoding="utf-8"))
    xlmr = json.loads(Path("results/phase5/xlmr_blind_summary.json").read_text(encoding="utf-8"))

    models = ["T1\n(TF-IDF)", "T3\n(TF-IDF Rand)", "XLM-R\n(Natural)", "XLM-R\n(Rand)"]
    nat_vals = [
        rq1_hg["t1"]["full_natural"]["macro_f1"],
        rq1_hg["t3"]["full_natural"]["macro_f1"],
        xlmr["natural_trained"]["mucs_blind"]["natural"]["macro_f1"],
        xlmr["script_randomised"]["mucs_blind"]["natural"]["macro_f1"],
    ]
    it_vals = [
        rq1_it["t1"]["full_all_lat"]["metrics"]["macro_f1"],
        rq1_it["t3"]["full_all_lat"]["metrics"]["macro_f1"],
        xlmr["natural_trained"]["mucs_blind"]["all_latin_itrans"]["macro_f1"],
        xlmr["script_randomised"]["mucs_blind"]["all_latin_itrans"]["macro_f1"],
    ]
    hg_vals = [
        rq1_hg["t1"]["full_all_lat"]["metrics"]["macro_f1"],
        rq1_hg["t3"]["full_all_lat"]["metrics"]["macro_f1"],
        xlmr["natural_trained"]["mucs_blind"]["all_latin_hinglish"]["macro_f1"],
        xlmr["script_randomised"]["mucs_blind"]["all_latin_hinglish"]["macro_f1"],
    ]

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar(x - w, nat_vals, w, label="Natural", color="#2b5c8f")
    ax.bar(x, it_vals, w, label="All-Latin (ITRANS, train-seen)", color="#81b29a")
    ax.bar(x + w, hg_vals, w, label="All-Latin (Hinglish, unseen)", color="#e07a5f")
    ax.set_ylim(0.70, 1.03)
    ax.set_ylabel("Macro-F1 (mucs_blind)")
    ax.set_title("Same-Romaniser (ITRANS) vs. Unseen Hinglish on mucs_blind (n=46,711)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=8.5)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_script_interventions.png", dpi=300)
    plt.close(fig)

    # Figure 2: Acoustic Probe A1 Layer Sweep (Dev) & Unconfounded Context Ablation (Blind)
    layers = [6, 12, 18, 24]
    lr_means, mlp_means = [], []
    for L in layers:
        d = json.loads(Path(f"results/phase4/a1_dev_layer{L}.json").read_text(encoding="utf-8"))
        lr_means.append(sum(r["macro_f1"] for r in d["lr"]) / len(d["lr"]))
        mlp_means.append(sum(r["macro_f1"] for r in d["mlp"]) / len(d["mlp"]))
    blind = json.loads(Path("results/phase5/clean_blind_summary.json").read_text(encoding="utf-8"))
    iso_unc = json.loads(Path("results/phase5/a1_isolated_unconfounded.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ax1.plot(layers, mlp_means, marker="o", lw=2, label="MLP (3-seed mean)", color="#2b5c8f")
    ax1.plot(layers, lr_means, marker="s", lw=2, ls="--", label="Logistic Reg.", color="#e07a5f")
    ax1.set_xticks(layers)
    ax1.set_ylim(0.78, 0.91)
    ax1.set_xlabel("XLS-R-300M Layer")
    ax1.set_ylabel("Macro-F1 (core_dev)")
    ax1.set_title("(a) Layer Sweep (core_dev)")
    ax1.legend(frameon=False, fontsize=8)

    ctx_labels = ["Full->Full\n(MLP)", "Iso->Iso\n(MLP)", "Full->Iso\n(Mismatch)", "Full->Full\n(LR)", "Iso->Iso\n(LR)"]
    ap = blind["acoustic_probe"]
    ctx_vals = [
        ap["full_utterance"]["mlp"]["macro_f1"],
        iso_unc["mlp"]["macro_f1"],
        ap["isolated_word"]["mlp"]["macro_f1"],
        ap["full_utterance"]["lr"]["macro_f1"],
        iso_unc["lr"]["macro_f1"],
    ]
    colors = ["#2b5c8f", "#81b29a", "#e07a5f", "#3d7ea6", "#a3c9b8"]
    bars = ax2.bar(ctx_labels, ctx_vals, color=colors, width=0.58)
    ax2.set_ylim(0.65, 0.96)
    ax2.set_ylabel("Macro-F1 (mucs_blind)")
    ax2.set_title("(b) Unconfounded Context Ablation (L18, blind)")
    ax2.bar_label(bars, fmt="%.4f", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_acoustic_ablation.png", dpi=300)
    plt.close(fig)

    # Figure 3: Natural Script Mismatch (COMI-LINGUA) & Whisper ASR Downstream LID
    cl = json.loads(Path("results/phase5/comi_lingua_test_strata.json").read_text(encoding="utf-8"))
    wh = json.loads(Path("results/phase5/whisper_auto_eval.json").read_text(encoding="utf-8"))["blind"]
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
    ax1.set_title("(a) COMI-LINGUA Mismatched (n=16,734)")
    ax1.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)

    ml = wh["matched_lid"]
    w_cats = ["T0\n(Rule)", "T1\n(TF-IDF)", "T3\n(Rand)", "XLM-R\n(Nat)", "XLM-R\n(Rand)"]
    w_vals = [
        ml["t0"]["macro_f1"],
        ml["t1"]["macro_f1"],
        ml["t3"]["macro_f1"],
        xlmr["natural_trained"]["whisper_blind"]["macro_f1"],
        xlmr["script_randomised"]["whisper_blind"]["macro_f1"],
    ]
    w_errs = [
        0.0, 0.0, 0.0,
        xlmr["natural_trained_std"]["whisper_blind"]["macro_f1"],
        xlmr["script_randomised_std"]["whisper_blind"]["macro_f1"],
    ]
    b2 = ax2.bar(
        w_cats, w_vals, yerr=w_errs, capsize=3,
        color=["#999999", "#e07a5f", "#2b5c8f", "#81b29a", "#3d405b"], width=0.52,
    )
    ax2.set_ylim(0.50, 0.98)
    ax2.set_ylabel("Macro-F1 (Matched ASR Words)")
    ax2.set_title(f"(b) Whisper-medium Auto (blind, n={ml['n_matched']})")
    ax2.bar_label(b2, fmt="%.3f", fontsize=8, padding=4)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_natural_mismatch_and_whisper.png", dpi=300)
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
