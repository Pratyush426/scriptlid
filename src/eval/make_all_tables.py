"""Regenerate all paper tables (Markdown & JSON) from cached results/ outputs."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    results_dir = Path("results")
    paper_dir = Path("paper/tables")
    paper_dir.mkdir(parents=True, exist_ok=True)

    lines = ["# Generated Paper Tables", ""]

    # Table 1: Data Audit Summary
    audit_p = results_dir / "phase1/mucs_audit_summary.json"
    split_p = results_dir / "phase1/speaker_split_summary.json"
    if audit_p.exists() and split_p.exists():
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        split = json.loads(split_p.read_text(encoding="utf-8"))
        lines.extend([
            "## Table 1: MUCS Data Audit & Speaker-Disjoint Core Split",
            "",
            "| Split | Utterances | Hours | Speakers |",
            "|---|---|---|---|",
            f"| Raw MUCS Train | {audit['mucs_train']['valid_utterances']} | {audit['mucs_train']['valid_hours']} | - |",
            f"| Raw MUCS Blind (HI-EN) | {audit['mucs_blind']['valid_utterances']} | {audit['mucs_blind']['valid_hours']} | {len(split['blind_speaker_clusters'])} |",
            f"| Core Train (unseen spk) | {split['core_train_utts']} | {split['core_train_hours']} | {len(split['core_train_speakers'])} |",
            f"| Core Dev (unseen spk) | {split['core_dev_utts']} | {split['core_dev_hours']} | {len(split['core_dev_speakers'])} |",
            f"| Core Blind | {split['blind_utts']} | {split['blind_hours']} | {len(split['blind_speaker_clusters'])} |",
            "",
        ])

    # Table 2: Gate G4 & Dev Summary
    t1_p = results_dir / "phase3/t0_t1_dev_gate_g4.json"
    t3_p = results_dir / "phase3/t3_dev.json"
    if t1_p.exists():
        t1 = json.loads(t1_p.read_text(encoding="utf-8"))
        lines.extend([
            "## Table 2: Text LID & Gate G4 (Core Dev)",
            "",
            "| Model | Natural Macro-F1 | All-Latin Macro-F1 | SDR | Script Gap |",
            "|---|---|---|---|---|",
            f"| T0 (Script Rule) | {t1['t0_natural']['macro_f1']} | - | - | - |",
            f"| T1 (Char n-gram + ctx) | {t1['t1_natural']['macro_f1']} | {t1['t1_all_latin_romanised']['macro_f1']} | {t1['t1_sdr_nat_vs_all_latin']['sdr']} | {t1['t1_sdr_nat_vs_all_latin']['script_gap']} |",
            f"| T1-Romanised (Gate G4) | - | {t1['gate_g4_romanised_t1']['macro_f1']} | - | - |",
        ])
        if t3_p.exists():
            t3 = json.loads(t3_p.read_text(encoding="utf-8"))
            lines.append(
                f"| T3 (Script-Randomised T1) | {t3['t3_natural']['macro_f1']} | {t3['t3_all_latin_romanised']['macro_f1']} | {t3['t3_sdr_nat_vs_all_latin']['sdr']} | {t3['t3_sdr_nat_vs_all_latin']['script_gap']} |"
            )
        lines.append("")

    # Table 3: Full RQ1 Intervention Breakdown (4 renderings x 2 scopes)
    rq1_p = results_dir / "phase4/rq1_interventions_dev.json"
    if rq1_p.exists():
        rq1 = json.loads(rq1_p.read_text(encoding="utf-8"))
        lines.extend([
            "## Table 3: RQ1 Script Interventions (Core Dev, n=7,804)",
            "",
            "| Model | Condition | Macro-F1 | SDR | SDR (EN->Dev) | SDR (HI->Lat) | Script Gap |",
            "|---|---|---|---|---|---|---|",
        ])
        for mname in ("t1", "t3"):
            m = rq1[mname]
            nat_f1 = m["full_natural"]["macro_f1"]
            lines.append(f"| {mname.upper()} | full_natural | {nat_f1} | 0.0 | 0.0 | 0.0 | 0.0 |")
            for cond in ("full_all_dev", "full_all_lat", "full_swapped", "target_only_all_dev", "target_only_all_lat", "target_only_swapped"):
                c = m[cond]
                f1 = c["metrics"]["macro_f1"]
                s = c["sdr_vs_natural"]
                lines.append(
                    f"| {mname.upper()} | {cond} | {f1} | {s['sdr']} | {s['sdr_en_to_dev']} | {s['sdr_hi_to_lat']} | {s['script_gap']} |"
                )
        lines.append("")

    # Table 4: Acoustic Probe A1 Layer Sweep & Context Ablation (Core Dev)
    layer_rows = []
    for L in (6, 12, 18, 24):
        lp = results_dir / f"phase4/a1_dev_layer{L}.json"
        if lp.exists():
            ld = json.loads(lp.read_text(encoding="utf-8"))
            lr_mean = sum(x["macro_f1"] for x in ld["lr"]) / len(ld["lr"])
            mlp_mean = sum(x["macro_f1"] for x in ld["mlp"]) / len(ld["mlp"])
            mlp_max = max(x["macro_f1"] for x in ld["mlp"])
            layer_rows.append((L, ld["lr"][0]["n"], lr_mean, mlp_mean, mlp_max))
    if layer_rows:
        lines.extend([
            "## Table 4: Acoustic Probe A1 (XLS-R-300M) Layer Sweep (Core Dev)",
            "",
            "| Layer | Words (n) | LR Macro-F1 (mean) | MLP Macro-F1 (mean) | MLP Macro-F1 (best seed) |",
            "|---|---|---|---|---|",
        ])
        for L, n_w, lr_m, mlp_m, mlp_x in layer_rows:
            lines.append(f"| {L} | {n_w} | {lr_m:.4f} | {mlp_m:.4f} | {mlp_x:.4f} |")
        lines.append("")

    abl_p = results_dir / "phase4/a1_dev_context_ablation.json"
    if abl_p.exists():
        abl = json.loads(abl_p.read_text(encoding="utf-8"))
        lines.extend([
            f"### A1 Layer {abl['layer']} Context Ablation (Core Dev)",
            "",
            "| Context Mode | LR Macro-F1 | MLP Macro-F1 | MLP Bal-Acc | Recall HI | Recall EN |",
            "|---|---|---|---|---|---|",
            f"| Full-utterance | {abl['full_utterance']['lr']['macro_f1']} | {abl['full_utterance']['mlp']['macro_f1']} | {abl['full_utterance']['mlp']['balanced_acc']} | {abl['full_utterance']['mlp']['recall_hi']} | {abl['full_utterance']['mlp']['recall_en']} |",
            f"| Isolated-word | {abl['isolated_word']['lr']['macro_f1']} | {abl['isolated_word']['mlp']['macro_f1']} | {abl['isolated_word']['mlp']['balanced_acc']} | {abl['isolated_word']['mlp']['recall_hi']} | {abl['isolated_word']['mlp']['recall_en']} |",
            f"| Delta (Full - Isolated) | {abl['delta_macro_f1_lr']} | {abl['delta_macro_f1_mlp']} | - | - | - |",
            "",
        ])

    # Table 5 & 7: Blind Final Summary & Hypothesis Tests
    blind_p = results_dir / "phase5/clean_blind_summary.json"
    if blind_p.exists():
        b = json.loads(blind_p.read_text(encoding="utf-8"))
        tm = b["text_metrics"]
        ap = b["acoustic_probe"]
        lines.extend([
            f"## Table 5: Final Blind Evaluation (utts={b['num_utts']}, lectures={b['num_lectures']}, text_n={b['n_tokens_text']}, aligned_n={b['n_tokens_aligned']})",
            "",
            "| Model / Condition | Macro-F1 | 95% Cluster CI | Bal-Acc | Recall HI | Recall EN |",
            "|---|---|---|---|---|---|",
            f"| T0 Natural | {tm['t0_natural']['macro_f1']} | - | {tm['t0_natural']['balanced_acc']} | {tm['t0_natural']['recall_hi']} | {tm['t0_natural']['recall_en']} |",
            f"| T0 All-Latin | {tm['t0_all_latin']['macro_f1']} | - | {tm['t0_all_latin']['balanced_acc']} | {tm['t0_all_latin']['recall_hi']} | {tm['t0_all_latin']['recall_en']} |",
            f"| T1 Natural | {tm['t1_natural']['macro_f1']} | [{tm['t1_natural']['ci_low']}, {tm['t1_natural']['ci_high']}] | {tm['t1_natural']['balanced_acc']} | {tm['t1_natural']['recall_hi']} | {tm['t1_natural']['recall_en']} |",
            f"| T1 All-Latin | {tm['t1_all_latin']['macro_f1']} | [{tm['t1_all_latin']['ci_low']}, {tm['t1_all_latin']['ci_high']}] | {tm['t1_all_latin']['balanced_acc']} | {tm['t1_all_latin']['recall_hi']} | {tm['t1_all_latin']['recall_en']} |",
            f"| T3 Natural | {tm['t3_natural']['macro_f1']} | [{tm['t3_natural']['ci_low']}, {tm['t3_natural']['ci_high']}] | {tm['t3_natural']['balanced_acc']} | {tm['t3_natural']['recall_hi']} | {tm['t3_natural']['recall_en']} |",
            f"| T3 All-Latin | {tm['t3_all_latin']['macro_f1']} | [{tm['t3_all_latin']['ci_low']}, {tm['t3_all_latin']['ci_high']}] | {tm['t3_all_latin']['balanced_acc']} | {tm['t3_all_latin']['recall_hi']} | {tm['t3_all_latin']['recall_en']} |",
            f"| A1 (XLS-R L{ap['layer']} MLP, Full-utt) | {ap['full_utterance']['mlp']['macro_f1']} | [{ap['full_utterance']['mlp']['ci_low']}, {ap['full_utterance']['mlp']['ci_high']}] | {ap['full_utterance']['mlp']['balanced_acc']} | {ap['full_utterance']['mlp']['recall_hi']} | {ap['full_utterance']['mlp']['recall_en']} |",
            f"| A1 (XLS-R L{ap['layer']} MLP, Iso-eval-only) | {ap['isolated_word']['mlp']['macro_f1']} | [{ap['isolated_word']['mlp']['ci_low']}, {ap['isolated_word']['mlp']['ci_high']}] | {ap['isolated_word']['mlp']['balanced_acc']} | {ap['isolated_word']['mlp']['recall_hi']} | {ap['isolated_word']['mlp']['recall_en']} |",
        ])
        iso_unc_p = results_dir / "phase5/a1_isolated_unconfounded.json"
        if iso_unc_p.exists():
            iu = json.loads(iso_unc_p.read_text(encoding="utf-8"))
            lines.append(
                f"| A1 (XLS-R L{iu['layer']} MLP, Iso-trained+eval) | {iu['mlp']['macro_f1']} | - | {iu['mlp']['balanced_acc']} | {iu['mlp']['recall_hi']} | {iu['mlp']['recall_en']} |"
            )
        lines.extend([
            "",
            "## Table 6: Blind Paired Comparisons & Holm-Bonferroni Correction",
            "",
            "| Comparison | Estimate | 95% Cluster CI | p_raw | p_holm | Reject (alpha=0.05) |",
            "|---|---|---|---|---|---|",
        ])
        pt = b["paired_tests"]
        hb = b["holm_bonferroni"]
        pairs = [
            ("T1 Script Gap (Nat - All-Lat)", pt["t1_script_gap_nat_minus_all_lat"], hb["H1_T1_script_gap_nat_vs_all_lat"]),
            ("T1 - T3 SDR (All-Lat)", pt["t1_minus_t3_sdr_all_lat"], hb["H2_SDR_reduction_all_lat_T1_vs_T3"]),
            ("T1 - T3 SDR (Swapped)", pt["t1_minus_t3_sdr_swapped"], hb["H2_SDR_reduction_swapped_T1_vs_T3"]),
            ("T3 - T1 Macro-F1 (All-Lat)", pt["t3_minus_t1_all_lat_f1"], hb["H2_MacroF1_gain_all_lat_T3_vs_T1"]),
            ("A1 Full - Isolated Macro-F1", pt["a1_full_minus_isolated_mlp_f1"], hb["RQ4_A1_context_ablation_full_vs_iso"]),
        ]
        for label, d, h in pairs:
            lines.append(f"| {label} | {d['estimate']} | [{d['ci_low']}, {d['ci_high']}] | {h['p_raw']} | {h['p_holm']} | {h['reject']} |")
        lines.append("")

    # Table 7: Blind RQ1 Intervention Breakdown (Hinglish)
    rq1_b = results_dir / "phase5/rq1_interventions_blind_hinglish.json"
    if not rq1_b.exists():
        rq1_b = results_dir / "phase5/rq1_interventions_blind.json"
    if rq1_b.exists():
        rq1 = json.loads(rq1_b.read_text(encoding="utf-8"))
        lines.extend([
            f"## Table 7: RQ1 Script Interventions (Core Blind, n={rq1['t1']['n_tokens']})",
            "",
            "| Model | Condition | Macro-F1 | SDR | SDR (EN->Dev) | SDR (HI->Lat) | Script Gap |",
            "|---|---|---|---|---|---|---|",
        ])
        for mname in ("t1", "t3"):
            m = rq1[mname]
            nat_f1 = m["full_natural"]["macro_f1"]
            lines.append(f"| {mname.upper()} | full_natural | {nat_f1} | 0.0 | 0.0 | 0.0 | 0.0 |")
            for cond in ("full_all_dev", "full_all_lat", "full_swapped", "target_only_all_dev", "target_only_all_lat", "target_only_swapped"):
                c = m[cond]
                f1 = c["metrics"]["macro_f1"]
                s = c["sdr_vs_natural"]
                lines.append(
                    f"| {mname.upper()} | {cond} | {f1} | {s['sdr']} | {s['sdr_en_to_dev']} | {s['sdr_hi_to_lat']} | {s['script_gap']} |"
                )
        lines.append("")

    # Table 8: COMI-LINGUA Natural Script-Mismatch Evaluation
    cl_p = results_dir / "phase5/comi_lingua_test_strata.json"
    if cl_p.exists():
        cl = json.loads(cl_p.read_text(encoding="utf-8"))
        lines.extend([
            f"## Table 8: COMI-LINGUA Natural Test Evaluation (utts={cl['num_utts']}, n={cl['n_tokens']})",
            "",
            "| Stratum / Subset | n | T0 | T1 | T3 |",
            "|---|---|---|---|---|",
            f"| Overall (Macro-F1) | {cl['n_tokens']} | {cl['overall']['t0']['macro_f1']} | {cl['overall']['t1']['macro_f1']} | {cl['overall']['t3']['macro_f1']} |",
            f"| Script-Mismatched Combined (Macro-F1) | {cl['script_mismatched_combined']['n']} | {cl['script_mismatched_combined']['t0']['macro_f1']} | {cl['script_mismatched_combined']['t1']['macro_f1']} | {cl['script_mismatched_combined']['t3']['macro_f1']} |",
            f"| HI in Devanagari (Acc) | {cl['by_stratum']['HI_in_Devanagari']['n']} | {cl['by_stratum']['HI_in_Devanagari']['t0_acc']} | {cl['by_stratum']['HI_in_Devanagari']['t1_acc']} | {cl['by_stratum']['HI_in_Devanagari']['t3_acc']} |",
            f"| EN in Latin (Acc) | {cl['by_stratum']['EN_in_Latin']['n']} | {cl['by_stratum']['EN_in_Latin']['t0_acc']} | {cl['by_stratum']['EN_in_Latin']['t1_acc']} | {cl['by_stratum']['EN_in_Latin']['t3_acc']} |",
            f"| EN in Devanagari (Acc) | {cl['by_stratum']['EN_in_Devanagari']['n']} | {cl['by_stratum']['EN_in_Devanagari']['t0_acc']} | {cl['by_stratum']['EN_in_Devanagari']['t1_acc']} | {cl['by_stratum']['EN_in_Devanagari']['t3_acc']} |",
            f"| HI in Latin (Acc) | {cl['by_stratum']['HI_in_Latin']['n']} | {cl['by_stratum']['HI_in_Latin']['t0_acc']} | {cl['by_stratum']['HI_in_Latin']['t1_acc']} | {cl['by_stratum']['HI_in_Latin']['t3_acc']} |",
            "",
        ])

    # Table 9: XLM-R-base Natural vs Script-Randomised (3-seed mean ± std)
    xlmr_p = results_dir / "phase5/xlmr_blind_summary.json"
    xr = json.loads(xlmr_p.read_text(encoding="utf-8")) if xlmr_p.exists() else None
    if xr is not None:
        seeds_str = ",".join(str(s) for s in xr.get("seeds", [42]))
        lines.extend([
            f"## Table 9: Transformer Baseline ({xr['model_id']}, {xr['epochs']} epochs, seeds={seeds_str})",
            "",
            "| Training | MUCS Nat F1 | MUCS Hinglish F1 | MUCS ITRANS F1 | MUCS Swap-HG F1 | SDR (Hinglish) | COMI Overall F1 | COMI Mismatch F1 | Whisper Blind F1 |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for key, std_key, label in (
            ("natural_trained", "natural_trained_std", "XLM-R Natural"),
            ("script_randomised", "script_randomised_std", "XLM-R Script-Rand"),
        ):
            mb = xr[key]["mucs_blind"]
            ct = xr[key]["comi_lingua_test"]
            wb = xr[key].get("whisper_blind", {})
            sd = xr.get(std_key, {})
            mb_s = sd.get("mucs_blind", {})
            ct_s = sd.get("comi_lingua_test", {})
            wb_s = sd.get("whisper_blind", {})

            def _fmt(v: float | str, s: float | None) -> str:
                if isinstance(v, (int, float)) and isinstance(s, (int, float)) and s > 0:
                    return f"{v:.4f} ± {s:.4f}"
                return f"{v:.4f}" if isinstance(v, (int, float)) else str(v)

            lines.append(
                f"| {label} | {_fmt(mb['natural']['macro_f1'], mb_s.get('natural', {}).get('macro_f1'))} "
                f"| {_fmt(mb['all_latin_hinglish']['macro_f1'], mb_s.get('all_latin_hinglish', {}).get('macro_f1'))} "
                f"| {_fmt(mb['all_latin_itrans']['macro_f1'], mb_s.get('all_latin_itrans', {}).get('macro_f1'))} "
                f"| {_fmt(mb['swapped_hinglish']['macro_f1'], mb_s.get('swapped_hinglish', {}).get('macro_f1'))} "
                f"| {_fmt(mb['sdr_nat_vs_all_latin_hinglish']['sdr'], mb_s.get('sdr_nat_vs_all_latin_hinglish', {}).get('sdr'))} "
                f"| {_fmt(ct['overall']['macro_f1'], ct_s.get('overall', {}).get('macro_f1'))} "
                f"| {_fmt(ct['script_mismatched_combined']['macro_f1'], ct_s.get('script_mismatched_combined', {}).get('macro_f1'))} "
                f"| {_fmt(wb.get('macro_f1', '-'), wb_s.get('macro_f1'))} |"
            )
        lines.append("")

    # Table 10: Whisper-medium Auto ASR Script Policy & Downstream LID
    wh_p = results_dir / "phase5/whisper_auto_eval.json"
    if wh_p.exists():
        wh = json.loads(wh_p.read_text(encoding="utf-8"))
        lines.extend([
            "## Table 10: Whisper-medium (language=auto) ASR Script Policy & Downstream LID",
            "",
            "| Split | Utts | Matched Words | EN->Dev Rate | HI->Lat Rate | Del Rate | T0 F1 | T1 F1 | T3 F1 | XLM-R F1 | XLM-R-Rand F1 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ])
        for sp in ("dev", "blind"):
            if sp not in wh:
                continue
            d = wh[sp]
            pol = d["asr_script_policy"]
            ml = d["matched_lid"]
            wkey = f"whisper_{sp}"
            x_nat = f"{xr['natural_trained'][wkey]['macro_f1']:.4f} ± {xr['natural_trained_std'][wkey]['macro_f1']:.4f}" if (xr and wkey in xr["natural_trained"]) else "-"
            x_rnd = f"{xr['script_randomised'][wkey]['macro_f1']:.4f} ± {xr['script_randomised_std'][wkey]['macro_f1']:.4f}" if (xr and wkey in xr["script_randomised"]) else "-"
            lines.append(
                f"| {sp} | {d['num_utts']} | {ml['n_matched']} | {pol['en_in_dev_rate']} | {pol['hi_in_lat_rate']} | {pol['deletion_rate']} | {ml['t0']['macro_f1']} | {ml['t1']['macro_f1']} | {ml['t3']['macro_f1']} | {x_nat} | {x_rnd} |"
            )
        lines.append("")

    out_md = paper_dir / "tables.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
