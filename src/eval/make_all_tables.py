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

    out_md = paper_dir / "tables.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
