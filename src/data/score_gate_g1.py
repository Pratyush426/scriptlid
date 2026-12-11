"""Phase 1 (Gate G1): Score the 500-word stratified human label audit."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def script_implied_label(script: str) -> str:
    return "HI" if script == "Devanagari" else "EN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Gate G1 from annotated label_audit_500.csv.")
    parser.add_argument("--audit-csv", type=Path, default=Path("results/phase1/label_audit_500.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("results/phase1/gate_g1_report.json"))
    args = parser.parse_args()

    with args.audit_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    unfilled = [r for r in rows if not r["gold_label_audit"].strip()]
    if unfilled:
        raise SystemExit(
            f"Gate G1 cannot be scored yet: {len(unfilled)}/{len(rows)} rows have empty gold_label_audit."
        )

    # Exclude OTHER from binary HI/EN script-agreement denominator (F5), but report its count
    other_rows = [r for r in rows if r["gold_label_audit"].strip().upper() == "OTHER"]
    eval_rows = [r for r in rows if r["gold_label_audit"].strip().upper() != "OTHER"]

    overall_agree = sum(
        1 for r in eval_rows if r["gold_label_audit"].strip().upper() == script_implied_label(r["script"])
    )
    overall_acc = overall_agree / len(eval_rows) if eval_rows else 0.0

    by_stratum: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in eval_rows:
        note = r.get("stratum_note", "").strip() or r["pre_stratum"]
        by_stratum[note].append(r)

    stratum_scores = {}
    for k, items in sorted(by_stratum.items()):
        agree = sum(1 for r in items if r["gold_label_audit"].strip().upper() == script_implied_label(r["script"]))
        stratum_scores[k] = {
            "n": len(items),
            "script_agreement": round(agree / len(items), 4),
        }

    report = {
        "total_sampled": len(rows),
        "other_excluded": len(other_rows),
        "evaluated_binary": len(eval_rows),
        "overall_script_agreement": round(overall_acc, 4),
        "gate_g1_overall_pass_ge_0.97": overall_acc >= 0.97,
        "by_stratum": stratum_scores,
    }
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
