# AI Assistance Disclosure Log

For venue disclosure (e.g., ICASSP / ACL / arXiv). Record all AI-assisted steps, verified outputs, and human decisions.

| Date | Phase | Tool / Model | Assistance Provided | Human Verification |
|---|---|---|---|---|
| 2026-12-11 | Phase 1 | Antigravity (Gemini 4 Hydrogen Medium) | Verified dataset/model licences and citation URLs; drafted Phase 1 download, audit, overlap, ECAPA speaker-clustering, and integrity-test scripts. | Verified locally (`5/5` pytest passing; exact row accounting checked). |
| 2026-12-11 | Phase 1 (G1) | Antigravity (Gemini 4 Hydrogen Medium) | AI-pre-annotated `results/phase1/label_audit_500.csv` (`gold_label_audit` and `stratum_note`) by inspecting all 161 unique Devanagari and 158 unique Latin tokens in context. | Spot-checked and approved by human author to proceed with Phase 2 lexicon fix. |
| 2026-12-12 | Phase 2–5 | Antigravity (Gemini 4 Hydrogen Medium) | Drafted and debugged forced-alignment, XLS-R probing (`a1_xlsr_probe.py`), script-swap intervention (`script_intervention.py`), clean blind evaluation (`clean_final_eval.py`), and table generation (`make_all_tables.py`) scripts. | Executed Kaggle GPU extraction and local CPU evaluations; verified all metrics in `results/` and `paper/tables/tables.md`, and `pytest` suite. |
