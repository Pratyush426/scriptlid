# ScriptLID: Language or Script? Word-Level Language Identification in Hindi–English Code-Switched Speech

Reproducible research codebase and manuscript for isolating **language identification** from **Unicode script identification** in Hindi–English (Hinglish) code-switched speech.

## Key Findings (`mucs_blind`: 4,026 utterances, 35 lectures, 46,711 text / 46,707 aligned tokens)

| Model / Condition | Macro-F1 | 95% Cluster CI | Recall EN | SDR (vs. Natural) |
|---|---|---|---|---|
| `T0` Script Rule (Natural / All-Latin) | 1.0000 / 0.2467 | — | 1.0000 / 1.0000 | — |
| `T1` TF-IDF+LR (Natural / All-Latin / Swapped) | 0.9957 / 0.8122 / 0.7419 | [.994,.997] / [.804,.819] | 0.9948 / 0.9777 / 0.8293 | 0.1800 / 0.2457 |
| `T3` Script-Randomised TF-IDF+LR (Nat / All-Lat / Swap) | 0.9919 / 0.9813 / 0.9802 | [.990,.994] / [.979,.984] | 0.9867 / 0.9856 / 0.9820 | 0.0112 / 0.0140 |
| `XLM-R-base` (Natural / All-Latin / Swapped) | 0.9959 / 0.9715 / 0.9679 | — | 0.9957 / 0.9380 / 0.9306 | 0.0255 / 0.0288 |
| `XLM-R-base` Script-Randomised (Nat / All-Lat / Swap) | 0.9904 / 0.9826 / 0.9827 | — | 0.9818 / 0.9618 / 0.9629 | 0.0112 / 0.0122 |
| `A1` XLS-R-300M L18 MLP (Full-Utterance) | 0.9171 | [0.9120, 0.9223] | 0.8769 | — |
| `A1` XLS-R-300M L18 MLP (Isolated-Word) | 0.7481 | [0.7371, 0.7592] | 0.5967 | — |

- **Real Whisper ASR (`openai/whisper-medium`, `language=auto`, `n = 43,006` matched blind words):** Whisper transcribes **73.96%** of English words in Devanagari (`75.30%` on `dev`), collapsing `T0` to **0.6064** (`recall_en = 0.2604`) and `T1` to **0.8457** (`recall_en = 0.6636`), while `T3` lifts English recall to **0.7108** (`balanced_acc = 0.8270`).
- **Natural Script-Mismatch (`COMI-LINGUA` test, `16,734` script-mismatched tokens):** `T0 = 0.0000`, `T1 = 0.9118`, `T3 = 0.9167`, `XLM-R = 0.9381`.
- **Acoustic Context Leakage:** Removing surrounding utterance audio drops `A1` by **−16.90** Macro-F1 points (`p_holm < 0.001`).

## Repository Structure

```text
├── configs/
│   ├── phase1.yaml                 # Dataset URLs, licences, ECAPA clustering config
│   └── frozen_clean.yaml           # Frozen dev-selected hyperparameters prior to blind eval
├── src/
│   ├── data/                       # Downloads, overlap filtering, ECAPA speaker clustering, audits
│   ├── align/                      # Text normalisation, Devanagari-EN lexicon, MMS_FA forced alignment
│   ├── text/                       # T0/T1/T3 baselines, script interventions, XLM-R, Whisper ASR
│   ├── acoustic/                   # XLS-R-300M feature extraction & A1 layer probing
│   └── eval/                       # Metrics, cluster bootstrap + Holm-Bonferroni, tables & figures
├── paper/
│   ├── main.tex                    # Full 2-column LaTeX paper
│   ├── manuscript.md               # Full Markdown manuscript
│   ├── tables/tables.md            # Auto-generated Tables 1–10
│   └── figures/                    # High-resolution publication figures (PNG)
├── tests/                          # 17 unit & data-integrity tests
├── PRE_REGISTRATION.md             # Pre-registered hypotheses & gates
├── DECISIONS.md                    # Design decisions log
├── AI_DISCLOSURE.md                # AI assistance disclosure
└── LICENCES.md                     # Dataset & model licences
```

## Reproducing the Pipeline

1. **Install dependencies:**
   ```bash
   pip install -r requirements-phase1.txt
   pip install transformers accelerate soundfile joblib indic-transliteration matplotlib
   ```
2. **Phase 1 — Download, Overlap Filtering & Speaker-Disjoint Split:**
   ```bash
   python -m src.data.download_and_verify --extract --remove-archives
   python -m src.data.audit_mucs
   python -m src.data.filter_overlaps
   python -m src.data.cluster_speakers
   python -m src.data.build_core_split
   ```
3. **Phase 2–3 — Lexicon, Alignment & Text Models (`T0`, `T1`, `T3`):**
   ```bash
   python -m src.align.lexicon
   python -m src.text.baselines
   python -m src.text.script_randomised
   python -m src.text.script_intervention --split dev
   ```
4. **Phase 4–5 — GPU Extraction (`XLS-R`, `XLM-R`, `Whisper`) & Final Blind Evaluation:**
   ```bash
   python notebooks/run_gpu_colab.py --stage align
   python notebooks/run_gpu_colab.py --stage xlsr
   python -m src.acoustic.a1_xlsr_probe --mode train --train-npz cache/xlsr_train_full.npz --dev-npz cache/xlsr_dev_full.npz --layer 18 --results-dir results/phase4
   python -m src.text.transformer_lid --model-id xlm-roberta-base --epochs 2 --out-json results/phase5/xlmr_blind_summary.json
   python -m src.text.asr_whisper --split dev --model-id openai/whisper-medium --language auto --out-jsonl cache/whisper_dev_auto_clean.jsonl --summary-json results/phase5/whisper_dev_auto_clean.json
   python -m src.text.asr_whisper --split blind --model-id openai/whisper-medium --language auto --out-jsonl cache/whisper_blind_auto_clean.jsonl --summary-json results/phase5/whisper_blind_auto_clean.json
   ```
5. **Regenerate All Statistics, Tables & Figures:**
   ```bash
   python -m src.eval.clean_final_eval
   python -m src.eval.eval_comi_lingua_test
   python -m src.eval.eval_whisper_clean
   python -m src.eval.make_all_tables
   python -m src.eval.make_figures
   ```
6. **Run Tests:**
   ```bash
   python -m pytest -v
   ```

## Author & Disclosure
- **Author:** Pratyush (Final-Year B.Tech. ECE)
- **AI Assistance:** See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
- **Licences:** Code is open-source; datasets (`MUCS 2021` CC BY-SA 4.0, `COMI-LINGUA` CC BY 4.0) are governed by their respective licences ([LICENCES.md](LICENCES.md)).
