# Synthetic Script Swaps Overstate Script Augmentation in Hindi–English Word-Level Language Identification

**Author:** Pratyush (Final-Year B.Tech. ECE)  
**Code & Reproducibility:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)

---

## Abstract

Mixed-script Hindi–English (Hinglish) speech benchmarks such as MUCS 2021 transcribe Hindi in Devanagari and English in Latin, allowing a deterministic Unicode script rule to achieve **1.0000** Macro-F1 on the blind test set by construction. When script conventions break—as in real `Whisper-medium` (`language=auto`) ASR hypotheses, where **73.96%** of spoken English words appear in Devanagari—script rules collapse (**0.6064** Macro-F1; English recall **0.2604**). Evaluating script-randomised training across the training romaniser (`ITRANS`), an unseen single-pass Hinglish romaniser, `16,734` naturally script-mismatched tokens in `COMI-LINGUA`, and `43,006` matched `Whisper` blind tokens reveals that **same-romaniser swaps overstate script augmentation**: a linear character $n$-gram model reaches **0.9814** Macro-F1 on `ITRANS` (94.8% Script Dependence Rate reduction) but drops to **0.8913** on unseen Hinglish (42.1% SDR reduction, failing our pre-registered 50% threshold) and trails the non-randomised baseline on `Whisper` blind (**0.8396** vs. **0.8457**). Across 3 seeds of `xlm-roberta-base`, script randomisation yields large gains on `ITRANS` ($0.9628 \pm 0.0121 \to 0.9839 \pm 0.0018$) but modest, within-variance gains on unseen Hinglish ($0.9306 \pm 0.0100 \to 0.9368 \pm 0.0011$), naturally mismatched `COMI-LINGUA` ($0.9402 \pm 0.0085 \to 0.9452 \pm 0.0077$), and `Whisper` blind ($0.8429 \pm 0.0217 \to 0.8600 \pm 0.0215$).

---

## 1. Datasets, Audits & Pre-Registration

- **MUCS 2021:** Speaker- and text-disjoint splits via `ECAPA-TDNN` (`0.65` cosine threshold): `core_train` (`8,963` utts, `16.26 h`, `spk_0005`), `core_dev` (`612` utts, `1.22 h`, `4` clusters / `6` recordings), and `core_blind` (`4,026` utts, `6.24 h`, `5` clusters / `35` lectures).
- **Training-only lexicon:** `2,589` entries (`2,345` `COMI-LINGUA` train + `244` `IndicATE` matched on MUCS train), correcting `7,329` train and `170` dev tokens. Of `200` audited entries, `175` remain in the final leak-free lexicon (`110/175` exact glosses). `label_audit_500.csv` was rule/AI-pre-annotated and spot-checked.
- **Pre-registered hypotheses (`PRE_REGISTRATION.md`):**
  - **H1** (`T1` $\text{SDR} \ge 0.10$ under all-Latin): **Supported** (`0.1800` ITRANS, `0.1639` Hinglish).
  - **H2** (script randomisation halves SDR with $\le 0.02$ natural F1 loss): **Supported on ITRANS** (`0.1800 -> 0.0093`) and swapped Hinglish, **failed on all-Latin Hinglish** (`0.1639 -> 0.0949`, 42.1% reduction).
  - **H3/H4** (audio degradation grid) and exploratory `XLS-R-300M` probing (`results/phase4/`) are scoped out of the main paper.

## 2. Main Results

All tables and figures are generated directly from `results/` via `src/eval/make_all_tables.py` (`paper/tables/tables.md`) and `src/eval/make_figures.py` (`paper/figures/`). See [paper/main.pdf](main.pdf) for the full 3-page manuscript.
