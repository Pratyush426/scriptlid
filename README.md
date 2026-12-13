# ScriptLID — Synthetic Script Swaps Overstate Script Augmentation in Hindi–English Word-Level Language Identification

> **A leak-free empirical study comparing synthetic script-swap interventions, human-style Hinglish romanisation, `COMI-LINGUA` naturally mismatched text, `Whisper-medium` ASR transcripts, and `XLS-R-300M` acoustic probing.**

**Author:** Pratyush (Sole Author, Final-Year B.Tech. Electronics and Communication Engineering)  
**Repository:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)  
**Paper & Tables:** [paper/main.pdf](paper/main.pdf) | [paper/main.tex](paper/main.tex) | [paper/manuscript.md](paper/manuscript.md) | [paper/tables/tables.md](paper/tables/tables.md)

---

## 1. Core Research Idea & Key Findings

In mixed-script Hindi–English (Hinglish) speech benchmarks like **MUCS 2021**, Hindi is transcribed in Devanagari and English in Latin, so a trivial Unicode script rule (`T0`) achieves **1.0000 Macro-F1** on `mucs_blind` by construction. In real ASR outputs (`openai/whisper-medium`, `language=auto`), **73.96%** of spoken English words on `mucs_blind` are transcribed in Devanagari, collapsing `T0` to **0.6064** Macro-F1 (English recall **0.2604**) and linear `TF-IDF+LR` (`T1`) to **0.8457**.

We test whether **script-randomised training** (`T3` / `XLM-R-Rand`, using `ITRANS` + a training-only `2,589`-entry lexicon) solves this failure across synthetic swaps, an unseen human-style Hinglish romaniser (`romanise_hinglish`), `16,734` naturally script-mismatched tokens in `COMI-LINGUA` (`4,996` test utterances from news, X, YouTube, and political/government channels), and `43,006` matched blind words from `Whisper-medium`.

**Three Central Empirical Findings:**
1. **Same-romaniser testing overstates script augmentation:** `T3` reaches **0.9813** on `ITRANS` (seen in training), but drops **−9.04** points to **0.8909** on unseen human-style Hinglish (`SDR = 9.54%`). For `xlm-roberta-base`, script randomisation improves `ITRANS` (`0.9688 → 0.9816`) yet **underperforms** plain `XLM-R` on unseen Hinglish (`0.9399` vs. `0.9486`) and naturally mismatched `COMI-LINGUA` (`0.9309` vs. `0.9444`).
2. **Real `Whisper` ASR vs. `COMI-LINGUA`:** On `Whisper` blind transcripts, `T3` improves English recall (`0.6636 → 0.7091`) without beating `T1` in Macro-F1 (`0.8396` vs. `0.8457`). On `COMI-LINGUA` mismatched tokens, plain `XLM-R` (**0.9444**) beats all other text models.
3. **Unconfounded Acoustic Probing (`XLS-R-300M`, oracle `MMS_FA` boundaries):** `A1` Layer 18 MLP achieves **0.9171** on full utterances and **0.8941** (`LR 0.8698`) when **trained and tested on isolated word clips**—proving `14.6` of an earlier `16.9`-point drop (`0.7481`) was train/test mismatch and the true utterance-context effect is **−2.30** points.

---

## 2. Summary Results (`mucs_blind`, `COMI-LINGUA`, `Whisper`)

### 2.1 Text & Acoustic Models on `mucs_blind` (`4,026` utts, `35` lectures, `46,711` text / `46,707` aligned words)

| Model | Natural F1 | All-Latin (`ITRANS`) | All-Latin (`Hinglish`) | Swapped (`Hinglish`) | SDR (`ITRANS` / `Hinglish`) |
|---|---|---|---|---|---|
| `T0` (Script Rule) | 1.0000 | 0.2467 | 0.2467 | — | — |
| `T1` (`TF-IDF+LR`) | 0.9957 | 0.8122 | 0.8268 | 0.7598 | — / 0.1641 |
| `T3` (`TF-IDF` Script-Rand) | 0.9902 | **0.9813** | **0.8909** | **0.8906** | 0.0112 / **0.0954** |
| `XLM-R-base` (Natural) | 0.9958 | 0.9688 | **0.9486** | **0.9489** | 0.0279 / **0.0457** |
| `XLM-R-base` (Script-Rand) | 0.9910 | **0.9816** | 0.9399 | 0.9428 | 0.0125 / 0.0504 |

| Acoustic Probe (`XLS-R-300M` Layer 18, Oracle `MMS_FA` Boundaries) | Macro-F1 (MLP) | Macro-F1 (LR) | Recall HI (MLP) | Recall EN (MLP) |
|---|---|---|---|---|
| `Full → Full` (`mucs_blind`, `n=46,707`) | **0.9171** `[.912, .922]` | 0.9022 | 0.9520 | 0.8769 |
| `Isolated → Isolated` (`mucs_blind`, unconfounded) | **0.8941** | 0.8698 | 0.9612 | 0.8037 |
| `Full → Isolated` (train/test mismatch control) | 0.7481 `[.737, .759]` | 0.6900 | 0.8809 | 0.5967 |

### 2.2 Real `COMI-LINGUA` Test & `Whisper-medium` (`auto`)

| Evaluation | Subset / Split | n | T0 F1 | T1 F1 | T3 F1 | XLM-R / Rand F1 |
|---|---|---|---|---|---|---|
| `COMI-LINGUA` Test | Overall | 97,908 | 0.8008 | 0.9651 | 0.9613 | **0.9785** / 0.9768 |
| `COMI-LINGUA` Test | Script-Mismatched | 16,734 | 0.0000 | 0.9118 | 0.9172 | **0.9444** / 0.9309 |
| `Whisper-medium` (`auto`) | `core_dev` (75.17% EN→Dev) | 7,132 | 0.5871 | **0.8160** | 0.8055 | — |
| `Whisper-medium` (`auto`) | `core_blind` (73.96% EN→Dev) | 43,006 | 0.6064 | **0.8457** | 0.8396 | — |

---

## 3. Literature Survey & References
- **MUCS 2021:** Diwan et al. (2021), *MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages* (Interspeech).
- **Transliterated Transcripts & Misalignment in MUCS:** Wiesner et al. (2021), *Training Hybrid Models on Noisy Transliterated Transcripts for Code-Switched Speech Recognition* (Interspeech).
- **Naturally Code-Mixed Text:** LingoIITGN (2024), *COMI-LINGUA* (`LID` config; news, X, YouTube, political/government channels).
- **Backbones & Tools:** `XLM-R` (Conneau et al., ACL 2020), `XLS-R-300M` (Babu et al., Interspeech 2022), `Whisper` (Radford et al., ICML 2023), `MMS_FA` (Pratap et al., JMLR 2024), `ECAPA-TDNN` (Desplanques et al., Interspeech 2020).

---

## 4. Limitations & Further Work
- `A1` relies on oracle `MMS_FA` forced-aligned word boundaries from reference transcripts; MUCS training timestamps have known noise (Wiesner et al., 2021) without re-segmentation; `core_dev` spans 6 recordings and `core_train` one merged ECAPA cluster (`spk_0005`).
- `boundary_audit_100.csv` (`human_midpoint_ok`) and `error_analysis_50.csv` (`error_category`) remain unfilled; `label_audit_500.csv` was AI-pre-annotated and spot-checked (`AI_DISCLOSURE.md`).
- **Future Work:** Run `XLM-R` / `XLM-R-Rand` on `Whisper` hypotheses, evaluate MUSAN noise/codec degradations (`src/degrade/corrupt.py`), and extend to additional code-switched language pairs.

---

## 5. Reproduction & Tests
```bash
pip install -r requirements-phase1.txt
pip install transformers accelerate soundfile joblib indic-transliteration matplotlib
python -m src.eval.make_all_tables
python -m src.eval.make_figures
python -m pytest -v
```
