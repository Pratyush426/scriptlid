# Synthetic Script Swaps Overstate Script Augmentation in Hindi–English Word-Level Language Identification

**Author:** Pratyush (Final-Year B.Tech. ECE)  
**Code & Reproducibility:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)

---

## Abstract

Mixed-script Hindi–English (Hinglish) speech benchmarks such as MUCS 2021 transcribe Hindi in Devanagari and English in Latin, making a trivial Unicode script rule achieve **1.0000** Macro-F1 on `mucs_blind` by construction. When script conventions break—as in real `Whisper-medium` (`auto`) ASR outputs, where **73.96%** of spoken English words on `mucs_blind` are transcribed in Devanagari—script-based rules collapse (**0.6064** Macro-F1; English recall **0.2604**) and linear character $n$-gram classifiers (`T1`) degrade to **0.8457**. To test whether script-randomised training (`T3`) solves this failure, we evaluate `TF-IDF+LR` and `xlm-roberta-base` across (i) the same `ITRANS` romaniser used during training, (ii) an unseen human-style Hinglish romaniser, (iii) `16,734` naturally script-mismatched tokens in `COMI-LINGUA` (`4,996` test utterances), and (iv) `43,006` matched blind words from `Whisper-medium`. We find that **same-romaniser evaluation substantially overstates script augmentation**: `T3` reaches **0.9813** Macro-F1 on `ITRANS` but drops to **0.8909** on unseen Hinglish (`SDR = 9.54%`), while script-randomised `XLM-R` improves on `ITRANS` (`0.9688 → 0.9816`) yet **underperforms** un-randomised `XLM-R` on both unseen Hinglish (`0.9399` vs. `0.9486`) and naturally mismatched `COMI-LINGUA` (`0.9309` vs. `0.9444`). On `Whisper` blind transcripts, `T3` raises English recall (`0.6636 → 0.7091`) without beating `T1` in Macro-F1 (`0.8396` vs. `0.8457`). Finally, an `XLS-R-300M` Layer 18 acoustic probe using oracle `MMS_FA` word boundaries achieves **0.9171** Macro-F1 on full utterances and **0.8941** when both trained and tested on isolated word clips—showing that an earlier `-16.90`-point drop (`0.7481`) was largely train/test mismatch and the true utterance-context effect is **−2.30** points.

---

## 1. Introduction

Word-level Language Identification (LID) in Hindi–English (Hinglish) code-switched speech is an important component for multilingual ASR and downstream NLP. In standard benchmarks such as MUCS 2021 (Diwan et al., 2021), Hindi tokens are written in Devanagari and English tokens in Latin; indeed, on `mucs_blind`, a deterministic Unicode script heuristic (`T0`) achieves **1.0000** Macro-F1 by construction.

In real-world pipelines, however, script and language diverge. We show that `openai/whisper-medium` (`language=auto`, Radford et al., 2023) transcribes **73.96%** of spoken English words on `mucs_blind` in Devanagari, collapsing `T0` to **0.6064** Macro-F1. A natural remedy is **script-randomised training**: augmenting training text with transliterated tokens so classifiers ignore script. Yet our leak-free empirical evaluation reveals a cautionary finding: **synthetic swaps using the training romaniser (`ITRANS`) overstate what script augmentation achieves on unseen romanisation and real text.**

Our contributions are:
1. **Leak-free evaluation across synthetic and real script mismatches:** We pair a speaker- and sentence-disjoint split of MUCS 2021 (`4,026` blind utterances, `35` lectures) with `COMI-LINGUA` (`4,996` test utterances containing `16,734` naturally script-mismatched tokens) and real `Whisper-medium` ASR hypotheses (`43,006` matched blind words), fixing a prior lexicon leak so only training splits inform auxiliary vocabularies.
2. **Exposing same-romaniser evaluation bias:** We compare `TF-IDF+LR` (`T1`/`T3`) and `xlm-roberta-base` (`XLM-R`/`XLM-R-Rand`, Conneau et al., 2020) on both `ITRANS` (seen during training) and an unseen human-style Hinglish romaniser, showing that `T3` loses `+9.04` Macro-F1 points (`0.9813 → 0.8909`) and `XLM-R-Rand` falls behind plain `XLM-R` on unseen Hinglish and real `COMI-LINGUA`.
3. **Unconfounded acoustic probing:** Using `XLS-R-300M` (Babu et al., 2022) with oracle `MMS_FA` (Pratap et al., 2024) word boundaries, we separate train/test distribution mismatch (`0.7481`) from true utterance-context reliance (`0.9171` full-trained/full-tested vs. `0.8941` isolated-trained/isolated-tested).

---

## 2. Related Work

- **MUCS 2021 & Transliteration Noise:** Diwan et al. (2021) introduced the MUCS 2021 Hindi–English Spoken Tutorial ASR benchmark, editing blind references so English words appear in Latin. Wiesner et al. (2021) documented noisy transliterations and training timestamp misalignments in MUCS 2021 and used Transliterated WER to evaluate across inconsistent scripts.
- **Naturally Code-Mixed Text (`COMI-LINGUA`):** `COMI-LINGUA` (LingoIITGN, 2024) provides human-annotated token-level LID across **news portals, X, YouTube, and political/government channels** (a different domain from MUCS Spoken Tutorials), explicitly preserving English borrowings in Devanagari and romanised Hindi in Latin.
- **Self-Supervised Speech Probing:** `XLS-R-300M` (Babu et al., 2022) learns cross-lingual acoustic representations across transformer layers, which we probe at the word level under both full-utterance and matched isolated-word training.

---

## 3. Datasets, Audits & Splits

### 3.1 MUCS 2021 Speaker- and Text-Disjoint Split
From raw MUCS 2021 (`52,825` train utterances / `89.55 h`, `4,026` blind utterances / `6.24 h`, `35` lectures), we extracted `ECAPA-TDNN` (`speechbrain/spkrec-ecapa-voxceleb`, Desplanques et al., 2020) embeddings over `586` recordings (one representative segment per recording). At a conservative cosine distance threshold of `0.65`, we removed all `5` blind-speaker clusters (`41,427` utterances / `70.27 h`) and `1,823` text-overlapping utterances from training, leaving:
- **Core Train:** `8,963` utterances (`16.26 h`, merged cluster `spk_0005`).
- **Core Dev:** `612` utterances (`1.22 h`, `4` unseen speaker clusters across `6` recordings).
- **Core Blind:** `4,026` utterances (`6.24 h`, `5` unseen speaker clusters, `35` lectures).

### 3.2 Lexicon & Audit Records
A pre-fix `500`-word sample (`label_audit_500.csv`, AI-pre-annotated and spot-checked by the author) showed `0.8825` script-vs-gold agreement (`15` `OTHER` excluded), failing `>= 0.97` because `55` `EN_in_Devanagari` tokens had `0.0` script agreement. To correct training/dev Devanagari English loanwords without test leakage, we built `en_in_dev_lexicon.json` (`2,589` entries: `2,345` from `COMI-LINGUA` **train only** + `244` from `IndicATE` matched against `MUCS` train), correcting `7,329` tokens in `core_train` and `170` in `core_dev` (blind labels remain untouched). A manual `200`-entry audit (`lexicon_audit_200.csv` / `lexicon_audit_zero_reasons.csv`) found `125/200` (`62.5%`) exact `IndicATE` glosses, `58` noisy English transliterations, `11` form mismatches, and `6/200` (`3.0%`) wrong/ambiguous entries (`194/200 = 97.0%` `EN` label validity). `COMI-LINGUA` (`LID`) was deduplicated against MUCS test/blind, retaining `26,239` train and `4,996` test utterances (`97,908` binary `HI`/`EN` test tokens, including `6,021` `EN_in_Devanagari` and `10,713` `HI_in_Latin`).

---

## 4. Models, Interventions & Evaluation

- **Models:**
  - `T0`: Unicode script rule (`Devanagari -> HI`, else `EN`).
  - `T1`: Char $n$-gram TF-IDF (`2–5` target, `2–4` $\pm 1$ context) + balanced Logistic Regression ($C=2.0$) trained on `COMI-LINGUA` train.
  - `T3`: `T1` trained with per-token script randomisation ($p_{\text{swap}} = 0.5$) using `ITRANS` (`romanise_itran_clean`) and `en_in_dev_lexicon.json`.
  - `XLM-R` & `XLM-R-Rand`: `xlm-roberta-base` token classification (`2` epochs, `lr=3e-5`) trained on natural vs. script-randomised `COMI-LINGUA` train.
  - `A1`: Frozen `XLS-R-300M` Layer 18 hidden states mean-pooled over oracle `MMS_FA` forced-aligned word intervals (`105,883` train, `7,692` dev, `46,707` blind words), classified via standardised LR and 256-unit MLP (`3` seeds). Evaluated in both **Full $\to$ Full** and **Isolated $\to$ Isolated** regimes.
  - `Whisper`: `openai/whisper-medium` (`language=auto`, `beam_size=1`) aligned via Levenshtein distance on romanised forms.
- **Romanisers & Metrics:** Alongside `ITRANS` (which turns *में* $\to$ `mem`, *हम* $\to$ `hama`), we evaluate on an unseen human-style Hinglish romaniser (`romanise_hinglish`, via Harvard-Kyoto with final schwa deletion and nasal `n`: *में* $\to$ `men`, *हम* $\to$ `ham`, *और* $\to$ `aur`, *हैं* $\to$ `hain`). We report Macro-F1, Script Dependence Rate ($\text{SDR}$, fraction of predictions that flip relative to natural text), and lecture-cluster bootstrap 95% CIs (`1,000` resamples over `35` blind lectures).

---

## 5. Results & Analysis

### 5.1 Synthetic Same-Romaniser vs. Unseen Hinglish (`mucs_blind`, `n=46,711`)
![Same-Romaniser vs Unseen Hinglish](figures/fig1_script_interventions.png)

| Model | Natural F1 | All-Latin (`ITRANS`) | All-Latin (`Hinglish`) | Swapped (`Hinglish`) | SDR (`ITRANS` / `Hinglish`) |
|---|---|---|---|---|---|
| `T0` (Script Rule) | 1.0000 | 0.2467 | 0.2467 | — | — |
| `T1` (TF-IDF+LR) | 0.9957 | 0.8122 | 0.8268 | 0.7598 | — / 0.1641 |
| `T3` (TF-IDF Rand) | 0.9902 | **0.9813** | **0.8909** | **0.8906** | 0.0112 / **0.0954** |
| `XLM-R` (Natural) | 0.9958 | 0.9688 | **0.9486** | **0.9489** | 0.0279 / **0.0457** |
| `XLM-R-Rand` | 0.9910 | **0.9816** | 0.9399 | 0.9428 | 0.0125 / 0.0504 |

- **Same-romaniser testing overstates `T3`:** On `ITRANS` (seen in training), `T3` reaches `0.9813` (`SDR = 1.12%`). On unseen human-style Hinglish, `T3` drops by **−9.04** points to `0.8909` (`SDR = 9.54%`, `13.94%` Hindi flip rate).
- **Script randomisation hurts `XLM-R` out-of-distribution:** `XLM-R-Rand` improves on `ITRANS` (`0.9688 → 0.9816`) but **underperforms** plain `XLM-R` on unseen Hinglish (`0.9399` vs. `0.9486`, SDR `5.04%` vs. `4.57%`), and plain `XLM-R` outperforms `T3` (`0.9486` vs. `0.8909`).

### 5.2 Real `COMI-LINGUA` Mismatch & `Whisper-medium` ASR
![COMI-LINGUA & Whisper](figures/fig3_natural_mismatch_and_whisper.png)

| Evaluation | Subset / Split | n | T0 F1 | T1 F1 | T3 F1 | XLM-R F1 | XLM-R-Rand F1 |
|---|---|---|---|---|---|---|---|
| `COMI-LINGUA` Test | Overall | 97,908 | 0.8008 | 0.9651 | 0.9613 | **0.9785** | 0.9768 |
| `COMI-LINGUA` Test | Script-Mismatched | 16,734 | 0.0000 | 0.9118 | 0.9172 | **0.9444** | 0.9309 |
| `Whisper-medium` (`auto`) | `core_dev` (75.17% EN→Dev) | 7,132 | 0.5871 | **0.8160** | 0.8055 | — | — |
| `Whisper-medium` (`auto`) | `core_blind` (73.96% EN→Dev) | 43,006 | 0.6064 | **0.8457** | 0.8396 | — | — |

On real `COMI-LINGUA` mismatched tokens (`16,734` tokens), plain `XLM-R` (**0.9444**) beats both `XLM-R-Rand` (`0.9309`) and `T3` (`0.9172`). On `Whisper-medium` (`blind`), Whisper writes **73.96%** of English words in Devanagari (`7.93%` deletion rate), collapsing `T0` to `0.6064` (`recall_en = 0.2604`) while `T3` raises English recall (`0.6636 → 0.7091`) at a small Macro-F1 cost (`0.8396` vs. `0.8457`).

### 5.3 Unconfounded Acoustic Probing (`XLS-R-300M`, Oracle `MMS_FA` Boundaries)
![Unconfounded Acoustic Ablation](figures/fig2_acoustic_ablation.png)

On `mucs_blind` (`n = 46,707` aligned words), `A1` Layer 18 MLP trained and tested on full utterances achieves **0.9171** Macro-F1 (`[0.9120, 0.9223]`, LR `0.9022`). Testing that full-trained model on isolated word clips drops to `0.7481` (`-16.90` points). However, when **trained and tested on isolated word clips** (`train_isolated → blind_isolated`), `A1` Layer 18 MLP achieves **0.8941** Macro-F1 (`recall_hi = 0.9612`, `recall_en = 0.8037`; LR `0.8698`). Thus, `14.6` of the `16.9` points was train/test distribution mismatch, and the true utterance-context contribution is **2.30** Macro-F1 points.

---

## 6. Limitations
1. **Oracle Segmentation for `A1`:** `A1` uses `MMS_FA` forced-aligned word boundaries from reference transcripts rather than acoustic-only segmentation.
2. **MUCS Dataset Constraints:** Training timestamps in MUCS 2021 have known misalignment noise (Wiesner et al., 2021) that was not re-segmented; `core_dev` spans `6` recordings (`4` speaker clusters), and `core_train` is a single conservative ECAPA cluster (`spk_0005`).
3. **Unfilled Audit Columns & Deferred Work:** `boundary_audit_100.csv` (`human_midpoint_ok`) and `error_analysis_50.csv` (`error_category`) remain unfilled; `XLM-R` was not run on `Whisper` hypotheses, and MUSAN noise degradations are deferred to future work.
4. **AI Assistance Disclosure:** An AI coding assistant (Antigravity / Gemini) assisted with implementation, debugging, AI-pre-annotation of `label_audit_500.csv`, and manuscript drafting under author review (`AI_DISCLOSURE.md`).

---

## References
- Babu, A., et al. (2022). *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale.* Proc. Interspeech.
- Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale.* Proc. ACL.
- Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification.* Proc. Interspeech.
- Diwan, A., et al. (2021). *MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages.* Proc. Interspeech.
- LingoIITGN (2024). *COMI-LINGUA: Code-Mixed Linguistic Annotations.* HuggingFace Datasets.
- Pratap, V., et al. (2024). *Scaling Speech Technology to 1,000+ Languages.* JMLR (`MMS_FA`).
- Radford, A., et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision.* Proc. ICML (`Whisper`).
- Wiesner, M., et al. (2021). *Training Hybrid Models on Noisy Transliterated Transcripts for Code-Switched Speech Recognition.* Proc. Interspeech.
