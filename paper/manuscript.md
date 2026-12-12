# Language or Script? Word-Level Language Identification in Hindi–English Code-Switched Speech

**Author:** Pratyush (Sole Author, Final-Year B.Tech. ECE)  
**Code & Reproducibility:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)

---

## Abstract

Word-level language identification (LID) in Hindi–English (Hinglish) code-switched speech is commonly evaluated on mixed-script transcripts where Hindi is written in Devanagari and English in Latin. Under such conditions, text-based classifiers can achieve near-perfect accuracy simply by detecting Unicode script rather than language identity. We test this hypothesis through pre-registered, causal script-swap interventions (`natural`, `all-Devanagari`, `all-Latin`, and `swapped`, in both full-utterance and target-word-only modes) and compare text models against a frozen self-supervised acoustic probe (`XLS-R-300M`) on a strictly speaker-disjoint split of MUCS 2021 Hindi–English (`8,963` train, `612` dev, `4,026` blind utterances across `35` lectures) alongside `4,996` naturally script-mismatched utterances from `COMI-LINGUA` (`97,908` tokens). On `mucs_blind` (`46,711` text tokens), a strong character n-gram classifier (`T1`) drops from **0.9957** Macro-F1 (natural) to **0.8122** (all-Latin) and **0.6552** (target-word-only swapped), exhibiting an **18.00%** Script Dependence Rate (SDR; **24.57%** under full swap) and a **0.1835** Script Gap ($p_{\text{Holm}} < 0.001$). Script-randomised training (`T3`) reduces all-Latin SDR to **1.12%** (a 93.8% reduction) and restores all-Latin Macro-F1 to **0.9813** while losing only **0.38** Macro-F1 points on natural text (**0.9919**). On `COMI-LINGUA` test's `16,734` naturally script-mismatched tokens (`EN` in Devanagari and `HI` in Latin), `T3` improves Macro-F1 from **0.9118** to **0.9167**, while a rule-based script baseline (`T0`) scores **0.0000**. Without access to text or script, an `XLS-R-300M` Layer 18 MLP probe (`A1`) achieves **0.9171** Macro-F1 on `mucs_blind` (`46,707` aligned words), outperforming `T1` all-Latin by **+10.49** points, but drops to **0.7481** (**−16.90** points, $p_{\text{Holm}} < 0.001$) when surrounding utterance audio is removed—demonstrating that self-supervised acoustic word-level LID relies substantially on utterance-level context.

---

## 1. Introduction

Code-switching—alternating between two or more languages within a single utterance—is pervasive in Indian multilingual speech, particularly in Hindi–English (Hinglish) technical tutorials and conversational media. Accurate word-level Language Identification (LID) is an important prerequisite for downstream code-switched Automatic Speech Recognition (ASR), pronunciation modelling, and machine translation.

However, standard code-switched speech benchmarks such as MUCS 2021 (Diwan et al., 2021) transcribe Hindi words in Devanagari and English words in Latin. This creates a severe **script–language confound**: on `mucs_blind`, a trivial Unicode script heuristic (`T0`: Devanagari $\to$ `HI`, Latin $\to$ `EN`) achieves **1.0000** Macro-F1. While mixed-script reference transcripts make LID appear solved, real-world ASR hypotheses and user-generated Hinglish text frequently violate this convention—transcribing English loanwords in Devanagari (e.g., *फाइल* for *file*) or romanising Hindi into Latin (e.g., *mein*, *toh*).

In this work, we isolate **language identification** from **script identification** via four contributions:
1. **Speaker- and sentence-disjoint benchmark audit:** Using ECAPA-TDNN speaker clustering (`0.65` cosine distance threshold) and exact text/audio-hash deduplication, we construct speaker-disjoint `core_train` (`16.26 h`), `core_dev` (`1.22 h`), and `core_blind` (`6.24 h`) splits of MUCS 2021, and fix Devanagari-script English loanwords via a `2,882`-entry lexicon derived from `COMI-LINGUA` human annotations and `IndicATE`.
2. **Causal script-swap interventions (RQ1):** We evaluate text LID models across four script renderings (`natural`, `all_dev`, `all_lat`, `swapped`) in both full-utterance and target-word-only modes, quantifying **Script Dependence Rate (SDR)** and **Script Gap** ($\Delta_{\text{script}}$).
3. **Script-randomised training (RQ5):** We show that independent per-token script randomisation (`T3`, $p_{\text{swap}} = 0.5$) during training reduces all-Latin SDR on `mucs_blind` by **93.8%** (`18.00%` $\to$ `1.12%`) with negligible natural-script cost (`-0.38` Macro-F1 points), and improves accuracy on `16,734` naturally script-mismatched tokens in `COMI-LINGUA`.
4. **Acoustic probing & context ablation (RQ4):** We probe frozen `facebook/wav2vec2-xls-r-300m` representations across layers `{6, 12, 18, 24}` on `MMS_FA` forced-aligned word intervals (`46,707` blind words) and perform an **isolated-word context ablation**, revealing that XLS-R's high word-level LID accuracy (**0.9171**) depends heavily on surrounding utterance context (**0.7481** in isolation).

---

## 2. Related Work

- **Code-Switched Speech & Benchmarks:** The MUCS 2021 shared task (Diwan et al., 2021) established Hindi–English code-switched ASR benchmarks from Spoken Tutorials, while prior analyses noted utterance/speaker overlaps across train and test splits (Wiesner et al., 2021). `COMI-LINGUA` provides token-level human-annotated Hindi–English LID in the same Spoken Tutorial domain, explicitly capturing naturally occurring English-in-Devanagari and Hindi-in-Latin tokens.
- **Script Confounds in Text LID:** Character n-gram and contextual linear classifiers remain fast, strong baselines for word-level text LID, but standard mixed-script training encourages reliance on script-specific Unicode ranges rather than lexical or morphological cues.
- **Self-Supervised Acoustic Probing:** Multilingual self-supervised speech models such as `XLS-R-300M` encode phonetic and language-discriminative features in intermediate-to-upper transformer layers. However, pooling representations from full-utterance forward passes risks absorbing surrounding context rather than purely local word acoustics—motivating our isolated-word ablation.

---

## 3. Dataset Audit & Speaker-Disjoint Splits

### 3.1 MUCS 2021 Audit & Overlap Removal
Raw `MUCS` train (`52,825` utterances, `89.55 h`) and `MUCS` blind (`4,026` utterances, `6.24 h`, `35` lectures) were audited for text, audio-hash, and speaker overlap. Using `speechbrain/spkrec-ecapa-voxceleb` embeddings over `586` recordings at a conservative cosine distance threshold of `0.65`, we removed all `5` blind-speaker clusters (`41,427` utterances / `70.27 h`) and duplicate sentences from training. This yields strictly speaker- and text-disjoint splits:
- **Core Train:** `8,963` utterances (`16.2581 h`, conservative ECAPA-merged cluster `spk_0005`).
- **Core Dev:** `612` utterances (`1.2233 h`, `4` unseen speakers).
- **Core Blind:** `4,026` utterances (`6.2353 h`, `5` unseen speakers, `35` lectures).

*(Note: Because threshold `0.65` conservatively merged non-blind training recordings into `spk_0005` to prevent any blind-speaker leakage, `core_train` appears as `1` ECAPA cluster; generalisation is verified across `4` unseen dev speakers and `5` unseen blind speakers.)*

### 3.2 Label Audit & `COMI-LINGUA` Deduplication
A pre-fix stratified `500`-word audit (`Gate G1`) on `MUCS` yielded `0.8825` overall script-vs-gold agreement (`15` `OTHER` tokens excluded; `485` binary tokens), failing the `>= 0.97` threshold solely because `55` English-in-Devanagari tokens had `0.0` script agreement. To correct Devanagari-script English loanwords systematically, we constructed `en_in_dev_lexicon.json` (`2,882` entries: `2,651` from `COMI-LINGUA` human majority-vote annotations and `231` from `IndicATE`), correcting `7,331` tokens in `core_train` and `169` in `core_dev`. `COMI-LINGUA` (`LID` config) was deduplicated against MUCS test/blind splits, retaining `26,239` train and `4,996` test utterances (`97,908` binary `HI`/`EN` test tokens, including `6,021` `EN_in_Devanagari` and `10,713` `HI_in_Latin`).

---

## 4. Methodology & Pre-Registered Hypotheses

### 4.1 Formal Metrics
Let $W = \{w_1, \dots, w_N\}$ be binary evaluation tokens ($y_i \in \{\text{HI}, \text{EN}\}$, excluding `OTHER`). Under script rendering $r \in \{\text{nat}, \text{dev}, \text{lat}, \text{swap}\}$:
- **Script Dependence Rate (SDR):** $\text{SDR} = \frac{1}{N}\sum_{i=1}^N \mathbb{I}[\hat{y}_i(\text{nat}) \neq \hat{y}_i(r)]$, reported overall and directionally ($\text{SDR}_{\text{EN}\to\text{Dev}}$, $\text{SDR}_{\text{HI}\to\text{Lat}}$).
- **Script Gap:** $\Delta_{\text{script}} = \text{MacroF1}(\text{nat}) - \text{MacroF1}(r)$.

### 4.2 Models
- **`T0` (Script Rule):** Predicts `HI` if `word_script(w) == Devanagari`, else `EN`.
- **`T1` (Text Baseline):** Character n-gram TF-IDF (`2–5` chars on target word, `2–4` chars on previous/next context words; weights `1.0 / 0.4 / 0.4`) with class-balanced Logistic Regression ($C=2.0$), trained on `COMI-LINGUA` train (`26,239` utterances).
- **`T3` (Script-Randomised `T1`):** Identical architecture trained on `COMI-LINGUA` train where each token is independently script-flipped (`Devanagari` $\leftrightarrow$ ITRANS `Latin`, or `Latin` $\to$ `Devanagari` via `en_in_dev_lexicon.json`) with probability $p_{\text{swap}} = 0.5$.
- **`A1` (Acoustic Probe):** Frozen `facebook/wav2vec2-xls-r-300m` hidden states mean-pooled over `MMS_FA` forced-aligned word intervals (`105,883` train words, `7,692` dev words, `46,707` blind words), classified via standardised Logistic Regression and a 1-hidden-layer MLP (`256` units, early stopping) across seeds `{42, 43, 44}`.

### 4.3 Pre-Registered Gates, Hypotheses, & Statistical Protocol
- **Gate G3 (Dev `A1` $\ge 0.80$ Macro-F1)** and **Gate G4 (Dev Romanised `T1` $\ge 0.85$ Macro-F1)** were verified on `core_dev` before freezing [frozen_clean.yaml](file:///d:/projects/aaaaa/configs/frozen_clean.yaml) and touching `mucs_blind`.
- **Pre-registered clean-scope hypotheses on `mucs_blind`:**
  - **H1:** `T1` exhibits $\text{SDR} \ge 10\%$.
  - **H2:** `T3` at least halves $\text{SDR}$ relative to `T1` with natural-script Macro-F1 loss $\le 2.0$ points.
  - **RQ4 Context Ablation:** Compare `A1` extracted from full-utterance audio vs. isolated word audio clips (`--isolated`).
- All primary comparisons use **lecture-level cluster bootstrap** (`1,000` resamples over `35` lectures, seed `42`) for 95% CIs and **Holm–Bonferroni** step-down correction ($\alpha = 0.05$). *(Whisper ASR and MUSAN degradation experiments from the full protocol were explicitly scoped out of v1 and deferred to v2.)*

---

## 5. Results & Analysis

### 5.1 Dev Validation & Gate Selection
On `core_dev`, `T1` trained on script-neutral romanised text achieved **0.9855** Macro-F1, passing **Gate G4** ($\ge 0.85$). For `A1`, XLS-R Layer 18 MLP achieved **0.8843** mean Macro-F1 in Kaggle extraction (`0.8737` mean / `0.8779` seed 42 locally; LR `0.8678`), passing **Gate G3** ($\ge 0.80$) and was frozen prior to blind evaluation.

### 5.2 Blind Evaluation: Text Script Dependence & Mitigation (H1 & H2)
Table 1 summarises the primary `mucs_blind` results (`4,026` utterances, `35` lectures, `46,711` text tokens, `46,707` aligned words).

| Model / Condition | Macro-F1 | 95% Cluster CI | Bal-Acc | Recall HI | Recall EN |
|---|---|---|---|---|---|
| `T0` Natural | 1.0000 | — | 1.0000 | 1.0000 | 1.0000 |
| `T0` All-Latin | 0.2467 | — | 0.5000 | 0.0000 | 1.0000 |
| `T1` Natural | 0.9957 | [0.9943, 0.9970] | 0.9959 | 0.9969 | 0.9948 |
| `T1` All-Latin | 0.8122 | [0.8043, 0.8192] | 0.8591 | 0.7404 | 0.9777 |
| `T1` Swapped | 0.7419 | — | 0.7728 | 0.7163 | 0.8293 |
| `T3` Natural | 0.9919 | [0.9897, 0.9938] | 0.9913 | 0.9959 | 0.9867 |
| `T3` All-Latin | 0.9813 | [0.9788, 0.9835] | 0.9840 | 0.9824 | 0.9856 |
| `T3` Swapped | 0.9802 | — | 0.9824 | 0.9828 | 0.9820 |
| `A1` (XLS-R L18 MLP, Full-utt) | 0.9171 | [0.9120, 0.9223] | 0.9145 | 0.9520 | 0.8769 |
| `A1` (XLS-R L18 MLP, Isolated) | 0.7481 | [0.7371, 0.7592] | 0.7388 | 0.8809 | 0.5967 |

- **H1 Confirmed:** `T1` suffers an **18.35-point** Macro-F1 drop under all-Latin rendering (`[0.1766, 0.1912]`, $p_{\text{Holm}} = 0.0$) with **SDR = 0.1800** (`[0.1732, 0.1876]`, `25.94%` of Hindi words flip to `EN`). Under target-word-only all-Latin / swapped interventions, `T1` collapses further to **0.6618** (`SDR = 0.3347`) and **0.6552** (`SDR = 0.3420`), where `49.77%` of Hindi words flip.
- **H2 Confirmed:** `T3` reduces all-Latin SDR to **0.0112** (`[0.0098, 0.0126]`, a **93.8% reduction**, difference `0.1689`, $p_{\text{Holm}} = 0.0$) and swapped SDR to **0.0140**, while boosting all-Latin Macro-F1 by **+0.1691** (`[0.1626, 0.1766]`, $p_{\text{Holm}} = 0.0$) at a natural-script cost of only **0.0038** (`[0.0028, 0.0054]`).

### 5.3 Natural Script-Mismatch Evaluation on `COMI-LINGUA` Test
To verify that these findings hold on **naturally occurring** (non-synthetic) script-mismatched tokens, we evaluated `T0`, `T1`, and `T3` on `COMI-LINGUA` test (`4,996` utterances, `97,908` tokens), which contains `16,734` (`17.1%`) naturally script-mismatched tokens (`6,021` `EN_in_Devanagari`, `10,713` `HI_in_Latin`):
- **Overall Macro-F1:** `T0 = 0.8008`, `T1 = 0.9651`, `T3 = 0.9613`.
- **Script-Mismatched Combined (`n = 16,734`):** `T0 = 0.0000`, `T1 = 0.9118`, **`T3 = 0.9167`** (`EN_in_Devanagari`: `0.9434` $\to$ `0.9495`; `HI_in_Latin`: `0.9019` $\to$ `0.9056`).
Thus, even when trained on a corpus containing some natural romanisation, `T3` improves accuracy on real-world script-mismatched tokens while eliminating catastrophic collapse under systematic romanisation.

### 5.4 Acoustic Probe & Context Ablation (RQ4)
Without any text or script input, `A1` (XLS-R Layer 18 MLP) reaches **0.9171** Macro-F1 (`[0.9120, 0.9223]`; LR **0.9022**) on `mucs_blind`, outperforming `T1` all-Latin (**0.8122**) by **+10.49** points. However, when evaluated on **isolated word audio** instead of full utterances, `A1` drops by **−0.1690** Macro-F1 (`[0.1590, 0.1790]`, $p_{\text{Holm}} = 0.0$) to **0.7481** (LR **0.6900**), with English recall falling from **0.8769** to **0.5967** (`0.8261` $\to$ `0.4840` on `core_dev`). Qualitative inspection of `50` sampled dev errors confirms that `T1` all-Latin frequently misclassifies short Hindi function words (*में*, *तो*) and Devanagari-transliterated English loanwords (*फाइल*), which `T3` resolves.

---

## 6. Limitations & Disclosure

1. **Clean-Only Scope (v1):** Real-world Whisper ASR decoding (`RQ2`/`RQ3`) and noisy/codec-degraded audio (`H3`/`H4`) were scoped out of v1 and deferred to v2; text interventions use reference words and `A1` uses forced-aligned clean audio.
2. **MUCS Natural Script Correlation:** On `mucs_blind`, `T0 = 1.0000`, reflecting 100% script-language alignment in MUCS reference transcripts; we addressed this by additionally evaluating on `COMI-LINGUA` test's `16,734` naturally script-mismatched tokens.
3. **Unfilled Human Sub-Audits & Single-Cluster Training:** Sampled `100`-word alignment (`boundary_audit_100.csv`) and `200`-word lexicon (`lexicon_audit_200.csv`) human scoring sheets remain unfilled and are not claimed as passed. `core_train` consists of a single conservative ECAPA cluster (`spk_0005`), though `A1` generalises to `5` unseen blind speakers.
4. **AI Assistance Disclosure:** An AI coding assistant (Antigravity / Gemini) assisted with pipeline implementation, debugging, and manuscript drafting under full author verification (`AI_DISCLOSURE.md`).

---

## References
- Diwan, A., Vaideeswaran, R., Shah, S., Singh, A., Raghavan, S., Khare, S., Unni, V., Vyas, S., Rajpurkar, A., Talukdar, S., et al. (2021). *MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages.* Proc. Interspeech 2021.
- Wiesner, M., et al. (2021). *Zero-shot / Overlap considerations in MUCS 2021.*
- Babu, A., Wang, C., Tjandra, A., Lakhotia, K., Xu, Q., Goyal, N., Singh, K., von Platen, P., Saraf, Y., Pino, J., et al. (2022). *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale.* Proc. Interspeech 2022.
- LingoIITGN (2024). *COMI-LINGUA: Code-Mixed Linguistic Annotations.* HuggingFace Datasets (`LingoIITGN/COMI-LINGUA`).
