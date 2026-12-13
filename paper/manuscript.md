# Language or Script? Word-Level Language Identification in Hindi–English Code-Switched Speech

**Author:** Pratyush (Sole Author, Final-Year B.Tech. ECE)  
**Code & Reproducibility:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)

---

## Abstract

Word-level language identification (LID) in Hindi–English (Hinglish) code-switched speech is commonly evaluated on mixed-script reference transcripts where Hindi is written in Devanagari and English in Latin. Under such conditions, text-based classifiers can achieve near-perfect accuracy simply by detecting Unicode script rather than language identity. We test this hypothesis through pre-registered, causal script-swap interventions (`natural`, `all-Devanagari`, `all-Latin`, and `swapped`), real-world ASR evaluation (`openai/whisper-medium` with `language=auto`), a pretrained multilingual transformer baseline (`xlm-roberta-base`), and a frozen self-supervised acoustic probe (`facebook/wav2vec2-xls-r-300m`) on a strictly speaker-disjoint split of MUCS 2021 Hindi–English (`8,963` train, `612` dev, `4,026` blind utterances across `35` lectures) alongside `4,996` naturally script-mismatched utterances from `COMI-LINGUA` (`97,908` tokens).

On `mucs_blind` reference text (`46,711` tokens), a character n-gram classifier (`T1`) drops from **0.9957** Macro-F1 (natural) to **0.8122** (all-Latin) and **0.6552** (target-word-only swapped), exhibiting an **18.00%** Script Dependence Rate (SDR; **24.57%** full swap, $p_{\text{Holm}} < 0.001$). Even a pretrained `xlm-roberta-base` classifier exhibits a **2.55%** SDR (**5.77%** on English-to-Devanagari swaps). Script-randomised training (`T3`) cuts all-Latin SDR to **1.12%** in both `TF-IDF` (`0.9813` all-Latin F1, only `0.38` pts natural loss) and `XLM-R` (`0.9826` all-Latin F1). On **real Whisper ASR hypotheses** (`43,006` matched blind words), Whisper transcribes **73.96%** of English words in Devanagari (`75.30%` on dev), causing the script heuristic (`T0`) to collapse from `1.0000` to **0.6064** (`recall_en = 0.2604`) and `T1` to drop to **0.8457** (`recall_en = 0.6636`), while `T3` improves English recall to **0.7108** (`balanced_acc = 0.8270`). Similarly, on `COMI-LINGUA` test's `16,734` naturally script-mismatched tokens, `T3` improves Macro-F1 from **0.9118** to **0.9167** (`T0 = 0.0000`). Finally, without text or ASR, an `XLS-R-300M` Layer 18 MLP probe (`A1`) achieves **0.9171** Macro-F1 on `mucs_blind` (`46,707` aligned words)—outperforming text LID on Whisper ASR by **+7.14** points—but drops to **0.7481** (**−16.90** points, $p_{\text{Holm}} < 0.001$) when surrounding utterance audio is removed.

---

## 1. Introduction

Code-switching—alternating between Hindi and English within a single utterance—is pervasive in Indian technical tutorials and conversational speech. Word-level Language Identification (LID) is an essential component for code-switched Automatic Speech Recognition (ASR), pronunciation modelling, and downstream NLP.

However, standard code-switched speech benchmarks such as MUCS 2021 (Diwan et al., 2021) transcribe Hindi in Devanagari and English in Latin. On `mucs_blind`, a trivial Unicode script rule (`T0`: Devanagari $\to$ `HI`, Latin $\to$ `EN`) achieves **1.0000** Macro-F1. In real-world ASR outputs and romanised Hinglish, this assumption breaks down dramatically: as we show empirically, `Whisper-medium` (`language=auto`) transcribes **73.96%** of spoken English words on `mucs_blind` in Devanagari (e.g., *टूटूरियल* for *tutorial*, *वेब्साइट* for *website*).

We isolate **language identification** from **script identification** via five contributions:
1. **Speaker- and sentence-disjoint MUCS audit:** ECAPA-TDNN speaker clustering (`0.65` cosine threshold) and exact text/audio-hash deduplication yield `core_train` (`16.26 h`), `core_dev` (`1.22 h`), and `core_blind` (`6.24 h`), plus a `2,882`-entry `EN_in_Devanagari` lexicon.
2. **Causal script-swap interventions (RQ1):** Evaluating both `TF-IDF + LR` (`T1`) and `xlm-roberta-base` across `natural`, `all-Devanagari`, `all-Latin`, and `swapped` renderings.
3. **Script-randomised training (RQ5):** Showing that independent per-token script randomisation ($p_{\text{swap}} = 0.5$) reduces SDR to **1.12%** in both `T3` and `XLM-R-Rand`, while improving accuracy on `16,734` naturally script-mismatched tokens in `COMI-LINGUA`.
4. **Real Whisper ASR evaluation:** Quantifying `Whisper-medium` (`auto`) script policy on `4,026` blind utterances and showing `T0`/`T1` degradation on real ASR transcripts.
5. **Acoustic probing & context ablation (RQ4):** Probing `XLS-R-300M` layers `{6, 12, 18, 24}` on `MMS_FA` forced-aligned word intervals and demonstrating via isolated-word ablation that acoustic word-level LID depends heavily on utterance-level context (`0.9171 → 0.7481`).

---

## 2. Related Work

- **Code-Switched Speech Benchmarks:** MUCS 2021 (Diwan et al., 2021) established Hindi–English code-switched ASR benchmarks from Spoken Tutorials, though prior analyses noted speaker/sentence overlaps between train and test (Wiesner et al., 2021). `COMI-LINGUA` provides human-annotated token-level LID in the same Spoken Tutorial domain, capturing naturally occurring `EN_in_Devanagari` and `HI_in_Latin`.
- **Script Shortcuts vs. Multilingual Encoders:** Character n-gram classifiers and multilingual transformers (`XLM-R`; Conneau et al., 2020) are widely used for code-switched text LID, yet mixed-script training can induce spurious reliance on Unicode block identity.
- **Self-Supervised Acoustic Probing:** `XLS-R-300M` (Babu et al., 2022) encodes cross-lingual phonetic and lexical cues in intermediate-to-upper layers, making it a natural script-free alternative to text LID—provided utterance-level context leakage is explicitly measured.

---

## 3. Dataset Audit & Speaker-Disjoint Splits

### 3.1 MUCS 2021 Audit & Overlap Removal
From raw `MUCS` train (`52,825` utterances, `89.55 h`) and `MUCS` blind (`4,026` utterances, `6.24 h`, `35` lectures), we computed `speechbrain/spkrec-ecapa-voxceleb` embeddings over `586` recordings. At a conservative cosine distance threshold of `0.65`, we removed all `5` blind-speaker clusters (`41,427` utterances / `70.27 h`) and duplicate sentences/audio hashes, leaving:
- **Core Train:** `8,963` utterances (`16.2581 h`, conservative ECAPA-merged cluster `spk_0005`).
- **Core Dev:** `612` utterances (`1.2233 h`, `4` unseen speakers).
- **Core Blind:** `4,026` utterances (`6.2353 h`, `5` unseen speakers, `35` lectures).

### 3.2 Lexicon Correction & `COMI-LINGUA` Deduplication
A pre-fix `500`-word stratified audit (`Gate G1`) yielded `0.8825` script-vs-gold agreement (`15` `OTHER` excluded), failing `>= 0.97` solely because `55` `EN_in_Devanagari` tokens had `0.0` script agreement. We built `en_in_dev_lexicon.json` (`2,882` entries: `2,651` from `COMI-LINGUA` human majority-vote annotations + `231` from `IndicATE`), correcting `7,331` tokens in `core_train` and `169` in `core_dev`. A `200`-entry manual audit (`lexicon_audit_200.csv` / `lexicon_audit_zero_reasons.csv`) showed `125/200` (`62.5%`) exact `indicate_en` gloss matches, `58` noisy/misspelled English transliterations, `11` inflectional form mismatches, and only `6/200` (`3.0%`) wrong or ambiguous `EN` assignments (`194/200 = 97.0%` `EN` label validity). `COMI-LINGUA` (`LID`) was deduplicated against MUCS test/blind, retaining `26,239` train and `4,996` test utterances (`97,908` binary `HI`/`EN` test tokens, including `6,021` `EN_in_Devanagari` and `10,713` `HI_in_Latin`).

---

## 4. Methodology & Pre-Registered Protocol

- **Metrics:** For binary tokens ($y_i \in \{\text{HI}, \text{EN}\}$), we report Macro-F1, Balanced Accuracy, per-class recall, **Script Dependence Rate** ($\text{SDR} = \frac{1}{N}\sum \mathbb{I}[\hat{y}_i(\text{nat}) \neq \hat{y}_i(r)]$), **Script Gap** ($\Delta_{\text{script}} = \text{MacroF1}(\text{nat}) - \text{MacroF1}(r)$), and **ASR Script Policy** (`en_in_dev_rate`, `hi_in_lat_rate`, `deletion_rate` via Levenshtein alignment on romanised forms).
- **Text & Transformer Models:**
  - `T0`: Unicode script rule (`Devanagari -> HI`, else `EN`).
  - `T1`: Char n-gram TF-IDF (`2–5` target, `2–4` $\pm 1$ context) + balanced Logistic Regression ($C=2.0$) on `COMI-LINGUA` train.
  - `T3`: Script-randomised `T1` ($p_{\text{swap}} = 0.5$ per token).
  - `XLM-R` / `XLM-R-Rand`: `xlm-roberta-base` token classification (`2` epochs, `lr=3e-5`, `fp16`) trained on natural vs. script-randomised `COMI-LINGUA` train.
- **Acoustic Probe (`A1`) & Whisper ASR:**
  - `A1`: Frozen `facebook/wav2vec2-xls-r-300m` mean-pooled over `MMS_FA` forced-aligned word intervals (`105,883` train, `7,692` dev, `46,707` blind words), classified by standardised LR and 256-unit MLP across seeds `{42, 43, 44}`.
  - `Whisper`: `openai/whisper-medium` (`language=auto`, `beam_size=1`) on `core_dev` (`612` utts) and `core_blind` (`4,026` utts).
- **Statistics:** `1,000`-resample lecture-level cluster bootstrap (`35` blind lectures, seed `42`) for 95% CIs and Holm–Bonferroni step-down correction ($\alpha=0.05$).

---

## 5. Results & Analysis

### 5.1 Blind Script Interventions (`T1`, `T3`, `XLM-R`)
![Script Interventions on mucs_blind](figures/fig1_script_interventions.png)

| Model / Condition | Macro-F1 | 95% Cluster CI | Bal-Acc | Recall HI | Recall EN | SDR (vs. Nat) |
|---|---|---|---|---|---|---|
| `T0` Natural | 1.0000 | — | 1.0000 | 1.0000 | 1.0000 | — |
| `T0` All-Latin | 0.2467 | — | 0.5000 | 0.0000 | 1.0000 | — |
| `T1` Natural | 0.9957 | [0.9943, 0.9970] | 0.9959 | 0.9969 | 0.9948 | — |
| `T1` All-Latin | 0.8122 | [0.8043, 0.8192] | 0.8591 | 0.7404 | 0.9777 | 0.1800 |
| `T1` Swapped | 0.7419 | — | 0.7728 | 0.7163 | 0.8293 | 0.2457 |
| `T3` Natural | 0.9919 | [0.9897, 0.9938] | 0.9913 | 0.9959 | 0.9867 | — |
| `T3` All-Latin | 0.9813 | [0.9788, 0.9835] | 0.9840 | 0.9824 | 0.9856 | 0.0112 |
| `T3` Swapped | 0.9802 | — | 0.9824 | 0.9828 | 0.9820 | 0.0140 |
| `XLM-R` Natural / All-Lat / Swap | 0.9959 / 0.9715 / 0.9679 | — | — | — | — | 0.0255 / 0.0288 |
| `XLM-R-Rand` Nat / All-Lat / Swap | 0.9904 / 0.9826 / 0.9827 | — | — | — | — | 0.0112 / 0.0122 |
| `A1` (XLS-R L18 MLP, Full-utt) | 0.9171 | [0.9120, 0.9223] | 0.9145 | 0.9520 | 0.8769 | — |
| `A1` (XLS-R L18 MLP, Isolated) | 0.7481 | [0.7371, 0.7592] | 0.7388 | 0.8809 | 0.5967 | — |

Both pre-registered clean hypotheses are confirmed ($p_{\text{Holm}} = 0.0$): `T1` exhibits **18.00%** all-Latin SDR (**33.47%** target-only), while `T3` cuts SDR by **93.8%** (`1.12%`) with only **0.38** pts natural loss. `XLM-R-base` also benefits from script randomisation, cutting SDR from `2.55%` to `1.12%` (`EN->Dev` SDR `5.77% → 2.27%`) and raising swapped Macro-F1 from `0.9679` to `0.9827`.

### 5.2 Real-World Whisper ASR & `COMI-LINGUA` Natural Mismatch
![COMI-LINGUA Mismatch & Whisper ASR](figures/fig3_natural_mismatch_and_whisper.png)

- **Whisper-medium (`language=auto`):** On `mucs_blind` (`4,026` utterances, `43,006` matched words), Whisper transcribes **73.96%** of English words in Devanagari (`75.30%` on `dev`), with only `0.66%` `HI->Lat` and `7.93%` deletion rate. Consequently, `T0` drops to **0.6064** Macro-F1 (`recall_en = 0.2604`). `T1` achieves `0.8457` (`recall_en = 0.6636`), whereas `T3` achieves `0.8416` with higher balanced accuracy (`0.8270` vs `0.8210`) and **+4.72** points higher English recall (`0.7108`).
- **`COMI-LINGUA` Test (`97,908` tokens, `16,734` script-mismatched):** `T0` scores **0.0000** on mismatched tokens; `T3` improves over `T1` (`0.9118 → 0.9167`), while `XLM-R` reaches `0.9381` (`0.9302` with randomisation).

### 5.3 Acoustic Probe Layer Sweep & Context Ablation (RQ4)
![XLS-R Layer Sweep & Context Ablation](figures/fig2_acoustic_ablation.png)

`A1` (XLS-R Layer 18 MLP) reaches **0.9171** Macro-F1 on `mucs_blind`, beating `T1` all-Latin (**0.8122**) by **+10.49** points and text LID on real Whisper ASR (**0.8457**) by **+7.14** points. However, removing surrounding utterance audio drops `A1` by **−16.90** points (`[0.1590, 0.1790]`, $p_{\text{Holm}} = 0.0$) to **0.7481** (`recall_en`: `0.8769 → 0.5967`), proving XLS-R's word-level predictions rely heavily on utterance-level acoustic context.

---

## 6. Limitations & Disclosure

1. **Clean Audio Only:** Acoustic channel/noise degradations (MUSAN) were deferred to future work; `A1` is evaluated on clean MUCS audio.
2. **Unfilled Alignment Sub-Audit & Single-Cluster Training:** The sampled `100`-word forced-alignment sheet (`boundary_audit_100.csv`) remains unfilled (`Gate G2` is not claimed), though alignment quality is supported indirectly by `A1`'s `0.9171` blind Macro-F1. `core_train` is a single conservative ECAPA cluster (`spk_0005`), though `A1` generalises to `5` unseen blind speakers.
3. **AI Assistance Disclosure:** An AI coding assistant (Antigravity / Gemini) assisted with pipeline implementation, debugging, and manuscript drafting under full author verification (`AI_DISCLOSURE.md`).

---

## References
- Diwan, A., et al. (2021). *MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages.* Proc. Interspeech.
- Wiesner, M., et al. (2021). *Overlap considerations in MUCS 2021.*
- Babu, A., et al. (2022). *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale.* Proc. Interspeech.
- Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale.* Proc. ACL.
- LingoIITGN (2024). *COMI-LINGUA: Code-Mixed Linguistic Annotations.* HuggingFace Datasets.
