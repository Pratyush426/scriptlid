# ScriptLID — Language or Script? Word-Level Language Identification in Hindi–English Code-Switched Speech

> **A pre-registered, reproducible empirical study isolating true language identity from Unicode script shortcuts in code-switched speech and text.**

**Author:** Pratyush (Sole Author, Final-Year B.Tech. Electronics and Communication Engineering)  
**Repository:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)  
**Manuscript:** [paper/main.tex](paper/main.tex) | [paper/manuscript.md](paper/manuscript.md) | [paper/tables/tables.md](paper/tables/tables.md)

---

## 1. Core Research Idea & Motivation

Code-switching—alternating between Hindi and English (Hinglish) within the same utterance—is ubiquitous in Indian technical tutorials, classrooms, and conversational speech. Word-level Language Identification (LID) is an essential building block for code-switched Automatic Speech Recognition (ASR), pronunciation modelling, and downstream NLP.

However, standard code-switched speech benchmarks such as **MUCS 2021** transcribe Hindi words in **Devanagari** and English words in **Latin**. This creates a severe **script–language confound**: on `mucs_blind`, a trivial Unicode script rule (`T0`: Devanagari $\to$ `HI`, Latin $\to$ `EN`) achieves **1.0000 Macro-F1**. Because script and language are 100% correlated in reference transcripts, standard evaluations cannot distinguish whether a model has learned **language identity** or merely **Unicode script detection**.

In real-world deployment, that assumption breaks down immediately:
- **ASR systems do not follow clean mixed-script conventions:** As our experiments show, `openai/whisper-medium` (`language=auto`) transcribes **73.96%** of spoken English words on `mucs_blind` in **Devanagari** (e.g., *टूटूरियल* for *tutorial*, *वेब्साइट* for *website*), causing script-dependent baselines to collapse.
- **User-generated Hinglish & romanised transcripts** frequently render Hindi in Latin (e.g., *mein*, *toh*) or English loanwords in Devanagari (e.g., *फाइल* for *file*).

**Central Research Questions:**
- **RQ1 (Script Dependence):** How strongly do text-based word-level LID models (`TF-IDF + LR` and `XLM-R-base`) rely on Unicode script under causal script-swap interventions?
- **RQ2 (Real ASR Impact):** How often does `Whisper-medium` (`auto`) mis-script Hindi/English words in practice, and how severely does that degrade downstream text LID?
- **RQ3 (Mitigation via Script-Randomised Training):** Does independent per-token script randomisation (`T3` / `XLM-R-Rand`) eliminate script dependence without sacrificing natural-script accuracy?
- **RQ4 (Acoustic Probing & Context Leakage):** Can a frozen self-supervised acoustic probe (`XLS-R-300M`) outperform text LID without any script/ASR cues, and how much of its accuracy comes from surrounding utterance context rather than isolated word acoustics?

---

## 2. Literature Survey & Positioning

1. **Code-Switched Speech Benchmarks & Leakage Hygiene:**
   - *Diwan et al. (2021), "MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages" (Interspeech):* Established the Hindi–English Spoken Tutorial ASR benchmark, which uses mixed-script transcripts (Devanagari for Hindi, Latin for English).
   - *Wiesner et al. (2021):* Highlighted speaker and sentence overlap risks across MUCS train and test partitions, motivating our strict ECAPA-TDNN speaker clustering and exact text/audio-hash deduplication.
   - *LingoIITGN (2024), "COMI-LINGUA":* Token-level human-annotated Hindi–English LID dataset in the same Spoken Tutorial domain, explicitly preserving naturally occurring `EN_in_Devanagari` and `HI_in_Latin` tokens.
2. **Text LID & Shortcut Learning:**
   - Character $n$-gram linear classifiers and multilingual pretrained transformers such as *XLM-R (Conneau et al., ACL 2020)* are standard for word-level LID. However, mixed-script training provides a high-precision spurious feature (Unicode block), inducing shortcut learning that fails under romanisation or ASR transliteration.
3. **Self-Supervised Speech Representations & Probing:**
   - *Babu et al. (2022), "XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale" (Interspeech):* Demonstrates strong phonetic and cross-lingual representations in intermediate-to-upper transformer layers. We probe `facebook/wav2vec2-xls-r-300m` across layers `{6, 12, 18, 24}` and introduce an **isolated-word context ablation** to separate local word acoustics from utterance-level contextual leakage.

---

## 3. Datasets, Audits & Zero-Leakage Protocol

### 3.1 Speaker- and Text-Disjoint MUCS Split
Starting from raw MUCS 2021 (`52,825` train utterances / `89.55 h`, `4,026` blind utterances / `6.24 h`), we computed `speechbrain/spkrec-ecapa-voxceleb` speaker embeddings over `586` recordings and applied conservative agglomerative clustering (cosine distance threshold `0.65`) alongside normalised-text and audio-hash overlap checks:
- Removed **`1,823`** text-overlapping utterances (`0` audio-hash overlaps).
- Removed all **`5`** blind-speaker clusters (`41,427` utterances / `70.27 h`) from training.
- Final strictly disjoint splits:

| Split | Utterances | Hours | ECAPA Speaker Clusters |
|---|---|---|---|
| Raw MUCS Train | 52,825 | 89.5536 | — |
| **Core Train** | **8,963** | **16.2581** | 1 (conservative merged cluster `spk_0005`) |
| **Core Dev** | **612** | **1.2233** | 4 unseen speakers |
| **Core Blind** | **4,026** | **6.2353** | 5 unseen speakers (`35` lectures) |

### 3.2 Lexicon Correction & Human Audits
- **Pre-fix Gate G1 (`500`-word stratified audit):** Yielded `0.8825` script-vs-gold agreement (`485` binary tokens, `15` `OTHER` excluded), failing `>= 0.97` solely because `55` `EN_in_Devanagari` tokens had `0.0` script agreement.
- **Lexicon Construction:** Built `results/phase2/en_in_dev_lexicon.json` (`2,882` entries: `2,651` from `COMI-LINGUA` human majority-vote annotations + `231` from `IndicATE`), correcting `7,331` tokens in `core_train` and `169` in `core_dev`.
- **200-Entry Manual Lexicon Audit (`lexicon_audit_200.csv` / `lexicon_audit_zero_reasons.csv`):**
  - `125 / 200` (`62.5%`): exact `indicate_en` gloss matches
  - `58`: valid English loanwords in Devanagari with noisy `IndicATE` spellings (e.g., `वैल्यूज़ → valluz`, `हेल्थकेयर → helthcare`)
  - `11`: valid English loanwords with inflection/form mismatches (e.g., `स्पेक्ट्रम → spectra`)
  - Only `6 / 200` (`3.0%`): genuinely wrong or ambiguous `EN` assignments (`आदर`, `लॉ`, `सीडीसी`, `स्कीम`, `ईयर`, `लि`) $\to$ **`194 / 200` (`97.0%`) `EN` label validity**.
- **`COMI-LINGUA` (`LID`) Deduplication:** Deduplicated against MUCS test/blind, retaining **`26,239` train** and **`4,996` test** utterances (`97,908` binary `HI`/`EN` test tokens, including `6,021` `EN_in_Devanagari` and `10,713` `HI_in_Latin`).

---

## 4. Methodology & Techniques

### 4.1 Formal Metrics
For binary evaluation tokens $w_i$ ($y_i \in \{\text{HI}, \text{EN}\}$, excluding `OTHER`):
- **Macro-F1, Balanced Accuracy, Per-Language Recall (`HI`, `EN`).**
- **Script Dependence Rate (SDR):** $\text{SDR} = \frac{1}{N}\sum_{i=1}^N \mathbb{I}[\hat{y}_i(\text{nat}) \neq \hat{y}_i(r)]$ (also reported directionally as $\text{SDR}_{\text{EN}\to\text{Dev}}$ and $\text{SDR}_{\text{HI}\to\text{Lat}}$).
- **Script Gap:** $\Delta_{\text{script}} = \text{MacroF1}(\text{nat}) - \text{MacroF1}(r)$.
- **ASR Script Policy:** Levenshtein alignment on romanised forms between reference and ASR words, measuring `en_in_dev_rate`, `hi_in_lat_rate`, and `deletion_rate`.

### 4.2 Models & Experimental Arms
1. **`T0` (Script Heuristic):** Predicts `HI` if `word_script(w) == Devanagari`, else `EN`.
2. **`T1` (Char $n$-gram + Context LR):** TF-IDF character $n$-grams (`2–5` target word, `2–4` previous/next context words; weights `1.0 / 0.4 / 0.4`) + class-balanced Logistic Regression ($C=2.0$) trained on `COMI-LINGUA` train.
3. **`T3` (Script-Randomised `T1`):** Identical architecture trained on `COMI-LINGUA` train where each token is independently script-flipped (`Devanagari` $\leftrightarrow$ ITRANS `Latin`, or `Latin` $\to$ `Devanagari` via `en_in_dev_lexicon.json`) with probability $p_{\text{swap}} = 0.5$.
4. **`XLM-R` & `XLM-R-Rand`:** Fine-tuned `xlm-roberta-base` token-classification (`2` epochs, `lr=3e-5`, `fp16`) under natural vs. script-randomised ($p_{\text{swap}} = 0.5$) `COMI-LINGUA` training.
5. **`A1` (Acoustic Probe):** Frozen `facebook/wav2vec2-xls-r-300m` hidden states mean-pooled over `MMS_FA` forced-aligned word intervals (`105,883` train, `7,692` dev, `46,707` blind words), classified via standardised Logistic Regression and a 256-unit MLP across seeds `{42, 43, 44}`. Evaluated under both **full-utterance** and **isolated-word** audio extraction.
6. **`Whisper` ASR:** `openai/whisper-medium` (`language=auto`, `beam_size=1`) on `core_dev` (`612` utts) and `core_blind` (`4,026` utts).

### 4.3 Statistical Protocol
All primary blind comparisons use **1,000-resample lecture-level cluster bootstrap** (`35` blind lectures, seed `42`) for 95% CIs and **Holm–Bonferroni** step-down correction ($\alpha = 0.05$). Model hyperparameters and `XLS-R` Layer 18 were frozen on `core_dev` ([configs/frozen_clean.yaml](configs/frozen_clean.yaml)) prior to touching `mucs_blind`.

---

## 5. Complete Results & Key Findings

### 5.1 Blind Script Interventions (`mucs_blind`: 4,026 utts, 46,711 text / 46,707 aligned tokens)

| Model / Condition | Macro-F1 | 95% Cluster CI | Bal-Acc | Recall HI | Recall EN | SDR (vs. Natural) |
|---|---|---|---|---|---|---|
| `T0` Natural | 1.0000 | — | 1.0000 | 1.0000 | 1.0000 | — |
| `T0` All-Latin | 0.2467 | — | 0.5000 | 0.0000 | 1.0000 | — |
| `T1` Natural | 0.9957 | [0.9943, 0.9970] | 0.9959 | 0.9969 | 0.9948 | — |
| `T1` All-Latin | 0.8122 | [0.8043, 0.8192] | 0.8591 | 0.7404 | 0.9777 | 0.1800 `[.173, .188]` |
| `T1` Swapped | 0.7419 | — | 0.7728 | 0.7163 | 0.8293 | 0.2457 |
| `T3` Natural | 0.9919 | [0.9897, 0.9938] | 0.9913 | 0.9959 | 0.9867 | — |
| `T3` All-Latin | 0.9813 | [0.9788, 0.9835] | 0.9840 | 0.9824 | 0.9856 | **0.0112** `[.010, .013]` |
| `T3` Swapped | 0.9802 | — | 0.9824 | 0.9828 | 0.9820 | **0.0140** |
| `XLM-R` Natural / All-Lat / Swap | 0.9959 / 0.9715 / 0.9679 | — | .996 / .966 / .962 | .997 / .993 / .992 | .996 / .938 / .931 | 0.0255 / 0.0288 |
| `XLM-R-Rand` Nat / All-Lat / Swap | 0.9904 / **0.9826 / 0.9827** | — | .989 / .979 / .979 | .996 / .996 / .996 | .982 / .962 / .963 | **0.0112 / 0.0122** |
| `A1` XLS-R L18 MLP (Full-utt) | **0.9171** | [0.9120, 0.9223] | 0.9145 | 0.9520 | 0.8769 | — |
| `A1` XLS-R L18 MLP (Isolated) | 0.7481 | [0.7371, 0.7592] | 0.7388 | 0.8809 | 0.5967 | — |

- **H1 & H2 Confirmed ($p_{\text{Holm}} = 0.0$):** `T1` suffers an `18.35`-point Macro-F1 drop under all-Latin rendering (`33.47%` SDR in target-word-only mode, where `49.77%` of Hindi words flip). `T3` cuts all-Latin SDR by **93.8%** (`18.00% → 1.12%`) at only `0.38` pts natural-script cost.

![Script Interventions](paper/figures/fig1_script_interventions.png)

### 5.2 Real-World Whisper ASR & `COMI-LINGUA` Natural Mismatch

| Split / Dataset | Matched / Tokens | EN→Dev Rate | HI→Lat Rate | T0 F1 | T1 F1 (Rec EN) | T3 F1 (Rec EN) |
|---|---|---|---|---|---|---|
| `Whisper-medium` (`core_dev`) | 7,132 | 0.7530 | 0.0092 | 0.5858 | 0.8174 (0.6068) | 0.8059 (0.6704) |
| `Whisper-medium` (`core_blind`) | 43,006 | **0.7396** | 0.0066 | 0.6064 | 0.8457 (0.6636) | 0.8416 (**0.7108**) |
| `COMI-LINGUA` Test (Overall) | 97,908 | — | — | 0.8008 | 0.9651 | 0.9613 |
| `COMI-LINGUA` Test (Mismatched) | 16,734 | — | — | **0.0000** | 0.9118 | **0.9167** |

- On `Whisper-medium` (`auto`), **73.96%** of English words on `mucs_blind` are written in Devanagari, collapsing `T0` to **0.6064** (`recall_en = 0.2604`) and `T1` to **0.8457**, while `T3` improves English recall by **+4.72** points (`0.7108`) and balanced accuracy (`0.8270` vs `0.8210`). `A1` (`0.9171`) outperforms text LID on Whisper ASR by **+7.14** points.

![COMI-LINGUA & Whisper](paper/figures/fig3_natural_mismatch_and_whisper.png)

### 5.3 Acoustic Probe Layer Sweep & Context Ablation (RQ4)
- **Layer Sweep (`core_dev`, `n=7,692`):** MLP Macro-F1 across layers `{6, 12, 18, 24}`: `0.8251` (L6), `0.8773` (L12), `0.8737` (L18 local; `0.8843` Kaggle), `0.8483` (L24).
- **Context Ablation (`mucs_blind`, `n=46,707`):** Removing surrounding utterance audio drops `A1` Layer 18 MLP from **0.9171** to **0.7481** (**−0.1690**, `[0.1590, 0.1790]`, $p_{\text{Holm}} = 0.0$), with English recall falling from `0.8769` to `0.5967`—proving self-supervised word-level acoustic probes rely heavily on surrounding utterance context.

![Acoustic Ablation](paper/figures/fig2_acoustic_ablation.png)

---

## 6. Limitations & Scope
1. **Clean Audio Only:** Acoustic channel/noise degradations (MUSAN SNR sweep and telephone codec) are deferred to future work; `A1` is evaluated on clean MUCS audio.
2. **`XLM-R` on Whisper:** `xlm-roberta-base` was evaluated on reference/script-swapped MUCS and `COMI-LINGUA` rather than Whisper ASR hypotheses.
3. **Single Conservative Training Cluster:** `core_train` comprises one conservative ECAPA cluster (`spk_0005`), though `A1` generalises to `4` unseen dev speakers and `5` unseen blind speakers.
4. **Unfilled Alignment Sheet:** `results/phase2/boundary_audit_100.csv` remains unfilled, so Gate G2 is not claimed.

---

## 7. Further Work (v2 Roadmap)
- **Acoustic Degradation Grid (`src/degrade/corrupt.py`):** Evaluate `A1` vs. `Whisper + T1/T3` across MUSAN speech/music/noise (`0–20 dB` SNR) and telephone-band codec (`8 kHz`) to test for acoustic-vs-text crossover (**H3/H4**).
- **Whisper Language Prompt Sweep & `XLM-R` on ASR:** Run `--language en` and `--language hi` prompts in Whisper to quantify how decoding language prompts shift `EN→Dev` / `HI→Lat` policy, and evaluate `XLM-R` / `XLM-R-Rand` directly on Whisper transcripts.
- **Cross-Lingual Generalisation:** Extend causal script-swap interventions and `T3` randomisation to other code-switched pairs (e.g., Tamil–English, Bengali–English, Telugu–English).
- **Boundary Audit Completion:** Score `results/phase2/boundary_audit_100.csv` to verify Gate G2 (`>= 90%` `MMS_FA` midpoint accuracy) directly.

---

## 8. Repository Structure & Reproduction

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
│   ├── main.tex                    # Full 2-column LaTeX manuscript
│   ├── manuscript.md               # Full Markdown manuscript
│   ├── tables/tables.md            # Auto-generated Tables 1–10
│   └── figures/                    # Publication figures (PNG, 300 DPI)
├── tests/                          # 17 unit & data-integrity tests
├── PRE_REGISTRATION.md             # Pre-registered hypotheses & gates
├── DECISIONS.md                    # Design decisions log
├── AI_DISCLOSURE.md                # AI assistance disclosure
└── LICENCES.md                     # Dataset & model licences
```

### Quick Reproduction Commands
```bash
# 1. Install dependencies
pip install -r requirements-phase1.txt
pip install transformers accelerate soundfile joblib indic-transliteration matplotlib

# 2. Phase 1: Download, overlap removal, speaker-disjoint split
python -m src.data.download_and_verify --extract --remove-archives
python -m src.data.audit_mucs
python -m src.data.filter_overlaps
python -m src.data.cluster_speakers
python -m src.data.build_core_split

# 3. Phase 2-3: Lexicon, text baselines & script-randomised training
python -m src.align.lexicon
python -m src.text.baselines
python -m src.text.script_randomised
python -m src.text.script_intervention --split dev

# 4. Phase 4-5 (GPU): Alignment, XLS-R extraction, XLM-R, Whisper ASR
python notebooks/run_gpu_colab.py --stage align
python notebooks/run_gpu_colab.py --stage xlsr
python -m src.acoustic.a1_xlsr_probe --mode train --train-npz cache/xlsr_train_full.npz --dev-npz cache/xlsr_dev_full.npz --layer 18 --results-dir results/phase4
python -m src.text.transformer_lid --model-id xlm-roberta-base --epochs 2 --out-json results/phase5/xlmr_blind_summary.json
python -m src.text.asr_whisper --split dev --model-id openai/whisper-medium --language auto --out-jsonl cache/whisper_dev_auto_clean.jsonl --summary-json results/phase5/whisper_dev_auto_clean.json
python -m src.text.asr_whisper --split blind --model-id openai/whisper-medium --language auto --out-jsonl cache/whisper_blind_auto_clean.jsonl --summary-json results/phase5/whisper_blind_auto_clean.json

# 5. Final blind evaluation, tables, figures & tests
python -m src.eval.clean_final_eval
python -m src.eval.eval_comi_lingua_test
python -m src.eval.eval_whisper_clean
python -m src.eval.make_all_tables
python -m src.eval.make_figures
python -m pytest -v
```

---

## 9. Licences & AI Disclosure
- **Datasets & Models:** Governed by their respective upstream licences (`MUCS 2021` CC BY-SA 4.0, `COMI-LINGUA` CC BY 4.0; see [LICENCES.md](LICENCES.md)).
- **AI Assistance:** Documented transparently in [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
