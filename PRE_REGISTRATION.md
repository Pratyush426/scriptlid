# Pre-Registration: Language or Script? Word-Level Language ID in Hindi–English Code-Switched Speech

**Date frozen:** 2026-12-11 (prior to any model training or blind-test evaluation)  
**Author:** Sole author (final-year ECE undergraduate)

---

## 1. Precise Metric Definitions

Let $W = \{w_1, \dots, w_N\}$ be the set of evaluation words in `mucs_blind` excluding tokens tagged `OTHER` (numbers, spoken symbols, ambiguous proper names). Let $y_i \in \{\text{HI}, \text{EN}\}$ be the gold language label of word $w_i$, and let $\hat{y}_i(r) \in \{\text{HI}, \text{EN}\}$ be a model's predicted label when the input is rendered under script condition $r$:
- $r = \text{nat}$: natural transcript script
- $r = \text{dev}$: all-Devanagari rendering
- $r = \text{lat}$: all-Latin rendering
- $r = \text{swap}$: opposite script per word (Devanagari $\leftrightarrow$ Latin)

Each script intervention is evaluated in two modes:
1. **Target-word only:** only $w_i$ is re-scripted; surrounding context stays in $r = \text{nat}$.
2. **Full-utterance:** the entire utterance is re-scripted.

### Script Dependence Rate (SDR)
The fraction of words whose predicted label flips when only the script changes from natural to swapped:
$$\text{SDR} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\!\left[\hat{y}_i(\text{nat}) \neq \hat{y}_i(\text{swap})\right]$$
We also report directional SDR:
- $\text{SDR}_{\text{EN}\to\text{Dev}}$: flip rate on gold-English words when rendered in Devanagari vs. Latin.
- $\text{SDR}_{\text{HI}\to\text{Lat}}$: flip rate on gold-Hindi words when rendered in Latin vs. Devanagari.

### Script Gap
$$\Delta_{\text{script}} = \text{MacroF1}(\text{nat}) - \text{MacroF1}(\text{swap})$$

### ASR Script Policy
For an ASR hypothesis aligned to gold words via Levenshtein alignment on romanised forms:
- **English-in-Devanagari rate:** fraction of matched gold-English words transcribed by ASR in Devanagari.
- **Hindi-in-Latin rate:** fraction of matched gold-Hindi words transcribed by ASR in Latin.

---

## 2. Pre-Registered Gates & Fallbacks (Dev Only)

| Gate | Criterion | Fallback if missed |
|---|---|---|
| **G1 (Label audit)** | 500-word stratified audit: `>= 97%` overall agreement **AND** `>= 95%` separately on *English-in-Devanagari* and *Hindi-in-Latin* strata | Fix label rules / lexicon before modelling |
| **G2 (Boundaries)** | `>= 90%` of 100 sampled dev words have `MMS_FA` midpoint inside true word | Change/tune aligner on dev |
| **G3 (Acoustic probe)** | Clean `A1` (`XLS-R-300M`) on unseen dev speakers achieves `macro-F1 >= 0.80` | Debug layer/pooling on dev; if still `< 0.80`, document and **continue** |
| **G4 (Text model)** | `T1` on **romanised** (script-neutral) dev reference text achieves `macro-F1 >= 0.85` | Debug tokenisation/features; if still `< 0.85`, document and **continue** |

---

## 3. Pre-Registered Hypotheses (Evaluated Once on `mucs_blind`)

- **H1 (Script dependence):** Text LID (`T1`) exhibits $\text{SDR} \ge 10\%$.
- **H2 (Script randomisation):** `T3` (script-randomised `T1`) at least halves $\text{SDR}$ relative to `T1`, with natural-script `macro-F1` loss $\le 2.0$ points.
- **H3 (Degradation vs. ASR script):** At least one channel/noise condition shifts ASR script policy by $\ge 5.0$ percentage points relative to clean.
- **H4 (Acoustic vs. text ranking):** Test whether acoustic (`A1`, reported under both **Oracle Segmentation** and **Realistic Whisper-Timestamp Segmentation**) and text (`T1` on Whisper) cross over in `macro-F1` across the degradation grid.

All primary comparisons use **lecture-level cluster bootstrap** (1,000+ resamples) for 95% CIs and **Holm–Bonferroni** correction. Null or negative results will be reported as-is without altering thresholds.
