# Design Decisions Log (`DECISIONS.md`)

This log records every design decision in plain language so it can be defended in a paper or oral exam.

## Phase 1 (Setup, Downloads & Data Audit)

1. **Git exclusion of audio and restricted datasets (`.gitignore`)**
   - *Why:* Large audio archives (MUCS, MUSAN) and gated datasets (Svarah) must never be committed to git due to size, licensing redistribution terms, and blind-test isolation. Only manifests, checksums, and code are tracked.

2. **Conservative overlap removal before modelling (F2)**
   - *Why:* MUCS train and test share sentences and lectures with the blind test (Diwan et al., 2021; Wiesner et al., 2021). Any training utterance whose normalised text or audio hash matches the blind test is logged and excluded so our evaluation is not inflated by memorisation.

3. **Speaker clustering with ECAPA-TDNN + lecture grouping (F1)**
   - *Why:* Utterance IDs in MUCS do not guarantee speaker-disjoint splits. Clustering utterance embeddings and grouping by lecture ensures that when we train the acoustic probe (Phase 3), no speaker appears in both train and validation/test folds.

4. **Stratified 500-word audit before modelling (F5, Gate G1)**
   - *Why:* Before trusting any label, we audit a 500-word sample stratified across scripts (Devanagari vs. Latin) and tag numbers, symbols, and ambiguous names as `OTHER`. Because overall accuracy can hide errors on code-switched tokens, Gate G1 requires `>= 97%` overall **and** `>= 95%` separately on *English-in-Devanagari* and *Hindi-in-Latin* strata before proceeding.

5. **Minimum-scope Core + fair comparisons**
   - *Why:* To keep the project feasible for a solo author while fixing methodological asymmetries: (a) `T1` Gate G4 is tested on romanised (script-neutral) dev text (`>= 0.85` macro-F1), (b) `A1` is evaluated with both Oracle (`MMS_FA`) and Realistic (Whisper word timestamps) segmentation, (c) an isolated-word XLS-R ablation quantifies context leakage, and (d) G3/G4 have explicit "document and continue" fallbacks.

6. **COMI-LINGUA (`LID` config) domain & label compatibility**
   - *Why:* Inspection of `LingoIITGN/COMI-LINGUA` (`LID` config: 30,487 train / 5,000 test) confirmed it comes from the exact same Spoken Tutorial domain as MUCS and provides 3 human annotators (`Annotator 1/2/3`) who tag English loanwords written in Devanagari (e.g. `स्पोकन`, `ट्यूटोरियल`, `फिज़िकल`) as `en`, unlike its noisy `Predicted tags` column. We use the human-annotated majority vote (supporting both dict and `[token, 'e'/'h']` row formats), and deduplicated 4,248 train + 4 test rows against test/blind splits (`26,239` train / `4,996` test kept).

7. **ECAPA-TDNN threshold sweep (`0.40–0.65`)**
   - *Why:* We cached the 586 recording-level ECAPA embeddings (`cache/ecapa_586.npz`) and swept cosine distance thresholds `0.40..0.65`. We kept `0.65` because it is the most conservative against blind-speaker leakage—removing all 5 blind-speaker clusters (`41,427` utterances / `70.27 h`) from `mucs_train` and leaving `16.26 h` (`core_train`, `spk_0005`) + `1.22 h` (`core_dev`, 4 unseen speakers).
