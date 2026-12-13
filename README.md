# ScriptLID — Synthetic Script Swaps Overstate Script Augmentation in Hindi–English Word-Level Language Identification

> **A leak-free empirical study comparing same-romaniser (`ITRANS`) swaps, unseen single-pass Hinglish romanisation, `COMI-LINGUA` naturally mismatched text, and `Whisper-medium` ASR transcripts across `TF-IDF+LR` and 3-seed `xlm-roberta-base`.**

**Author:** Pratyush (Sole Author, Final-Year B.Tech. Electronics and Communication Engineering)  
**Repository:** [github.com/Pratyush426/scriptlid](https://github.com/Pratyush426/scriptlid)  
**Paper & Tables:** [paper/main.pdf](paper/main.pdf) | [paper/main.tex](paper/main.tex) | [paper/manuscript.md](paper/manuscript.md) | [paper/tables/tables.md](paper/tables/tables.md)

---

## 1. Core Research Idea & Key Findings

In mixed-script Hindi–English (Hinglish) speech benchmarks like **MUCS 2021**, blind test references were edited so Hindi is transcribed in Devanagari and English in Latin, allowing a deterministic Unicode script rule (`T0`) to achieve **1.0000 Macro-F1** on `mucs_blind` by construction. In real ASR outputs (`openai/whisper-medium`, `language=auto`), **73.96%** of spoken English words on `mucs_blind` are transcribed in Devanagari, collapsing `T0` to **0.6064** Macro-F1 (English recall **0.2604**).

We test whether **word-level script-randomised training** (`T3` / `XLM-R-Rand`, using `ITRANS` + a training-only `2,589`-entry lexicon) solves this failure across synthetic swaps, an unseen single-pass Hinglish romaniser (`romanise_hinglish`), `16,734` naturally script-mismatched tokens in `COMI-LINGUA` (`4,996` test utterances from news, X, YouTube, and political/government channels), and `43,006` matched blind words from `Whisper-medium`.

**Central Empirical Findings:**
1. **Same-romaniser testing overstates script augmentation:** `T3` reaches **0.9814** Macro-F1 on `ITRANS` (seen in training, `SDR = 0.0093`), but drops **−9.01** points to **0.8913** on unseen Hinglish (`SDR = 0.0949`, a 42.1% reduction that fails our pre-registered 50% `H2` threshold). Across 3 seeds (`42, 43, 44`), `XLM-R-Rand` gains $+2.11$ points on `ITRANS` (`0.9628 ± 0.0121 → 0.9839 ± 0.0018`), but only $+0.62$ points on unseen Hinglish (`0.9306 ± 0.0100 → 0.9368 ± 0.0011`, with $9\times$ lower seed variance).
2. **Real `COMI-LINGUA` & `Whisper` ASR:** On `COMI-LINGUA` naturally mismatched tokens (`n = 16,734`), `XLM-R-Rand` (`0.9452 ± 0.0077`) and `XLM-R` (`0.9402 ± 0.0085`) lie within 1 seed standard deviation. On `Whisper-medium` (`auto`) blind transcripts (`n = 43,006`), `T3` trails `T1` (`0.8396` vs. `0.8457`), while `XLM-R-Rand` reaches **`0.8600 ± 0.0215`** vs. `XLM-R` `0.8429 ± 0.0217` (English recall `0.6672 → 0.7152`, within 1 std).

---

## 2. Summary Results (`mucs_blind`, `COMI-LINGUA`, `Whisper`)

### 2.1 Text Models on `mucs_blind` (`4,026` utts, `35` lectures, `46,711` tokens)

| Model | Natural F1 | All-Latin (`ITRANS`) | All-Latin (`Hinglish`) | Swapped (`Hinglish`) | SDR (`ITRANS` / `Hinglish`) |
|---|---|---|---|---|---|
| `T0` (Script Rule) | 1.0000 | 0.2467 | 0.2467 | — | — |
| `T1` (`TF-IDF+LR`) | 0.9957 | 0.8122 | 0.8270 | 0.7599 | 0.1800 / 0.1639 |
| `T3` (`TF-IDF` Script-Rand) | 0.9902 | **0.9814** | 0.8913 | 0.8910 | **0.0093** / 0.0949 |
| `XLM-R-base` (Natural, 3-seed) | **0.9962** ± 0.0011 | 0.9628 ± 0.0121 | 0.9306 ± 0.0100 | 0.9285 ± 0.0111 | 0.0341 / 0.0629 |
| `XLM-R-base` (Script-Rand, 3-seed) | 0.9910 ± 0.0013 | **0.9839** ± 0.0018 | **0.9368** ± 0.0011 | **0.9404** ± 0.0011 | **0.0114** / **0.0538** |

### 2.2 Real `COMI-LINGUA` Test & `Whisper-medium` (`auto`)

| Evaluation | Subset / Split | n | T0 F1 | T1 F1 | T3 F1 | XLM-R F1 (3-seed) | XLM-R-Rand F1 (3-seed) |
|---|---|---|---|---|---|---|---|
| `COMI-LINGUA` Test | Overall | 97,908 | 0.8008 | 0.9651 | 0.9613 | **0.9789** ± 0.0004 | 0.9771 ± 0.0009 |
| `COMI-LINGUA` Test | Script-Mismatched | 16,734 | 0.0000 | 0.9118 | 0.9172 | 0.9402 ± 0.0085 | **0.9452** ± 0.0077 |
| `Whisper-medium` (`auto`) | `core_dev` (75.17% EN→Dev) | 7,132 | 0.5871 | 0.8160 | 0.8055 | 0.8145 ± 0.0213 | **0.8277** ± 0.0210 |
| `Whisper-medium` (`auto`) | `core_blind` (73.96% EN→Dev) | 43,006 | 0.6064 | 0.8457 | 0.8396 | 0.8429 ± 0.0217 | **0.8600** ± 0.0215 |

*(Exploratory `XLS-R-300M` acoustic probing code is retained in `src/acoustic/` and `results/phase4/`, but deferred from the main paper because it relies on oracle `MMS_FA` reference word boundaries.)*

---

## 3. Reproducibility & Verification

```bash
python -m pytest -v
python -m src.eval.make_all_tables
python -m src.eval.make_figures
```

- **Tests:** `18/18` passing (`tests/test_phase1.py`, `tests/test_phase2.py`, `tests/test_metrics.py`, `tests/test_stats.py`, `tests/test_degrade.py`).
- **AI Assistance Disclosure:** Recorded in [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
