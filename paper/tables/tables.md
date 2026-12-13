# Generated Paper Tables

## Table 1: MUCS Data Audit & Speaker-Disjoint Core Split

| Split | Utterances | Hours | Speakers |
|---|---|---|---|
| Raw MUCS Train | 52825 | 89.5536 | - |
| Raw MUCS Blind (HI-EN) | 4026 | 6.2353 | 5 |
| Core Train (unseen spk) | 8963 | 16.2581 | 1 |
| Core Dev (unseen spk) | 612 | 1.2233 | 4 |
| Core Blind | 4026 | 6.2353 | 5 |

## Table 2: Text LID & Gate G4 (Core Dev)

| Model | Natural Macro-F1 | All-Latin Macro-F1 | SDR | Script Gap |
|---|---|---|---|---|
| T0 (Script Rule) | 0.9744 | - | - | - |
| T1 (Char n-gram + ctx) | 0.9944 | 0.7961 | 0.1941 | 0.1983 |
| T1-Romanised (Gate G4) | - | 0.9855 | - | - |
| T3 (Script-Randomised T1) | 0.9938 | 0.9844 | 0.0123 | 0.0094 |

## Table 3: RQ1 Script Interventions (Core Dev, n=7,804)

| Model | Condition | Macro-F1 | SDR | SDR (EN->Dev) | SDR (HI->Lat) | Script Gap |
|---|---|---|---|---|---|---|
| T1 | full_natural | 0.9944 | 0.0 | 0.0 | 0.0 | 0.0 |
| T1 | full_all_dev | 0.987 | 0.0063 | 0.0191 | 0.0004 | 0.0074 |
| T1 | full_all_lat | 0.7963 | 0.194 | 0.0435 | 0.2631 | 0.1981 |
| T1 | full_swapped | 0.732 | 0.2517 | 0.1888 | 0.2805 | 0.2624 |
| T1 | target_only_all_dev | 0.9846 | 0.0083 | 0.0265 | 0.0 | 0.0098 |
| T1 | target_only_all_lat | 0.6489 | 0.3469 | 0.0037 | 0.5046 | 0.3455 |
| T1 | target_only_swapped | 0.6404 | 0.3552 | 0.0301 | 0.5046 | 0.354 |
| T3 | full_natural | 0.9938 | 0.0 | 0.0 | 0.0 | 0.0 |
| T3 | full_all_dev | 0.9918 | 0.0017 | 0.0053 | 0.0 | 0.002 |
| T3 | full_all_lat | 0.9845 | 0.0122 | 0.0065 | 0.0148 | 0.0093 |
| T3 | full_swapped | 0.9824 | 0.014 | 0.0134 | 0.0142 | 0.0114 |
| T3 | target_only_all_dev | 0.9927 | 0.0009 | 0.0028 | 0.0 | 0.0011 |
| T3 | target_only_all_lat | 0.983 | 0.0119 | 0.0049 | 0.0151 | 0.0108 |
| T3 | target_only_swapped | 0.982 | 0.0128 | 0.0077 | 0.0151 | 0.0118 |

## Table 4: Acoustic Probe A1 (XLS-R-300M) Layer Sweep (Core Dev)

| Layer | Words (n) | LR Macro-F1 (mean) | MLP Macro-F1 (mean) | MLP Macro-F1 (best seed) |
|---|---|---|---|---|
| 6 | 7692 | 0.8157 | 0.8251 | 0.8256 |
| 12 | 7692 | 0.8693 | 0.8773 | 0.8872 |
| 18 | 7692 | 0.8678 | 0.8737 | 0.8779 |
| 24 | 7692 | 0.8203 | 0.8483 | 0.8544 |

### A1 Layer 18 Context Ablation (Core Dev)

| Context Mode | LR Macro-F1 | MLP Macro-F1 | MLP Bal-Acc | Recall HI | Recall EN |
|---|---|---|---|---|---|
| Full-utterance | 0.8678 | 0.8769 | 0.8756 | 0.9251 | 0.8261 |
| Isolated-word | 0.6463 | 0.6962 | 0.6847 | 0.8853 | 0.484 |
| Delta (Full - Isolated) | 0.2215 | 0.1807 | - | - | - |

## Table 5: Final Blind Evaluation (utts=4026, lectures=35, text_n=46711, aligned_n=46707)

| Model / Condition | Macro-F1 | 95% Cluster CI | Bal-Acc | Recall HI | Recall EN |
|---|---|---|---|---|---|
| T0 Natural | 1.0 | - | 1.0 | 1.0 | 1.0 |
| T0 All-Latin | 0.2467 | - | 0.5 | 0.0 | 1.0 |
| T1 Natural | 0.9957 | [0.9943, 0.997] | 0.9959 | 0.9969 | 0.9948 |
| T1 All-Latin | 0.8122 | [0.8043, 0.8192] | 0.8591 | 0.7404 | 0.9777 |
| T3 Natural | 0.9919 | [0.9897, 0.9938] | 0.9913 | 0.9959 | 0.9867 |
| T3 All-Latin | 0.9813 | [0.9788, 0.9835] | 0.984 | 0.9824 | 0.9856 |
| A1 (XLS-R L18 MLP, Full-utt) | 0.9171 | [0.912, 0.9223] | 0.9145 | 0.952 | 0.8769 |
| A1 (XLS-R L18 MLP, Isolated) | 0.7481 | [0.7371, 0.7592] | 0.7388 | 0.8809 | 0.5967 |

## Table 6: Blind Paired Comparisons & Holm-Bonferroni Correction

| Comparison | Estimate | 95% Cluster CI | p_raw | p_holm | Reject (alpha=0.05) |
|---|---|---|---|---|---|
| T1 Script Gap (Nat - All-Lat) | 0.1835 | [0.1766, 0.1912] | 0.0 | 0.0 | True |
| T1 - T3 SDR (All-Lat) | 0.1689 | [0.1618, 0.1764] | 0.0 | 0.0 | True |
| T1 - T3 SDR (Swapped) | 0.2316 | [0.2235, 0.2413] | 0.0 | 0.0 | True |
| T3 - T1 Macro-F1 (All-Lat) | 0.1691 | [0.1626, 0.1766] | 0.0 | 0.0 | True |
| A1 Full - Isolated Macro-F1 | 0.169 | [0.159, 0.179] | 0.0 | 0.0 | True |

## Table 7: RQ1 Script Interventions (Core Blind, n=46711)

| Model | Condition | Macro-F1 | SDR | SDR (EN->Dev) | SDR (HI->Lat) | Script Gap |
|---|---|---|---|---|---|---|
| T1 | full_natural | 0.9957 | 0.0 | 0.0 | 0.0 | 0.0 |
| T1 | full_all_dev | 0.9899 | 0.0064 | 0.0193 | 0.0002 | 0.0058 |
| T1 | full_all_lat | 0.8122 | 0.18 | 0.0171 | 0.2594 | 0.1835 |
| T1 | full_swapped | 0.7419 | 0.2457 | 0.1684 | 0.2833 | 0.2538 |
| T1 | target_only_all_dev | 0.9883 | 0.0073 | 0.0223 | 0.0 | 0.0074 |
| T1 | target_only_all_lat | 0.6618 | 0.3347 | 0.0 | 0.4977 | 0.3339 |
| T1 | target_only_swapped | 0.6552 | 0.342 | 0.0223 | 0.4977 | 0.3405 |
| T3 | full_natural | 0.9919 | 0.0 | 0.0 | 0.0 | 0.0 |
| T3 | full_all_dev | 0.9906 | 0.0033 | 0.0097 | 0.0002 | 0.0013 |
| T3 | full_all_lat | 0.9813 | 0.0112 | 0.0027 | 0.0152 | 0.0106 |
| T3 | full_swapped | 0.9802 | 0.014 | 0.0122 | 0.015 | 0.0117 |
| T3 | target_only_all_dev | 0.9905 | 0.003 | 0.0093 | 0.0 | 0.0014 |
| T3 | target_only_all_lat | 0.9811 | 0.0107 | 0.0 | 0.0159 | 0.0108 |
| T3 | target_only_swapped | 0.9797 | 0.0137 | 0.0093 | 0.0159 | 0.0122 |

## Table 8: COMI-LINGUA Natural Test Evaluation (utts=4996, n=97908)

| Stratum / Subset | n | T0 | T1 | T3 |
|---|---|---|---|---|
| Overall (Macro-F1) | 97908 | 0.8008 | 0.9651 | 0.9613 |
| Script-Mismatched Combined (Macro-F1) | 16734 | 0.0 | 0.9118 | 0.9167 |
| HI in Devanagari (Acc) | 59030 | 1.0 | 0.9793 | 0.9761 |
| EN in Latin (Acc) | 22084 | 1.0 | 0.9897 | 0.9804 |
| EN in Devanagari (Acc) | 6021 | 0.0 | 0.9434 | 0.9495 |
| HI in Latin (Acc) | 10713 | 0.0 | 0.9019 | 0.9056 |

## Table 9: Transformer Baseline (xlm-roberta-base, 2 epochs)

| Training | MUCS Nat F1 | MUCS All-Lat F1 | MUCS Swapped F1 | SDR (All-Lat) | COMI Overall F1 | COMI Mismatch F1 |
|---|---|---|---|---|---|---|
| XLM-R Natural | 0.9959 | 0.9715 | 0.9679 | 0.0255 | 0.9782 | 0.9381 |
| XLM-R Script-Rand | 0.9904 | 0.9826 | 0.9827 | 0.0112 | 0.9764 | 0.9302 |

## Table 10: Whisper-medium (language=auto) ASR Script Policy & Downstream LID

| Split | Utts | Matched Words | EN->Dev Rate | HI->Lat Rate | Del Rate | T0 F1 | T1 F1 | T3 F1 |
|---|---|---|---|---|---|---|---|---|
| dev | 612 | 7132 | 0.753 | 0.0092 | 0.0861 | 0.5858 | 0.8174 | 0.8059 |
| blind | 4026 | 43006 | 0.7396 | 0.0066 | 0.0793 | 0.6064 | 0.8457 | 0.8416 |
