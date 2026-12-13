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
| T0 (Script Rule) | 0.9743 | - | - | - |
| T1 (Char n-gram + ctx) | 0.9921 | 0.7979 | 0.1941 | 0.1942 |
| T1-Romanised (Gate G4) | - | 0.9872 | - | - |
| T3 (Script-Randomised T1) | 0.9932 | 0.9861 | 0.0105 | 0.0071 |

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
| T1 All-Latin | 0.827 | [0.8179, 0.8347] | 0.8703 | 0.7635 | 0.9771 |
| T3 Natural | 0.9902 | [0.9879, 0.9922] | 0.99 | 0.994 | 0.986 |
| T3 All-Latin | 0.8913 | [0.8847, 0.8973] | 0.9205 | 0.8561 | 0.9848 |
| A1 (XLS-R L18 MLP, Full-utt) | 0.9171 | [0.912, 0.9223] | 0.9145 | 0.952 | 0.8769 |
| A1 (XLS-R L18 MLP, Iso-eval-only) | 0.7481 | [0.7371, 0.7592] | 0.7388 | 0.8809 | 0.5967 |
| A1 (XLS-R L18 MLP, Iso-trained+eval) | 0.8941 | - | 0.8824 | 0.9612 | 0.8037 |

## Table 6: Blind Paired Comparisons & Holm-Bonferroni Correction

| Comparison | Estimate | 95% Cluster CI | p_raw | p_holm | Reject (alpha=0.05) |
|---|---|---|---|---|---|
| T1 Script Gap (Nat - All-Lat) | 0.1688 | [0.1613, 0.1773] | 0.0 | 0.0 | True |
| T1 - T3 SDR (All-Lat) | 0.069 | [0.0632, 0.0762] | 0.0 | 0.0 | True |
| T1 - T3 SDR (Swapped) | 0.1295 | [0.1241, 0.1351] | 0.0 | 0.0 | True |
| T3 - T1 Macro-F1 (All-Lat) | 0.0643 | [0.0594, 0.0705] | 0.0 | 0.0 | True |
| A1 Full - Isolated Macro-F1 | 0.169 | [0.159, 0.179] | 0.0 | 0.0 | True |

## Table 7: RQ1 Script Interventions (Core Blind, n=46711)

| Model | Condition | Macro-F1 | SDR | SDR (EN->Dev) | SDR (HI->Lat) | Script Gap |
|---|---|---|---|---|---|---|
| T1 | full_natural | 0.9957 | 0.0 | 0.0 | 0.0 | 0.0 |
| T1 | full_all_dev | 0.99 | 0.0064 | 0.0192 | 0.0002 | 0.0057 |
| T1 | full_all_lat | 0.827 | 0.1639 | 0.0178 | 0.2351 | 0.1687 |
| T1 | full_swapped | 0.7599 | 0.2264 | 0.1607 | 0.2584 | 0.2358 |
| T1 | target_only_all_dev | 0.9885 | 0.0072 | 0.0219 | 0.0 | 0.0072 |
| T1 | target_only_all_lat | 0.727 | 0.2678 | 0.0 | 0.3982 | 0.2687 |
| T1 | target_only_swapped | 0.7203 | 0.275 | 0.0219 | 0.3982 | 0.2754 |
| T3 | full_natural | 0.9902 | 0.0 | 0.0 | 0.0 | 0.0 |
| T3 | full_all_dev | 0.9894 | 0.0032 | 0.0093 | 0.0002 | 0.0008 |
| T3 | full_all_lat | 0.8913 | 0.0949 | 0.0048 | 0.1388 | 0.0989 |
| T3 | full_swapped | 0.891 | 0.097 | 0.0139 | 0.1374 | 0.0992 |
| T3 | target_only_all_dev | 0.9891 | 0.0028 | 0.0087 | 0.0 | 0.0011 |
| T3 | target_only_all_lat | 0.896 | 0.0892 | 0.0 | 0.1326 | 0.0942 |
| T3 | target_only_swapped | 0.8949 | 0.092 | 0.0087 | 0.1326 | 0.0953 |

## Table 8: COMI-LINGUA Natural Test Evaluation (utts=4996, n=97908)

| Stratum / Subset | n | T0 | T1 | T3 |
|---|---|---|---|---|
| Overall (Macro-F1) | 97908 | 0.8008 | 0.9651 | 0.9613 |
| Script-Mismatched Combined (Macro-F1) | 16734 | 0.0 | 0.9118 | 0.9172 |
| HI in Devanagari (Acc) | 59030 | 1.0 | 0.9793 | 0.9759 |
| EN in Latin (Acc) | 22084 | 1.0 | 0.9897 | 0.9806 |
| EN in Devanagari (Acc) | 6021 | 0.0 | 0.9434 | 0.9445 |
| HI in Latin (Acc) | 10713 | 0.0 | 0.9019 | 0.9095 |

## Table 9: Transformer Baseline (xlm-roberta-base, 2 epochs, seeds=42,43,44)

| Training | MUCS Nat F1 | MUCS Hinglish F1 | MUCS ITRANS F1 | MUCS Swap-HG F1 | SDR (Hinglish) | COMI Overall F1 | COMI Mismatch F1 | Whisper Blind F1 |
|---|---|---|---|---|---|---|---|---|
| XLM-R Natural | 0.9962 ± 0.0011 | 0.9306 ± 0.0100 | 0.9628 ± 0.0121 | 0.9285 ± 0.0111 | 0.0629 ± 0.0104 | 0.9789 ± 0.0004 | 0.9402 ± 0.0085 | 0.8429 ± 0.0217 |
| XLM-R Script-Rand | 0.9910 ± 0.0013 | 0.9368 ± 0.0011 | 0.9839 ± 0.0018 | 0.9404 ± 0.0011 | 0.0538 ± 0.0011 | 0.9771 ± 0.0009 | 0.9452 ± 0.0077 | 0.8600 ± 0.0215 |

## Table 10: Whisper-medium (language=auto) ASR Script Policy & Downstream LID

| Split | Utts | Matched Words | EN->Dev Rate | HI->Lat Rate | Del Rate | T0 F1 | T1 F1 | T3 F1 | XLM-R F1 | XLM-R-Rand F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 612 | 7132 | 0.7517 | 0.0087 | 0.0861 | 0.5871 | 0.816 | 0.8055 | 0.8145 ± 0.0213 | 0.8277 ± 0.0210 |
| blind | 4026 | 43006 | 0.7396 | 0.0066 | 0.0793 | 0.6064 | 0.8457 | 0.8396 | 0.8429 ± 0.0217 | 0.8600 ± 0.0215 |
