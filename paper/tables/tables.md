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
