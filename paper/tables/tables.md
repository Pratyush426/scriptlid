# Generated Paper Tables

## Table 1: MUCS Data Audit & Speaker-Disjoint Core Split

| Split | Utterances | Hours | Speakers |
|---|---|---|---|
| Raw MUCS Train | 52825 | 89.5536 | - |
| Raw MUCS Blind (HI-EN) | 4026 | 6.2353 | 5 |
| Core Train (unseen spk) | 8963 | 16.2581 | 1 |
| Core Dev (unseen spk) | 612 | 1.2233 | 4 |
| Core Blind | 4026 | 6.2353 | 5 |

## Table 2: Text LID & Script Dependence on Core Dev

| Model | Natural Macro-F1 | All-Latin Macro-F1 | SDR | Script Gap |
|---|---|---|---|---|
| T0 (Script Rule) | 0.9744 | - | - | - |
| T1 (Char n-gram + ctx) | 0.9944 | 0.7961 | 0.1941 | 0.1983 |
| T1-Romanised (Gate G4) | - | 0.9855 | - | - |
| T3 (Script-Randomised T1) | 0.9938 | 0.9844 | 0.0123 | 0.0094 |
