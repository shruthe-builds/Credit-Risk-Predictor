# Data

Raw data is not committed. Place files in `data/raw/`.

| Phase | Dataset | File | Source |
|---|---|---|---|
| 1-8 (development) | Statlog German Credit | `german.data` | UCI ML Repository, dataset 144 |
| later (main research) | Home Credit Default Risk | `application_train.csv` + tables | Kaggle competition |
| later (benchmark) | UCI Taiwan credit card default | `.xls` | UCI ML Repository |

Target convention used everywhere in this project: `high_risk = 1` (bad credit / default).
German Credit original labels: 1 = good, 2 = bad.
