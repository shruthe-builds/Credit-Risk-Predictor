# CreditGuard-DR

**Reliability-Aware Dynamic Referral for Credit Risk Prediction Using Ensemble Machine Learning**

CreditGuard-DR predicts credit risk with a stacking ensemble and then asks a second question:
*can this prediction be trusted?* A **Credit Risk Reliability Gate (CRRG)** checks every
prediction and decides whether it is safe to automate or should go to a human.

> Research prototype for an academic project. It is **not** a lending system.

## The idea

A credit model is wrong on some customers, and it is often wrong exactly where it looks unsure or
where the input is unusual. Instead of automating every case, CreditGuard-DR returns one of four decisions:

| Decision | Meaning |
|---|---|
| `AUTOMATE_APPROVE` | Confident, data looks reliable, low predicted risk |
| `AUTOMATE_REJECT` | Confident, data looks reliable, high predicted risk |
| `REFER_FOR_REVIEW` | Prediction is uncertain, so a person should decide |
| `INSUFFICIENT_EVIDENCE` | The input is invalid or unlike the training data, so no prediction is trusted |

## How it works

1. **Ensemble:** Logistic Regression, Random Forest, XGBoost and LightGBM, combined by a
   logistic-regression stacking meta-model.
2. **Four reliability signals** per customer:
   - *Confidence:* distance of the predicted risk from the decision threshold
   - *Model disagreement:* spread of the four base-model probabilities
   - *Data reliability:* validity rules, Isolation Forest and Mahalanobis distance
   - *Explanation stability:* whether the top SHAP factors survive small input noise
3. **Reliability score:** a logistic-regression combiner learns `1 - P(error)` from the signals.
4. **Gate:** a threshold on the score, chosen to automate 80% of valid records, sends the rest to review.
5. **Dashboard:** a Streamlit app to assess a customer and inspect the evidence.

## Results (German Credit, 600 / 200 / 200 train / validation / test split, seed 42)

- Ensemble (development set): ROC-AUC 0.788, Brier score 0.165, best of the four base models and the stack.
- On the held-out test set the gate automates **80%** of customers (160 of 200).
  Error is **28.1%** among automated cases and **57.5%** among referred ones. Overall error is 34.0%.
- Bad-credit rate among auto-approved customers: **12.4%**.
- Stress test (share of damaged inputs still automated, confidence-only gate vs CRRG):

  | Corruption | Confidence only | CRRG |
  |---|---|---|
  | Extreme values | 74.5% | 0% |
  | Missing values | 79.5% | 6.5% |
  | Unseen category | 81.5% | 0% |

### Honest limitations
- The test set has only 200 customers, so confidence intervals are wide.
- Confidence alone does almost all of the ranking work. The extra signals do **not** show a clear
  improvement in error ranking (bootstrap intervals include zero). Their value is safety: the gate
  refuses to automate corrupted or unfamiliar inputs, which a confidence-only gate does not.
- The German Credit data is small and old. Results are not claims about real lending.

## Project structure

```
app/            Streamlit dashboard (streamlit_app.py, labels.py, pages/, components/)
scripts/        Pipeline scripts, one per phase, plus the gate experiments
src/            Library code: data loading, models, signals, gate, explanations
tests/          Unit tests (56)
configs/        Configuration
reports/results Result tables used by the dashboard
```

## How to run (Windows, VS Code terminal)

Developed with Python 3.14.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the German Credit data (see *Dataset* below) and place the file at `data/raw/german.data`.
2. Run the pipeline in order. Each script writes its results to `reports/results/`:

```
python scripts\phase1_check.py
python scripts\phase2_baselines.py
python scripts\phase3_ensemble.py
python scripts\phase4_calibration.py
python scripts\phase5_uncertainty.py
python scripts\phase6_data_reliability.py
python scripts\phase7_explanations.py
python scripts\stepD_gate_experiments.py
```

The last script trains and saves the gate to `models/saved/crrg_gate.joblib`, which the app needs.

3. Run the tests:

```
python -m pytest -q tests
```

4. Start the dashboard:

```
streamlit run app/streamlit_app.py
```

Pages: Overview, Assess a customer, Explanation, Reliability, Model comparison,
Automation vs error, Ablation, History.

## Dataset

Statlog (German Credit Data): 1,000 customers, 20 fields, 30% bad credit.

> Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5NC77 (licence: CC BY 4.0)

The raw file is not stored in this repository. Download it from the UCI repository.

**Currency note:** the original credit amounts are in Deutsche Marks. For this project they are
linearly rescaled to Indian rupees (INR 3 lakh to INR 25 crore) in `src/data/currency.py`. The
rescale preserves order, so model behaviour is essentially unchanged. The amounts are **not** a real
currency conversion.

## Author

Shruthe, final-year B.Tech, Artificial Intelligence and Data Science,
Rajalakshmi Engineering College.

## Licence

MIT. See `LICENSE`.

