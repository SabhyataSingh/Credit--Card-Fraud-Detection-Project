# Credit Card Fraud Detection

A full pass on the original Kaggle-style EDA notebook: bugs fixed, a real
validated model added, and a working browser UI for scoring transactions.

## Contents

```
data/
  credit_card_fraud_10k.csv          the dataset (10,000 transactions, 1.51% fraud)

notebook/
  credit_card_fraud_detection_corrected.ipynb
                                       corrected EDA + model training notebook (pre-run,
                                       outputs included)

model/
  train_model.py                      standalone script version of the modeling section
  model_params.json                   fitted scaler + logistic regression coefficients

frontend/
  fraud_risk_ledger.html              self-contained browser app — open directly, no server
                                       needed. Scores transactions live using the coefficients
                                       from model_params.json (embedded in the file).
```

## What was fixed vs. the original notebook

- `transaction_id` (a meaningless sequential key) was being included in the numeric
  group-means and correlation heatmap, distorting both. Excluded now.
- `df.duplicated()` was called but never summed, so duplicate rows were never actually
  reported. Now prints the count.
- The notebook was titled a *fraud detection* notebook but only went as far as an
  unweighted, unvalidated rule-based `risk_score` (sum of 4 binary flags). Replaced/extended
  with a class-balanced logistic regression trained on a stratified 75/25 split and evaluated
  with metrics suited to a ~1.5% fraud rate.

## Model results (held-out test set, 2,500 transactions)

| Metric | Value |
|---|---|
| AUC-ROC | 0.989 |
| AUC-PR | 0.641 |
| Recall (fraud) @ 0.5 threshold | 89.5% |
| Precision (fraud) @ 0.5 threshold | 24.6% |

Strongest fraud signals: low transaction hour (late night), low device trust score,
foreign transactions, location mismatches, and high 24h transaction velocity.

Precision is intentionally lower than recall — for fraud triage, missing real fraud is
usually more costly than a false alarm that a human reviewer clears in seconds. Adjust
the decision thresholds in `frontend/fraud_risk_ledger.html` (search for `prob < 0.05`)
if you want a different tradeoff.

## Running it

**Notebook / retraining**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook notebook/credit_card_fraud_detection_corrected.ipynb
```
or, headless:
```bash
python model/train_model.py
```
Retraining regenerates `model/model_params.json`. To pick up new coefficients in the
frontend, copy the `features` / `mean` / `scale` / `coef` / `intercept` arrays from that
file into the `<script>` block at the top of `frontend/fraud_risk_ledger.html` (look for
`const FEATURES = ...`).

**Frontend**
Just open `frontend/fraud_risk_ledger.html` in a browser. No build step, no server —
the model is a plain logistic regression ported to a few lines of JS, so scoring happens
entirely client-side.
