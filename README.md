# Credit Risk Engine

An interactive Streamlit app for exploring consumer credit scoring with the **Give Me Some Credit** dataset. The app estimates the probability of serious delinquency within two years, converts it to a 300–850 score, and lets users inspect model diagnostics, portfolio risk segments, and hypothetical borrower profiles.

## How it works

| Component | Implementation |
| --- | --- |
| Data preparation | Missing-value handling and feature engineering for income, debt, revolving credit utilization, and past-due payments. |
| Credit scoring | XGBoost and LightGBM are tuned with Optuna and stratified cross-validation. A logistic regression stacks their out-of-fold predictions. |
| Model diagnostics | ROC-AUC, Gini, KS, Brier score, and log loss, with ROC, precision–recall, and calibration plots. |
| Portfolio analysis | PCA and K-means divide scored borrowers into four risk segments. The dashboard displays illustrative expected loss and supports filtered CSV export. |
| Explainability | Side-by-side feature importance for XGBoost and LightGBM, plus local and global SHAP explanations for the XGBoost component. |
| Borrower simulator | Interactive what-if analysis with rule-based adjustments applied after the ensemble prediction. |

## Run locally

From the repository folder containing `credit_scoring.py`, create a virtual environment and install the app's dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install streamlit pandas numpy plotly xgboost lightgbm optuna shap scikit-learn scipy
python -m streamlit run credit_scoring.py
```

Open **Upload & Train** in the sidebar and upload both CSV files from the **Give Me Some Credit** dataset.

| File | Purpose |
| --- | --- |
| `cs-training.csv` | Labeled data. The binary target is `SeriousDlqin2yrs`. |
| `cs-test.csv` | Data to score. Use the same input columns as the training file. The target column may be absent or blank. |

Click **Initialize & Train AI Pipeline**. After training, open **Metrics Dashboard**, **Portfolio Analysis**, or **Live Simulator**. In Portfolio Analysis, **Download Filtered Results (CSV)** exports the displayed subset of scores, risk segments, and loss estimates.

## Interpreting the results

The current code tunes the base models on an 80% training split, then fits the final ensemble on the full labeled dataset before evaluating it on the earlier 20% split. Those metrics can be optimistic because the final fit includes the evaluation rows. An independent performance estimate requires keeping evaluation data separate from preprocessing, tuning, and final fitting.

Portfolio loss estimates use a fixed 45% loss given default and approximate exposure as 36 times estimated monthly debt. The borrower simulator applies additional input-based rules. Its SHAP chart explains the XGBoost component before the ensemble and rule adjustments. The app is a research and demonstration prototype.
