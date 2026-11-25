# Alzheimer's Disease & Healthy Aging ML Project

Predicting population-level **Subjective Cognitive Decline (SCD)** prevalence among older adults across U.S. demographic cohorts using routine CDC health indicators — built from scratch with **pure Python and NumPy** (no `pandas` or `scikit-learn` in preprocessing or modeling).

## Project Structure

```text
alzheimers_ml/
├── data/
│   ├── raw/                        # CDC BRFSS raw CSV + dev sample
│   └── processed/                  # alzheimers_processed.npz, train.csv, test.csv, best_hyperparams.json
├── models/
│   ├── multilinear_regression.ipynb # Normal Equation + L2 (Ridge) regularization
│   ├── ensemble.ipynb               # Vectorized Decision Tree & Random Forest Regressor
│   └── neural_network.ipynb         # 2-layer ReLU Neural Network with Adam + L2 weight decay
├── data_exploration.ipynb           # Initial EDA (uses pandas/seaborn for exploration only)
├── preprocessing.ipynb              # Pure-NumPy cleaning, pivoting, split, imputer, OHE, MinMaxScaler
├── hyperparameter_tuning.ipynb      # 5-fold CV tuning strictly on X_train + validation curves
└── model_comparison.ipynb           # Non-Tuned vs. Tuned evaluation, plots, risk factors & error analysis
```

## How to Run

1. **`data_exploration.ipynb`** — Explore schema, missing values, redundant columns, and topic distributions.
2. **`preprocessing.ipynb`** — Clean, pivot long-format topics into wide cohorts (`3,376` cohorts × `111` features), split 80/20, impute medians, one-hot encode demographics, min-max scale, and export to `data/processed/`.
3. **`hyperparameter_tuning.ipynb`** — Run 5-fold cross-validation on `X_train` (`2,701` rows) and save winning parameters to `data/processed/best_hyperparams.json`.
4. **`model_comparison.ipynb`** — Compare Non-Tuned vs. Tuned models on the held-out test set (`675` rows).

## Final Test Set Results (Non-Tuned vs. Tuned)

| Model | Version | Hyperparameters | Test MSE | Test RMSE | Test MAE | Test R² | Test Adj R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Multilinear Regression** | Non-Tuned | `alpha=0.0` | 9.2934 | 3.0485 | 1.6915 | 0.4679 | 0.3629 |
| **Multilinear Regression** | **Tuned** | `alpha=5.0` | 9.2514 | 3.0416 | 1.6478 | 0.4703 | 0.3658 |
| **Random Forest** | Non-Tuned | `n=10, depth=5, split=2` | 10.0231 | 3.1659 | 1.8859 | 0.4261 | 0.3129 |
| **Random Forest** | **Tuned** | `n=30, depth=20, split=5` | 8.6605 | 2.9429 | 1.5191 | 0.5041 | 0.4063 |
| **Neural Network** | Non-Tuned | `h=32, lr=0.005, ep=500, l2=0.0` | 9.3018 | 3.0499 | 1.6520 | 0.4674 | 0.3624 |
| **Neural Network** | **Tuned** | `h=128, lr=0.01, ep=800, l2=0.01` | **7.3043** | **2.7027** | **1.4448** | **0.5818** | **0.4993** |
