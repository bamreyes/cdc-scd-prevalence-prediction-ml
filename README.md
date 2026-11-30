# Alzheimer's Disease & Healthy Aging ML Project

Predicting population-level **Subjective Cognitive Decline (SCD)** prevalence among older adults across U.S. demographic cohorts using routine CDC health indicators — built from scratch with **pure Python and NumPy** (no `pandas` or `scikit-learn` in preprocessing or modeling).

## Project Structure

```text
alzheimers_ml/
├── data/
│   ├── raw/                        # CDC BRFSS raw CSV + dev sample
│   └── processed/                  # alzheimers_processed.npz, train.csv, test.csv, best_hyperparams.json
├── docs/
│   ├── index.html                   # GitHub Pages project report
│   └── assets/                      # Exported comparison & validation figures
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
   
## Methods

**Multilinear Regression**

**Random Forest Regression (Ensemble)**
* A random forest averages many decision trees, each trained on a different random view of the data. A single tree predicts a number by repeatedly splitting the rows on one feature and one cutoff, choosing the split that most reduces the variance of the target. Each leaf predicts the mean target of the rows that land in it. Each tree trains on a bootstrap sample (rows drawn with replacement). At each split a tree only considers a random subset of the features. The forest's prediction is the average of all trees, which cancels much of the individual trees' noise.

_Implementation:_ The model is built from scratch with `NumPy` only. The `Node` class stores either a split (feature index and threshold) or a leaf value. `DecisionTreeRegressor` grows the tree recursively. It stops at max_depth, when a node has fewer than `min_samples_split` rows, or when all targets in a node are equal. `best_split` tries every distinct value of each sampled feature as a threshold and keeps the one with the largest variance reduction. `RandomForestRegressor` trains `n_estimators` trees on bootstrap samples, with `max_features` defaulting to one third of the features. It averages their predictions, and it sums each tree's variance reduction per feature to compute the feature importances.

**Neural Network**
* Inspired by how the human brain thinks, our Neural Network uses connected artificial neurons that adjust themselves over many rounds until they output the desired percentage. It is the most flexible of the three models, letting us test whether a non-linear model actually predicts better on a dataset of this size.

_Implementation:_ Built from scratch in `NumPy` as a 2-layer network (`111` inputs -> ReLU hidden layer -> `1` linear output), trained to minimize MSE via backpropagation and the Adam optimizer with L2 weight decay to prevent overfitting. Its tunable parameters are `hidden_dim`, `lr`, `epochs`, and `l2`.

## Experimental setup

**Data**
* Source: CDC *Alzheimer's Disease and Healthy Aging Data* (BRFSS) — `284,142 × 31` raw rows reshaped into `3,376` groups × `111` features (`76` one-hot categorical + `35` scaled numeric health topics), predicting Subjective Cognitive Decline (SCD) prevalence (%).
 
**Data splits**
 
| Split | Rows |
| :--- | :---: |
| Train | 2,701 (80%) |
| Test | 675 (20%) |
 
**Metrics**
 
| Metric | Definition |
| :--- | :--- |
| MSE | mean of `(actual − predicted)²` |
| RMSE | `√MSE` |
| MAE | mean of `\|actual − predicted\|` |
| R² | `1 − SSE / SST` |
| Adj. R² | `1 − (1 − R²)(n − 1) / (n − p − 1)` |
 
**Hyperparameters**
* Tuned via 5-fold cross-validation strictly on `X_train` (`2,701` rows) and exported to `data/processed/best_hyperparams.json`:
  * **Multilinear Regression:** `alpha = 5.0` (tested `0.0, 0.1, 1.0, 5.0, 10.0, 20.0`)
  * **Random Forest:** `n_estimators = 30, max_depth = 20, min_samples_split = 5`
  * **Neural Network:** `hidden_dim = 128, lr = 0.01, epochs = 800, l2 = 0.01`

## Final Test Set Results (Non-Tuned vs. Tuned)

| Model | Version | Hyperparameters | Test MSE | Test RMSE | Test MAE | Test R² | Test Adj R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Multilinear Regression** | Non-Tuned | `alpha=0.0` | 9.2934 | 3.0485 | 1.6915 | 0.4679 | 0.3629 |
| **Multilinear Regression** | **Tuned** | `alpha=5.0` | 9.2514 | 3.0416 | 1.6478 | 0.4703 | 0.3658 |
| **Random Forest** | Non-Tuned | `n=10, depth=5, split=2` | 10.0231 | 3.1659 | 1.8859 | 0.4261 | 0.3129 |
| **Random Forest** | **Tuned** | `n=30, depth=20, split=5` | 8.6605 | 2.9429 | 1.5191 | 0.5041 | 0.4063 |
| **Neural Network** | Non-Tuned | `h=32, lr=0.005, ep=500, l2=0.0` | 9.3018 | 3.0499 | 1.6520 | 0.4674 | 0.3624 |
| **Neural Network** | **Tuned** | `h=128, lr=0.01, ep=800, l2=0.01` | **7.3043** | **2.7027** | **1.4448** | **0.5818** | **0.4993** |

## Important Links
* [GitHub Pages Report](https://jbyabo.github.io/cmsc-170-project/)
* [Project Repository](https://github.com/jbyabo/cmsc-170-project)
* [Canva Slides](https://canva.link/xwsil70is3nnaae)
