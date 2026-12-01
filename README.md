# Alzheimer's Disease & Healthy Aging ML Project

Predicting population-level **Subjective Cognitive Decline (SCD)** prevalence among older adults across U.S. demographic cohorts using routine CDC health indicators — built from scratch with **pure Python and NumPy** (no `pandas` or `scikit-learn` in preprocessing or modeling).

## Problem Statement

Early detection of cognitive decline is critical for timely intervention, yet direct screening is expensive and resource-intensive. Modeling Subjective Cognitive Decline (SCD) prevalence using routinely collected behavioral and chronic health indicators enables scalable, population-level risk surveillance across different population groups.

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

The data and the trends undergo analysis via multilinear regression, random forest regression, and a neural network to evaluate whether population health indicators combine additively or interact non-linearly to drive cognitive decline rates.

**Multilinear Regression (Ordinary Least Squares / Ridge)**

- Multilinear regression models a continuous target variable as a weighted linear combination of multiple input features plus a baseline intercept (bias). During training, the model finds the optimal set of feature weights ($\beta$) that minimizes the sum of squared residuals between the predicted values and the actual targets. To generate predictions for new data, it multiplies each feature value by its corresponding learned weight and sums them with the intercept.

_Implementation:_ The model is built from scratch with `NumPy`. The `MultilinearRegression` class stores the learned parameter vector (`beta`). A helper method `_add_intercept` prepends a column of ones to the input matrix to account for the bias term. `fit` solves the normal equations analytically: it computes $X^T X$ and $X^T y$, and computes $\beta = (X^T X + \alpha I)^{+} X^T y$ via the Moore-Penrose pseudoinverse (`np.linalg.pinv`) for numerical stability. `predict` augments new inputs with the intercept column and computes the dot product with `beta`, while a separate breakdown routine extracts individual feature contributions ($b_j x_j$) alongside the intercept ($b_0$) to show how each factor sums to the final prediction ($\hat{y}$).

**Random Forest Regression (Ensemble)**

- A random forest averages many decision trees, each trained on a different random view of the data. A single tree predicts a number by repeatedly splitting the rows on one feature and one cutoff, choosing the split that most reduces the variance of the target. Each leaf predicts the mean target of the rows that land in it. Each tree trains on a bootstrap sample (rows drawn with replacement). At each split a tree only considers a random subset of the features. The forest's prediction is the average of all trees, which cancels much of the individual trees' noise.

_Implementation:_ The model is built from scratch with `NumPy` only. The `Node` class stores either a split (feature index and threshold) or a leaf value. `DecisionTreeRegressor` grows the tree recursively. It stops at max_depth, when a node has fewer than `min_samples_split` rows, or when all targets in a node are equal. `best_split` tries every distinct value of each sampled feature as a threshold and keeps the one with the largest variance reduction. `RandomForestRegressor` trains `n_estimators` trees on bootstrap samples, with `max_features` defaulting to one third of the features. It averages their predictions, and it sums each tree's variance reduction per feature to compute the feature importances.

**Neural Network**

- Inspired by how the human brain thinks, our Neural Network uses connected artificial neurons that adjust themselves over many rounds until they output the desired percentage. It is the most flexible of the three models, letting us test whether a non-linear model actually predicts better on a dataset of this size.

_Implementation:_ Built from scratch in `NumPy` as a 2-layer network (`111` inputs -> ReLU hidden layer -> `1` linear output), trained to minimize MSE via backpropagation and the Adam optimizer with L2 weight decay to prevent overfitting. Its tunable parameters are `hidden_dim`, `lr`, `epochs`, and `l2`.

## Experimental setup

**Data**

- Source: CDC _Alzheimer's Disease and Healthy Aging Data_ (BRFSS) — `284,142 × 31` raw rows reshaped into `3,376` groups × `111` features (`76` one-hot categorical + `35` scaled numeric health topics), predicting Subjective Cognitive Decline (SCD) prevalence (%).

**Data splits**

| Split |    Rows     |
| :---- | :---------: |
| Train | 2,701 (80%) |
| Test  |  675 (20%)  |

**Metrics**

| Metric  | Definition                          |
| :------ | :---------------------------------- |
| MSE     | mean of `(actual − predicted)²`     |
| RMSE    | `√MSE`                              |
| MAE     | mean of `\|actual − predicted\|`    |
| R²      | `1 − SSE / SST`                     |
| Adj. R² | `1 − (1 − R²)(n − 1) / (n − p − 1)` |

**Hyperparameters**

- Tuned via 5-fold cross-validation strictly on `X_train` (`2,701` rows) and exported to `data/processed/best_hyperparams.json`:
  - **Multilinear Regression:** `alpha = 5.0` (tested `0.0, 0.1, 1.0, 5.0, 10.0, 20.0`)
  - **Random Forest:** `n_estimators = 30, max_depth = 20, min_samples_split = 5`
  - **Neural Network:** `hidden_dim = 128, lr = 0.01, epochs = 800, l2 = 0.01`

## Final Test Set Results (Non-Tuned vs. Tuned)

| Model                      | Version   | Hyperparameters                   |  Test MSE  | Test RMSE  |  Test MAE  |  Test R²   | Test Adj R² |
| :------------------------- | :-------- | :-------------------------------- | :--------: | :--------: | :--------: | :--------: | :---------: |
| **Multilinear Regression** | Non-Tuned | `alpha=0.0`                       |   9.2934   |   3.0485   |   1.6915   |   0.4679   |   0.3629    |
| **Multilinear Regression** | **Tuned** | `alpha=5.0`                       |   9.2514   |   3.0416   |   1.6478   |   0.4703   |   0.3658    |
| **Random Forest**          | Non-Tuned | `n=10, depth=5, split=2`          |  10.0231   |   3.1659   |   1.8859   |   0.4261   |   0.3129    |
| **Random Forest**          | **Tuned** | `n=30, depth=20, split=5`         |   8.6605   |   2.9429   |   1.5191   |   0.5041   |   0.4063    |
| **Neural Network**         | Non-Tuned | `h=32, lr=0.005, ep=500, l2=0.0`  |   9.3018   |   3.0499   |   1.6520   |   0.4674   |   0.3624    |
| **Neural Network**         | **Tuned** | `h=128, lr=0.01, ep=800, l2=0.01` | **7.3043** | **2.7027** | **1.4448** | **0.5818** | **0.4993**  |

## Discussion

#### Why the methods performed the way they did

A higher R² means that the models explains more of the variation of the target. In this project, it means that the model does a better job of telling high-SCD cohorts from low-SCD ones. RMSE and MAE only tells the typical miss in percentage points.

- **Multilinear Regression (`0.4703 R²`):** This is a straight-line model, so it adds up the effect of each feature separately. It cannot capture cases wherein a health indicator matters in some states or demographic groups more than others. The small decrease in tuning fits this narrative (MSE `9.2934 -> 9.2514`).
- **Random Forest (`0.4703 R²`):** The untuned forest (`n=10, depth=5`) had higher MSE (`10.0231`), RMSE (`3.1659`), MAE (`1.8859`), and lower R² (`0.4261`) and adjusted R² (`0.3129`) when comparing to the Multilinear regression model. This is because shallow trees split the data into too few groups and make step-like predictions. Tuning to deeper trees (`n=30, depth=20`) had lower MSE (`8.6605`), RMSE (`2.9429`), MAE (`1.5191`), and higher R² (`0.5041`) and adjusted R² (`0.4063`). This is because deeper trees can pick out interactions and thresholds that a linear model misses.
- **Neural Network (`0.5818 R²`):** This model scored the highest fit and generalized (learned patterns) best. Its hidden RelU layer can combine features into non-linear patterns, handling continuous features more gracefully than a tree's steps. A wider layer (`h=128`) and more epochs (`ep=800`) let it learn more complex relationships. The untuned model had almost the same R² score as the linear model (`0.4679') suggesting that the network (that small) behaves almost like a straight line.

#### Limitations

- Even with the best model with an R² score of `0.5818`, 42% of the variance is still unexplained
- The data is cohort-level (year, state, demographic) so the results describe populations and not individuals/causes
- The split is a single random 80/20 split, so cohots from the same state and year can appear in both train and test.

#### Improvements

- Instead of a randomized data split, the training data can instead be grouped geographically or temporally to test how well the models generalize and translate to new regions or future years.
- Add interactions between key health indicators (like age and heart disease) to provide if providing more explicit interactions for multilinear regression data accounts for the discrepancy with the neural network results.
- Fill missing values using subgroup medians and weight the loss function by survey sample size so larger cohorts carry more weight.

## Conclusion

- This project dealt with using routine CDC health indicators can predict **Subjective Cognitive Decline (SCD)** prevalence among older adults across U.S. demographic cohorts.
- All three predicted better than simply guessing the average prevalence (given by moderate R² across all models).
- The tuned Neural Network scored the highest on the test set (RMSE `2.7027`, MAE `1.4448`, R² `0.5818`), with an MSE 21.05% lower than tuned Multilinear Regression. Tuned Random Forest was second with an R² of `0.5041` and tuned Multilinear Regression last with an R² of `0.4703`.
- Tuning mattered for the non-linear models. Multilinear Regression barely changed (`R² 0.4679` to `0.4703`), which suggests a linear model had reached its ceiling on this data. The Random Forest improved from `0.4261` to `0.5041`, and the Neural Network from `0.4674` to `0.5818`. This suggests that the relationship between health indicators and SCD prevalence is **not purely linear**.

## Important Links

- [GitHub Pages Report](https://jbyabo.github.io/cmsc-170-project/)
- [Project Repository](https://github.com/jbyabo/cmsc-170-project)
- [Canva Slides](https://canva.link/xwsil70is3nnaae)
