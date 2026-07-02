# Model Performance Log

> Append a new entry every time the model, hyperparameters, feature set, or data
> changes, or when anything is benchmarked. Newest entries at the bottom.
> All metrics below use an 80/20 train/test split with `random_state=42`, 5-fold CV.

## Current best
**Linear Regression** (all 5 features) — Test R² = **0.8446**, RMSE = 3.7640, MAE = 2.9294.
(Dropping `longitude`+`latitude` regresses to 0.8175 — see 2026-07-02 entry.)

---

## 2026-06-26 — Baseline: 3-model comparison
- **Change**: Initial build of `eoe_model.py`. Compared Linear Regression, Random
  Forest, Gradient Boosting (all in a `StandardScaler` pipeline).
- **Metrics (test set)**:
  | Model | CV R² | Test R² | RMSE | MAE |
  |---|---|---|---|---|
  | LinearRegression | 0.842 ± 0.018 | **0.8446** | 3.764 | 2.929 |
  | RandomForest | 0.802 ± 0.042 | 0.7954 | 4.319 | 3.424 |
  | GradientBoosting | 0.810 ± 0.030 | 0.7707 | 4.572 | 3.550 |
- **Verdict**: Linear Regression is best — data is near-linear (simulated). New best.

## 2026-06-26 — Hyperparameter tuning (`--tune --random-search`)
- **Change**: RandomizedSearchCV over `PARAM_GRIDS` for RF and GB.
- **Best params**:
  - RandomForest: `n_estimators=300, max_depth=10, min_samples_leaf=2, max_features=1.0`
  - GradientBoosting: `n_estimators=300, learning_rate=0.05, max_depth=2, subsample=0.7, min_samples_leaf=2`
- **Metrics (test set)**: RandomForest 0.7954 → **0.8023**; GradientBoosting 0.7707 → **0.8197**.
- **Verdict**: Tuning improved both tree models (GB notably), but neither beats
  Linear Regression (0.8446). Current best unchanged.

## 2026-06-26 — Feature ablation: drop `longitude`
- **Change**: Benchmarked dropping `longitude` (lowest importance / 0.000 correlation
  with target). 5-fold CV R² comparison.
- **Metrics**: Linear 0.8451 → 0.8446 (Δ −0.0005, noise); RandomForest 0.7984 → 0.8000
  (Δ +0.0016, slight improvement).
- **Verdict**: `longitude` carries no signal in this simulated dataset — safe to drop
  with no accuracy cost. Kept in dataset for potential future spatial analysis.

## 2026-07-02 — Feature reduction: drop `longitude` + `latitude`
- **Change**: Set `FEATURES` to the 3 environmental variables only
  (`pm25_levels`, `water_nitrates_mgL`, `agricultural_index`); dropped both geographic
  coordinates. Also made `predict_incidence` / `--predict` / docstring feature-driven so
  they track `FEATURES` automatically (previously hardcoded 5 args → crashed on run).
- **Metrics (test set, 80/20 split, seed 42, 5-fold CV)**:
  | Model | CV R² | Test R² | RMSE | MAE |
  |---|---|---|---|---|
  | LinearRegression | 0.8023 ± 0.0336 | **0.8175** | 4.0786 | 3.1890 |
  | GradientBoosting | 0.7566 ± 0.0325 | 0.7609 | 4.6686 | 3.6779 |
  | RandomForest | 0.7554 ± 0.0394 | 0.7523 | 4.7517 | 3.8325 |
- **Verdict**: Regression vs. current best (Linear, 5 features: 0.8446 → 0.8175, Δ −0.0271).
  Unlike `longitude` alone, `latitude` carries real signal in this dataset, so dropping
  both costs accuracy. Linear Regression still the best model of the three. **Current best
  unchanged** (5-feature Linear Regression).
