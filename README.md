# EoE Incidence Predictive Model

Predicts **eosinophilic esophagitis (EoE) incidence per 100k** from environmental and
geographic variables in a simulated Ontario dataset
(`simulated_eoe_ontario_data.csv`, 500 rows). The program
[`eoe_model.py`](eoe_model.py) trains and compares three regression models, picks the
best by test R², and produces diagnostic plots.

## Features & target

| Role | Columns |
|---|---|
| **Features** | `longitude`, `latitude`, `pm25_levels`, `water_nitrates_mgL`, `agricultural_index` |
| **Target** | `eoe_incidence_per_100k` |

Each model runs inside a `StandardScaler` pipeline. Evaluation uses an **80/20
train/test split** with `random_state=42` and **5-fold cross-validation**.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python3 eoe_model.py                        # train + compare baseline models
python3 eoe_model.py --tune                 # hyperparameter-tune the tree models
python3 eoe_model.py --tune --random-search # faster RandomizedSearchCV
python3 eoe_model.py --predict -78.0 44.2 10.7 4.3 0.5   # ad-hoc prediction
```

The `--predict` values are given in `FEATURES` order:
`longitude latitude pm25_levels water_nitrates_mgL agricultural_index`.

## Benchmarking

Baseline comparison (test set, 80/20 split, seed 42):

| Model | CV R² | Test R² | RMSE | MAE |
|---|---|---|---|---|
| **LinearRegression** | 0.8418 ± 0.0183 | **0.8446** | **3.7640** | **2.9294** |
| RandomForest | 0.8020 ± 0.0422 | 0.7954 | 4.3185 | 3.4244 |
| GradientBoosting | 0.8095 ± 0.0299 | 0.7707 | 4.5719 | 3.5500 |

**Current best: Linear Regression — Test R² = 0.8446.**

Hyperparameter tuning (`--tune --random-search`) lifts the tree models
(GradientBoosting → 0.8197, RandomForest → 0.8023) but neither overtakes Linear
Regression. See [`MODEL_LOG.md`](MODEL_LOG.md) for the full experiment history.

## Findings

- **The relationship is essentially linear.** Because the data is simulated,
  plain Linear Regression beats both tree ensembles even after tuning — the
  extra flexibility of RF/GB only adds variance here.
- **Water nitrates and PM2.5 dominate.** They have the strongest correlations
  with incidence (0.64 and 0.62) and the largest scaled coefficients. Agricultural
  index and latitude contribute modestly.
- **`longitude` carries no signal** (≈0.00 correlation, smallest coefficient).
  Dropping it alone costs no accuracy.
- **`latitude` does carry signal.** Dropping *both* coordinates regresses test
  R² from 0.8446 → 0.8175, so the full 5-feature set remains the best config.

### Predicted vs. Actual
![Predicted vs Actual](predicted_vs_actual.png)

### Residuals
![Residuals](residuals.png)

### Feature Importance
![Feature Importance](feature_importance.png)

## Files

| File | Purpose |
|---|---|
| [`eoe_model.py`](eoe_model.py) | Main training / comparison / prediction program |
| [`MODEL_LOG.md`](MODEL_LOG.md) | Chronological log of every experiment and result |
| `simulated_eoe_ontario_data.csv` | Simulated Ontario dataset (500 rows) |
| `requirements.txt` | Python dependencies |
