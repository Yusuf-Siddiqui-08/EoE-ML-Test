"""
EoE Incidence Predictive Model (scikit-learn)
=============================================

Builds and compares regression models that predict eosinophilic esophagitis (EoE)
incidence per 100k from environmental / geographic variables in the simulated
Ontario dataset.

Usage
-----
    python3 eoe_model.py                       # train + compare baseline models
    python3 eoe_model.py --tune                # also hyperparameter-tune for best accuracy
    python3 eoe_model.py --tune --random-search# use RandomizedSearchCV instead of full grid
    python3 eoe_model.py --predict 10.7 4.3 0.5   # ad-hoc prediction

The values passed to --predict are, in order (see FEATURES below):
    pm25_levels water_nitrates_mgL agricultural_index
"""

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless / file-only backend
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "simulated_eoe_ontario_data.csv"
TARGET = "eoe_incidence_per_100k"
FEATURES = [
    "longitude",
    "latitude",
    "pm25_levels",
    "water_nitrates_mgL",
    "agricultural_index",
]
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Tuning / search settings
SCORING = "r2"            # metric optimized by cross-validation and the searches
RANDOM_SEARCH_ITERS = 30  # number of samples drawn by RandomizedSearchCV
N_JOBS = -1               # parallel workers for the searches (-1 = all cores)

# Plotting / output settings
PLOT_DPI = 120
PLOT_PREDICTED_VS_ACTUAL = "predicted_vs_actual.png"
PLOT_RESIDUALS = "residuals.png"
PLOT_FEATURE_IMPORTANCE = "feature_importance.png"

# Each model lives in a Pipeline so feature scaling is applied uniformly.
# (Scaling matters for LinearRegression; it's harmless for the tree models.)
def build_models():
    return {
        "LinearRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RandomForestRegressor(random_state=RANDOM_STATE)),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
            ]
        ),
    }


# ---------------------------------------------------------------------------
# Hyperparameter grids — EDIT THESE to fine-tune for maximum accuracy.
# Keys are prefixed with "model__" because the estimator lives inside a Pipeline
# step named "model".
# ---------------------------------------------------------------------------
PARAM_GRIDS = {
    "RandomForest": {
        "model__n_estimators": [100, 300, 500],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 1.0],
    },
    "GradientBoosting": {
        "model__n_estimators": [100, 300, 500],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__min_samples_leaf": [1, 2, 4],
    },
    # LinearRegression has no meaningful hyperparameters to tune here.
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def explore(df):
    print("=" * 70)
    print("DATA OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("Summary statistics:")
    print(df.describe().round(3).to_string())
    print("\nCorrelation of each feature with the target "
          f"({TARGET}):")
    corr = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET).sort_values(
        key=lambda s: s.abs(), ascending=False
    )
    print(corr.round(3).to_string())
    print()


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return {
        "R2": r2_score(y_test, preds),
        "RMSE": rmse,
        "MAE": mean_absolute_error(y_test, preds),
    }


def tune_model(name, pipeline, X_train, y_train, random_search=False):
    """Search PARAM_GRIDS[name] and return the best fitted estimator + info."""
    grid = PARAM_GRIDS[name]
    if random_search:
        search = RandomizedSearchCV(
            pipeline,
            grid,
            n_iter=RANDOM_SEARCH_ITERS,
            scoring=SCORING,
            cv=CV_FOLDS,
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
        )
    else:
        search = GridSearchCV(
            pipeline, grid, scoring=SCORING, cv=CV_FOLDS, n_jobs=N_JOBS
        )
    search.fit(X_train, y_train)
    # Strip the "model__" prefix for cleaner printing.
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"  [{name}] best CV R2 = {search.best_score_:.4f}")
    print(f"  [{name}] best params = {best_params}")
    return search.best_estimator_, search.best_score_


# ---------------------------------------------------------------------------
# Feature importance / coefficients
# ---------------------------------------------------------------------------
def get_importances(fitted_pipeline):
    """Return a Series of importances (tree) or |coefficients| (linear)."""
    est = fitted_pipeline.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
        label = "Feature importance"
    elif hasattr(est, "coef_"):
        values = np.abs(est.coef_)
        label = "|Coefficient| (scaled)"
    else:
        return None, None
    return pd.Series(values, index=FEATURES).sort_values(ascending=False), label


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(best_name, best_model, X_test, y_test):
    preds = best_model.predict(X_test)
    residuals = y_test - preds

    # 1. Predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds, alpha=0.6, edgecolor="k", linewidth=0.3)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "r--", label="perfect prediction")
    ax.set_xlabel("Actual EoE incidence per 100k")
    ax.set_ylabel("Predicted EoE incidence per 100k")
    ax.set_title(f"Predicted vs Actual — {best_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PREDICTED_VS_ACTUAL, dpi=PLOT_DPI)
    plt.close(fig)

    # 2. Residuals
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(preds, residuals, alpha=0.6, edgecolor="k", linewidth=0.3)
    ax.axhline(0, color="r", linestyle="--")
    ax.set_xlabel("Predicted EoE incidence per 100k")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"Residual Plot — {best_name}")
    fig.tight_layout()
    fig.savefig(PLOT_RESIDUALS, dpi=PLOT_DPI)
    plt.close(fig)

    # 3. Feature importance
    importances, label = get_importances(best_model)
    if importances is not None:
        fig, ax = plt.subplots(figsize=(7, 5))
        importances.iloc[::-1].plot.barh(ax=ax, color="steelblue")
        ax.set_xlabel(label)
        ax.set_title(f"Feature Importance — {best_name}")
        fig.tight_layout()
        fig.savefig(PLOT_FEATURE_IMPORTANCE, dpi=PLOT_DPI)
        plt.close(fig)

    print(f"\nSaved plots: {PLOT_PREDICTED_VS_ACTUAL}, {PLOT_RESIDUALS}, "
          f"{PLOT_FEATURE_IMPORTANCE}")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_incidence(model, *feature_values):
    """Predict EoE incidence per 100k for one set of input variables.

    Positional values must be given in the same order as FEATURES.
    """
    if len(feature_values) != len(FEATURES):
        raise ValueError(
            f"Expected {len(FEATURES)} values ({', '.join(FEATURES)}), "
            f"got {len(feature_values)}."
        )
    row = pd.DataFrame([list(feature_values)], columns=FEATURES)
    return float(model.predict(row)[0])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(tune=False, random_search=False):
    df = load_data()
    explore(df)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train rows: {len(X_train)}  |  Test rows: {len(X_test)}\n")

    models = build_models()
    results = {}      # name -> metrics dict
    fitted = {}       # name -> fitted estimator

    print("=" * 70)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 70)
    for name, pipeline in models.items():
        print(f"\n>>> {name}")

        # Cross-validated R2 on the training set (baseline pipeline).
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=CV_FOLDS, scoring=SCORING
        )
        print(f"  CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Optional hyperparameter tuning for the tree-based models.
        if tune and name in PARAM_GRIDS:
            print("  Tuning hyperparameters...")
            best_estimator, _ = tune_model(
                name, pipeline, X_train, y_train, random_search=random_search
            )
        else:
            best_estimator = pipeline.fit(X_train, y_train)

        metrics = evaluate(best_estimator, X_test, y_test)
        results[name] = metrics
        fitted[name] = best_estimator
        print(f"  Test  R2: {metrics['R2']:.4f}  |  RMSE: {metrics['RMSE']:.4f}"
              f"  |  MAE: {metrics['MAE']:.4f}")

    # ---- Ranked comparison table ----
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (ranked by test R2)")
    print("=" * 70)
    table = pd.DataFrame(results).T.sort_values("R2", ascending=False)
    print(table.round(4).to_string())

    best_name = table.index[0]
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name} (test R2 = {results[best_name]['R2']:.4f})")

    # ---- Feature importance / coefficients of the best model ----
    importances, label = get_importances(best_model)
    if importances is not None:
        print(f"\n{label} ({best_name}):")
        print(importances.round(4).to_string())

    # ---- Plots ----
    make_plots(best_name, best_model, X_test, y_test)

    # ---- Example prediction ----
    example = df[FEATURES].mean()
    pred = predict_incidence(best_model, *example.values)
    print("\nExample prediction for the dataset's mean feature values:")
    print(example.round(3).to_string())
    print(f"  -> Predicted EoE incidence per 100k: {pred:.2f}")

    return best_model


def main():
    parser = argparse.ArgumentParser(
        description="Predict EoE incidence per 100k from environmental variables."
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter search to fine-tune for maximum accuracy.",
    )
    parser.add_argument(
        "--random-search",
        action="store_true",
        help="Use RandomizedSearchCV (faster) instead of full GridSearchCV when tuning.",
    )
    parser.add_argument(
        "--predict",
        nargs=len(FEATURES),
        type=float,
        metavar=tuple(f.upper() for f in FEATURES),
        help="Predict for one set of inputs, in FEATURES order: "
             + " ".join(FEATURES),
    )
    args = parser.parse_args()

    best_model = run(tune=args.tune, random_search=args.random_search)

    if args.predict:
        value = predict_incidence(best_model, *args.predict)
        print("\n" + "=" * 70)
        print("AD-HOC PREDICTION")
        print("=" * 70)
        labels = dict(zip(FEATURES, args.predict))
        for k, v in labels.items():
            print(f"  {k}: {v}")
        print(f"  -> Predicted EoE incidence per 100k: {value:.2f}")


if __name__ == "__main__":
    main()
