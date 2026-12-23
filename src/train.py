"""End-to-end training, hyperparameter tuning, evaluation, and explainability pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from src.eda import run_eda
from src.preprocessing import (
    clean_dataframe,
    fit_preprocessing_artifacts,
    load_dataset,
    save_artifacts,
    transform_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cardekho_imputated.xlsx"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def evaluate_model(model: RandomForestRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute RMSE, MAE, and R2 score on test data."""
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def plot_feature_importance(model: RandomForestRegressor, feature_names: list[str], out_path: Path) -> pd.DataFrame:
    """Save a bar chart of Random Forest feature importances."""
    fi = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fi, x="importance", y="feature", ax=ax, color="#2563eb")
    ax.set_title("Random Forest Feature Importances")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return fi


def plot_actual_vs_predicted(y_test: pd.Series, y_pred: np.ndarray, out_path: Path) -> None:
    """Save scatter plot comparing actual vs predicted selling prices."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test / 1e5, y_pred / 1e5, alpha=0.45, color="#059669", edgecolors="none")
    max_val = max(float(y_test.max()), float(y_pred.max())) / 1e5
    ax.plot([0, max_val], [0, max_val], "r--", lw=2, label="Ideal Prediction (y = x)")
    ax.set_title("Actual vs. Predicted Selling Price (Test Set)")
    ax.set_xlabel("Actual Selling Price (INR Lakhs)")
    ax.set_ylabel("Predicted Selling Price (INR Lakhs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {DATA_PATH}...")
    raw_df = load_dataset(DATA_PATH)
    df = clean_dataframe(raw_df)

    print("Running Exploratory Data Analysis (EDA)...")
    eda_summary = run_eda(df, OUTPUTS_DIR / "eda")
    print(f"Dataset: {eda_summary['n_rows']} rows, {eda_summary['n_brands']} brands, {eda_summary['n_models']} models.")

    # Split into features and target before fitting target encoders / scaler
    X = df.drop(columns=["selling_price"])
    y = df["selling_price"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Fitting preprocessing pipeline on training split...")
    X_train, artifacts = fit_preprocessing_artifacts(X_train_raw, y_train)
    X_test = transform_features(X_test_raw, artifacts)

    # 1. Baseline Random Forest
    print("Training baseline RandomForestRegressor...")
    baseline_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    baseline_rf.fit(X_train, y_train)
    baseline_metrics = evaluate_model(baseline_rf, X_test, y_test)
    print(
        f"Baseline -> RMSE: {baseline_metrics['rmse']:,.2f} | "
        f"MAE: {baseline_metrics['mae']:,.2f} | R2: {baseline_metrics['r2']:.4f}"
    )

    # 2. Hyperparameter Tuning with RandomizedSearchCV
    print("Tuning hyperparameters with RandomizedSearchCV (3-fold CV)...")
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 15, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.8, 1.0],
    }
    search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=12,
        cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_rf: RandomForestRegressor = search.best_estimator_
    tuned_metrics = evaluate_model(best_rf, X_test, y_test)
    print(f"Best Params: {search.best_params_}")
    print(
        f"Tuned    -> RMSE: {tuned_metrics['rmse']:,.2f} | "
        f"MAE: {tuned_metrics['mae']:,.2f} | R2: {tuned_metrics['r2']:.4f}"
    )

    # Select whichever model performs better on unseen test RMSE
    if tuned_metrics["rmse"] <= baseline_metrics["rmse"]:
        final_model = best_rf
        final_metrics = tuned_metrics
        selected = "tuned"
    else:
        final_model = baseline_rf
        final_metrics = baseline_metrics
        selected = "baseline"

    # 3. Explainability & diagnostic plots
    fi_df = plot_feature_importance(
        final_model, artifacts["training_columns"], OUTPUTS_DIR / "feature_importance.png"
    )
    fi_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    test_preds = final_model.predict(X_test)
    plot_actual_vs_predicted(y_test, test_preds, OUTPUTS_DIR / "actual_vs_predicted.png")

    # 4. Save model & artifacts
    save_artifacts(artifacts, ARTIFACTS_DIR)
    joblib.dump(final_model, ARTIFACTS_DIR / "model.pkl", compress=3)

    metadata = {
        "selected_model": selected,
        "best_params": search.best_params_,
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
        "final_metrics": final_metrics,
        "top_5_features": fi_df.head(5).to_dict(orient="records"),
    }
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved trained model ({selected}) and artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
