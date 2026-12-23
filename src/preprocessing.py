"""Data loading, cleaning, feature engineering, and scaling for used car data."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERIC_COLS = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
CATEGORICAL_OHE_COLS = ["seller_type", "fuel_type", "transmission_type"]
UNIT_STRING_COLS = ["mileage", "engine", "max_power"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the used car dataset from Excel (.xlsx) or CSV (.csv)."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        # Check if row 0 is a title banner (e.g., 'cardekho_imputated')
        preview = pd.read_excel(path, nrows=2, header=None)
        header_row = 1 if str(preview.iloc[0, 0]).strip() == "cardekho_imputated" else 0
        df = pd.read_excel(path, header=header_row)
    else:
        df = pd.read_csv(path)

    # Drop unnamed index column if present
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    return df


def extract_numeric(value: Any) -> float:
    """Extract a leading float from a numeric value or unit-suffixed string."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    match = re.search(r"[-+]?\d*\.?\d+", str(value).strip())
    return float(match.group()) if match else np.nan


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean unit-formatted columns, normalize types, and impute missing values."""
    cleaned = df.copy()

    for col in UNIT_STRING_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(extract_numeric)

    for col in NUMERIC_COLS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if cleaned[col].isna().any():
                median_val = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(median_val)

    for col in ["brand", "model", *CATEGORICAL_OHE_COLS]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    return cleaned


def fit_preprocessing_artifacts(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit target encodings, one-hot encoding schema, and StandardScaler on train data."""
    df = X_train.copy()

    # Target encoding for high-cardinality brand and model fields
    global_mean = float(y_train.mean())
    temp = pd.DataFrame({"brand": df["brand"], "model": df["model"], "selling_price": y_train})
    brand_mapping = temp.groupby("brand")["selling_price"].mean()
    model_mapping = temp.groupby("model")["selling_price"].mean()

    df["brand_encoded"] = df["brand"].map(brand_mapping).fillna(global_mean)
    df["model_encoded"] = df["model"].map(model_mapping).fillna(global_mean)

    # One-Hot Encoding for low-cardinality categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_OHE_COLS, drop_first=True, dtype=int)

    # Drop raw text columns not used directly by the model
    drop_cols = [c for c in ["car_name", "brand", "model"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Scale continuous numerical features
    scaler = StandardScaler()
    df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])

    training_columns = df.columns.tolist()

    artifacts = {
        "scaler": scaler,
        "brand_mapping": brand_mapping,
        "model_mapping": model_mapping,
        "training_columns": training_columns,
        "global_mean": global_mean,
    }
    return df, artifacts


def transform_features(df: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    """Apply fitted target encodings, OHE alignment, and scaling to new data."""
    cleaned = clean_dataframe(df)

    global_mean = float(
        artifacts.get("global_mean", artifacts["brand_mapping"].mean())
    )
    cleaned["brand_encoded"] = (
        cleaned["brand"].map(artifacts["brand_mapping"]).fillna(global_mean)
    )
    cleaned["model_encoded"] = (
        cleaned["model"].map(artifacts["model_mapping"]).fillna(global_mean)
    )

    cleaned = pd.get_dummies(cleaned, columns=CATEGORICAL_OHE_COLS, drop_first=False, dtype=int)

    # Align to exact training column order (fills missing OHE columns with 0)
    training_columns = artifacts["training_columns"]
    aligned = cleaned.reindex(columns=training_columns, fill_value=0).copy()

    aligned[NUMERIC_COLS] = artifacts["scaler"].transform(aligned[NUMERIC_COLS])
    return aligned


def save_artifacts(artifacts: dict[str, Any], output_dir: str | Path) -> None:
    """Persist fitted preprocessing artifacts to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in ["scaler", "brand_mapping", "model_mapping", "training_columns"]:
        joblib.dump(artifacts[key], output_dir / f"{key}.pkl")


def load_artifacts(artifacts_dir: str | Path) -> dict[str, Any]:
    """Load preprocessing artifacts and trained model from disk."""
    artifacts_dir = Path(artifacts_dir)
    artifacts = {
        "scaler": joblib.load(artifacts_dir / "scaler.pkl"),
        "brand_mapping": joblib.load(artifacts_dir / "brand_mapping.pkl"),
        "model_mapping": joblib.load(artifacts_dir / "model_mapping.pkl"),
        "training_columns": joblib.load(artifacts_dir / "training_columns.pkl"),
    }
    artifacts["global_mean"] = float(artifacts["brand_mapping"].mean())
    model_path = artifacts_dir / "model.pkl"
    if model_path.exists():
        artifacts["model"] = joblib.load(model_path)
    return artifacts
