"""Exploratory Data Analysis (EDA) module for Used Car Price Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def run_eda(df: pd.DataFrame, output_dir: str | Path) -> dict:
    """Compute summary statistics and save EDA visualizations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # 1. Selling price distribution (raw + log10)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df["selling_price"] / 1e5, bins=50, kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("Selling Price Distribution (Lakhs INR)")
    axes[0].set_xlabel("Selling Price (INR Lakhs)")
    axes[0].set_ylabel("Count")

    sns.histplot(np.log10(df["selling_price"]), bins=40, kde=True, ax=axes[1], color="#059669")
    axes[1].set_title("Log10 Selling Price Distribution")
    axes[1].set_xlabel("log10(Selling Price)")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out / "01_selling_price_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Vehicle age vs selling price decay
    fig, ax = plt.subplots(figsize=(10, 5))
    age_stats = df.groupby("vehicle_age")["selling_price"].agg(["mean", "median"]).reset_index()
    ax.plot(age_stats["vehicle_age"], age_stats["mean"] / 1e5, marker="o", label="Mean Price", color="#dc2626")
    ax.plot(age_stats["vehicle_age"], age_stats["median"] / 1e5, marker="s", label="Median Price", color="#2563eb")
    ax.set_title("Vehicle Age vs. Selling Price Decay")
    ax.set_xlabel("Vehicle Age (Years)")
    ax.set_ylabel("Selling Price (INR Lakhs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "02_vehicle_age_vs_price.png", dpi=150)
    plt.close(fig)

    # 3. Brand equity: Top 15 brands by listing volume and their average price
    top_brands = df["brand"].value_counts().head(15).index
    brand_df = (
        df[df["brand"].isin(top_brands)]
        .groupby("brand")["selling_price"]
        .mean()
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    (brand_df / 1e5).plot(kind="barh", ax=ax, color="#4f46e5")
    ax.set_title("Average Selling Price Across Top 15 Brands (by Volume)")
    ax.set_xlabel("Average Selling Price (INR Lakhs)")
    ax.set_ylabel("Brand")
    fig.tight_layout()
    fig.savefig(out / "03_top_brands_avg_price.png", dpi=150)
    plt.close(fig)

    # 4. Max power impact on selling price (colored by transmission type)
    fig, ax = plt.subplots(figsize=(10, 6))
    sample_df = df.sample(min(3000, len(df)), random_state=42)
    sns.scatterplot(
        data=sample_df,
        x="max_power",
        y=sample_df["selling_price"] / 1e5,
        hue="transmission_type",
        alpha=0.55,
        ax=ax,
    )
    ax.set_title("Max Power (BHP) vs. Selling Price by Transmission Type")
    ax.set_xlabel("Max Power (BHP)")
    ax.set_ylabel("Selling Price (INR Lakhs)")
    fig.tight_layout()
    fig.savefig(out / "04_max_power_vs_price.png", dpi=150)
    plt.close(fig)

    # 5. Correlation heatmap of numerical features
    num_cols = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats", "selling_price"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numerical Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(out / "05_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    summary = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_brands": int(df["brand"].nunique()),
        "n_models": int(df["model"].nunique()),
        "missing_values": {k: int(v) for k, v in df.isnull().sum().items()},
        "selling_price_stats": {
            "min": float(df["selling_price"].min()),
            "median": float(df["selling_price"].median()),
            "mean": float(df["selling_price"].mean()),
            "max": float(df["selling_price"].max()),
            "std": float(df["selling_price"].std()),
        },
        "top_correlations_with_price": {
            k: round(float(v), 4)
            for k, v in corr["selling_price"].drop("selling_price").sort_values(ascending=False).items()
        },
    }
    with open(out / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary
