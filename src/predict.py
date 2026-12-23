"""Reusable inference pipeline for Used Car Price Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing import load_artifacts, transform_features

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class UsedCarPricePredictor:
    """End-to-end inference wrapper for predicting used car selling prices."""

    def __init__(self, artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts = load_artifacts(artifacts_dir)
        if "model" not in self.artifacts:
            raise FileNotFoundError(
                f"Trained model not found in {artifacts_dir}. Run `python -m src.train` first."
            )
        self.model = self.artifacts["model"]

    def predict(self, cars: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame) -> list[float]:
        """Predict selling_price (INR) for one or more raw car attribute dictionaries or a DataFrame."""
        if isinstance(cars, dict):
            df = pd.DataFrame([cars])
        elif isinstance(cars, list):
            df = pd.DataFrame(cars)
        else:
            df = cars.copy()

        X_processed = transform_features(df, self.artifacts)
        preds = self.model.predict(X_processed)
        return [round(float(p), 2) for p in preds]


def predict_car_price(
    car_attributes: dict[str, Any],
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> float:
    """Convenience function to predict the selling price of a single sample car."""
    predictor = UsedCarPricePredictor(artifacts_dir=artifacts_dir)
    return predictor.predict(car_attributes)[0]


if __name__ == "__main__":
    sample_cars = [
        {
            "car_name": "Maruti Swift",
            "brand": "Maruti",
            "model": "Swift",
            "vehicle_age": 4,
            "km_driven": 35000,
            "seller_type": "Individual",
            "fuel_type": "Petrol",
            "transmission_type": "Manual",
            "mileage": "21.21 kmpl",
            "engine": "1197 cc",
            "max_power": "81.8 bhp",
            "seats": 5,
        },
        {
            "car_name": "Hyundai Creta",
            "brand": "Hyundai",
            "model": "Creta",
            "vehicle_age": 3,
            "km_driven": 28000,
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Automatic",
            "mileage": "17.01 kmpl",
            "engine": "1582 cc",
            "max_power": "126.2 bhp",
            "seats": 5,
        },
        {
            "car_name": "Toyota Fortuner",
            "brand": "Toyota",
            "model": "Fortuner",
            "vehicle_age": 5,
            "km_driven": 65000,
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Automatic",
            "mileage": "12.9 kmpl",
            "engine": "2755 cc",
            "max_power": "174.5 bhp",
            "seats": 7,
        },
    ]

    predictor = UsedCarPricePredictor()
    predictions = predictor.predict(sample_cars)
    print("=== Sample Used Car Price Predictions ===")
    for car, price in zip(sample_cars, predictions):
        print(
            f"{car['car_name']} ({car['vehicle_age']} yrs, {car['fuel_type']}, "
            f"{car['transmission_type']}, {car['km_driven']:,} km) -> INR {price:,.2f} "
            f"({price / 1e5:.2f} Lakhs)"
        )
