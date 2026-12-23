<h1 align="center">Team Analytics Avengers</h1>

# Used Car Price Prediction (Random Forest Regressor)

End-to-end supervised continuous regression pipeline for estimating the fair market listing price (`selling_price`) of pre-owned vehicles in India.

## Project Structure

- [data/cardekho_imputated.xlsx](data/cardekho_imputated.xlsx): Used car dataset (15,411 listings, 13 features + target `selling_price`).
- [src/preprocessing.py](src/preprocessing.py): Dataset loading, numeric unit stripping (`kmpl`, `cc`, `bhp`), missing value imputation, target encoding (`brand`, `model`), one-hot encoding (`seller_type`, `fuel_type`, `transmission_type`), and `StandardScaler`.
- [src/eda.py](src/eda.py): Exploratory Data Analysis summary statistics and plots (`outputs/eda/`).
- [src/train.py](src/train.py): Train/test split, baseline & `RandomizedSearchCV`-tuned `RandomForestRegressor`, RMSE / MAE / $R^2$ evaluation, feature importance extraction, and artifact saving.
- [src/predict.py](src/predict.py): Reusable `UsedCarPricePredictor` & `predict_car_price()` inference pipeline with sample car valuations.
- [used_car_price_prediction.ipynb](used_car_price_prediction.ipynb): Interactive Jupyter Notebook walkthrough of the full workflow.
- [artifacts/](artifacts): Saved `model.pkl`, `scaler.pkl`, `brand_mapping.pkl`, `model_mapping.pkl`, and `training_columns.pkl`.
- [outputs/](outputs): Saved EDA charts, feature importance chart/CSV, actual-vs-predicted plot, and `metrics.json`.

## Quickstart

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Train model, run EDA, and save artifacts
python -m src.train

# 3. Run sample car price predictions
python -m src.predict
```
