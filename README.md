# Delhi Electricity Demand Forecasting

## Project Overview
Retrieval-augmented time-series forecasting for rare-event electricity demand prediction in Delhi.

## Data Sources
- Electricity demand: NITI Aayog India Climate and Energy Dashboard (ICED).
- Weather: ERA5 historical weather data retrieved through Open-Meteo.
- Weather represents one ERA5 grid point near central Delhi, not a spatial average.

## Forecasting Setup
- Lookback: 168 hours.
- Forecast horizon: 24 hours.
- Training: 2019–2022.
- Validation: 2023.
- Testing: 2024.
- Rare-day categories: high temperature and holidays.

## Models
Chronos-3 demand-only, Chronos-3 historical covariates, KNN, daily seasonal naive, LightGBM, retrieval analogue, and Chronos-3 + retrieval ensemble (90:10).

## 2024 Test Results

| Model | MAE (MW) | RMSE (MW) |
|---|---:|---:|
| Chronos-3 demand-only | 179.62 | 270.69 |
| Chronos-3 historical covariates | 179.54 | 271.47 |
| KNN | 219.75 | 320.37 |
| Daily seasonal naive | 230.03 | 334.94 |
| LightGBM | 245.68 | 370.54 |
| Retrieval analogue | 362.87 | 505.40 |
| Chronos-3 + Retrieval (90:10) | 180.63 | 267.30 |

The ensemble has slightly better RMSE but slightly worse MAE than demand-only Chronos-3. The result is mixed, not a consistent improvement.

## Dashboard
Sections:
1. Project overview
2. Model comparison
3. Rare-day analysis
4. Forecast explorer
5. Methodology and limitations

## Run Locally
Install dependencies:

    pip install -r requirements.txt

Launch:

    streamlit run app.py

## Limitations
- Weather represents one ERA5 grid point.
- Evaluation covers one city and one held-out test year.
- Chronos-3 Tiny is the foundation model evaluated.
- Retrieval alone underperforms the strongest baseline.
- The ensemble's MAE and RMSE results are mixed.

## Academic Information
Course: 22AIE213 – Machine Learning Capstone  
Assignment: TS2 – Retrieval-Augmented Forecasting  
Team: 43
