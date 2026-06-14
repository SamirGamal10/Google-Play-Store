# Google Play Store Analytics

A data analysis and machine learning project exploring the Google Play Store app ecosystem. Features an interactive Streamlit dashboard for exploratory data analysis and a rating prediction tool.

## 🚀 Demo

[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://app-play-store-82unearwajq9w8j3kphz7m.streamlit.app)

## Features

- **Exploratory Data Analysis** — Visual insights into app categories, pricing, ratings, installs, and content ratings across 9,600+ apps
- **Rating Predictor** — Gradient Boosting Regressor to predict app ratings based on features like reviews, size, installs, price, and category

## Project Structure

```
├── app/
│   └── app.py                  # Streamlit dashboard
├── data/
│   ├── cleaned/EDA_googleplaystore.csv
│   └── row/googleplaystore.csv
├── notebook/
│   ├── Google Play Store Analysis.ipynb
│   └── Google Play Store ML.ipynb
├── src/models/
│   └── rating_predictor_model.pkl
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app/app.py
```

## Model

The rating predictor uses a `GradientBoostingRegressor` trained on label-encoded categorical features and standard-scaled numeric features, achieving:
- MAE: 0.30
- RMSE: 0.46
- R²: 0.12