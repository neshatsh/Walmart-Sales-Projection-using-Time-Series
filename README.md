# Walmart Department Sales Forecasting

> **Full-scale time series forecasting pipeline** — 45 stores × 81 departments × 4 models  
> Built to demonstrate production-grade data science: feature engineering, model comparison, cross-validation, and business-driven insights.

---

## Quick Summary

| | |
|---|---|
| **Dataset** | [Walmart Store Sales Forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting) — Kaggle |
| **Scale** | 45 stores × 81 departments = **~3,331 time series** |
| **Period** | February 2010 – November 2012 |
| **Target** | Weekly sales per Store-Department |
| **Metric** | WMAE — Weighted MAE (holiday weeks weighted **5×**) |
| **Best Model** | LightGBM (WMAE: ~245) — outperforms SARIMAX and Prophet and XGBoost |
| **Stack** | Python · pandas · scikit-learn · XGBoost · LightGBM · Prophet · SARIMAX · statsmodels |

---

## Models Compared

| Model | Type | Scope | WMAE |
|---|---|---|---|
| Seasonal Naive | Baseline | All stores × depts | — |
| SARIMAX | Statistical (per series) | Store 1 sample | ~9,007 |
| Prophet | ML/Statistical (per series) | Store 1 sample | ~7,718 |
| XGBoost | Global ML | All 45 stores × all depts | ~296 |
| LightGBM | Global ML | All 45 stores × all depts | ~245 |
| **Ensemble (XGB + LGBM)** | **Global ML** | **All 45 stores × all depts** | **Best** |

> Global ML models significantly outperform per-series statistical models at scale — a key insight when forecasting thousands of time series simultaneously.

---

## Dataset

Five files from the Kaggle competition:

```
train.csv          → Store, Dept, Date, Weekly_Sales, IsHoliday
test.csv           → Store, Dept, Date, IsHoliday (target withheld)
features.csv       → Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment
stores.csv         → Store type (A/B/C) and square footage
sampleSubmission   → Required output format
```

---

## Pipeline

### 1. Data Loading & Merging
- Merged all 5 files on `Store`, `Date`, `IsHoliday`
- Forward-fill + median imputation for CPI, Unemployment, Temperature, Fuel_Price
- Zero-fill for MarkDown columns (no promotion = 0)
- Label-encoded store type (A/B/C → 0/1/2)

### 2. Exploratory Data Analysis
- Total weekly sales trend with holiday annotations
- Store type performance (A/B/C) — sales, size, efficiency
- Department ranking by total sales and volatility (CV)
- Holiday lift per holiday type (Thanksgiving, Christmas, Super Bowl, Labor Day)
- MarkDown availability and correlation analysis
- Full feature correlation heatmap

### 3. Feature Engineering
15+ engineered features across 6 categories:

| Category | Features |
|---|---|
| Calendar | week, month, quarter, year, day_of_year |
| Lag | lag_1, lag_4, lag_52 (same week last year) |
| Rolling | rolling_mean_4, rolling_mean_12, rolling_std_4 |
| Promotion | MarkDown1–5, total_markdown, has_markdown |
| Holiday | IsHoliday, near_holiday, holiday × markdown interaction |
| Store | Type (A/B/C), Size, Type_enc |

### 4. Stationarity Testing
- Augmented Dickey-Fuller (ADF) test on representative Store×Dept pairs
- ACF / PACF plots to guide ARIMA order selection
- Seasonal decomposition (additive & multiplicative)

### 5. Model Building
- **Naive Baseline** — same week from 52 weeks prior
- **SARIMAX** — per-series with 8 exogenous variables (Store 1, 5 depts)
- **Prophet** — per-series with holiday and economic regressors (Store 1, 5 depts)
- **XGBoost** — global model across all 3,331 series
- **LightGBM** — global model across all 3,331 series
- **Ensemble** — equal-weight average of XGBoost + LightGBM

### 6. Hyperparameter Tuning
- Grid search for XGBoost: 8 combinations (n_estimators, max_depth, learning_rate)
- Grid search for LightGBM: 16 combinations (num_leaves, learning_rate, n_estimators, min_child_samples)
- Auto ARIMA for SARIMAX order selection (when pmdarima available)

### 7. Walk-Forward Cross-Validation
- 5-fold time-series CV with expanding window
- Reports WMAE, MAE, RMSE per fold with mean and std
- Prevents data leakage — future data never seen during training

### 8. Full-Scale Pipeline
- Retrain final models on 100% of training data
- Generate predictions for all 45 stores × 81 departments
- Per-store WMAE analysis to identify hardest-to-forecast stores

### 9. Business Insights
1. **Holiday lift** by holiday type — Thanksgiving drives highest sales spike
2. **Store segmentation** — Type A stores dominate revenue; Type C most efficient per sq ft
3. **MarkDown ROI** — MarkDown1 and MarkDown2 show strongest sales correlation
4. **Department prioritization** — Depts 92, 95, 38, 72 are highest-volume
5. **Staffing recommendations** — peak months (Oct–Dec) vs. low months (Jan–Feb)

---

## Project Structure

```
Walmart-Department-Sales-Forecasting/
│
├── walmart-department-sales-forecasting.ipynb   # Main notebook
├── README.md                                    # This file
└── .gitignore                                   # Ignores data files and checkpoints
```
---


## Key Findings

- **Global ML models (XGBoost, LightGBM) outperform per-series statistical models** (SARIMAX, Prophet) by ~30× on WMAE at full scale — demonstrating why scalable approaches matter in production
- **Lag-52 (same week last year) is the single most predictive feature**, confirming strong yearly seasonality in retail sales
- **Holiday weeks require 5× more accuracy** — the WMAE metric penalizes errors on Thanksgiving and Christmas disproportionately, which aligns with real business cost
- **MarkDown promotions show measurable but inconsistent lift** — MarkDown1 and MarkDown2 are most effective; MarkDown4 and MarkDown5 show negligible impact
- **Store size (sq ft) is a stronger predictor than store type** — Type A stores are larger but not necessarily more sales-efficient per square foot

---

## Skills Demonstrated

`Time Series Forecasting` `Feature Engineering` `SARIMAX` `Prophet` `XGBoost` `LightGBM`  
`Hyperparameter Tuning` `Walk-Forward Cross-Validation` `Ensemble Modeling` `EDA`  
`Stationarity Testing` `Seasonal Decomposition` `Business Intelligence` `Python` `pandas` `scikit-learn`

---

## Data Source

Walmart Recruiting - Store Sales Forecasting  
Kaggle Competition — [kaggle.com/competitions/walmart-recruiting-store-sales-forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting)


