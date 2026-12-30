# Sales Predictor – 10-Year Retail Sales Forecasting & Analytics

**Live Deployed Web App:** https://sales-predictor-wy4x.onrender.com/

An end-to-end Machine Learning web application and interactive analytics dashboard built for the **IBM Skill Lab Final Review**, using **Python, Flask, Pandas, Scikit-learn, XGBoost, and Chart.js**.

---

## Project Overview
Sales Predictor analyzes **10 years of multi-store retail sales data (`2016–2025`, 119,650 cleaned transactions across 15 stores, 6 regions, 50 products, and 5 categories)** to deliver both **historical descriptive analytics** and **ML-powered sales forecasting** through a full-stack web dashboard.

---

## Key Features
- **Automated Data Cleaning & Chronological Split:** Removes duplicates, handles missing values, caps extreme outliers, and splits chronologically with zero data leakage:
  - **Training Set (8 Years):** `2016-01-01` to `2023-12-31` (`95,788` rows)
  - **Holdout Test Set (2 Years):** `2024-01-01` to `2025-12-31` (`23,862` rows)
- **Leakage-Free Feature Engineering & PCA vs. LDA:**
  - Engineers **47 features** (calendar/cyclical `sin`/`cos`, store tenure, effective price/promo interactions, and training-only historical target encodings).
  - Applies **PCA** to compress 47 features into **16 Principal Components retaining 95.03% variance** (with an explanation and comparison of why PCA is used for continuous regression whereas LDA requires discrete class labels).
- **8-Model Benchmark & Model Selection Justification:** Benchmarks 8 models on RMSE, MAE, $R^2$, and training time (plus documents why KNN, SVR, and Univariate ARIMA were ruled out at 100k+ multi-store scale).
- **Full-Stack Interactive Flask Dashboard (7 REST APIs):**
  - **Overview & Forecast:** Live CSV Upload (dual client-side + server-side validation with live 8-model retraining), 4 KPI cards, 3–24 month future forecasts with CSV export, and 2-year holdout test comparison.
  - **Model Benchmark (8 Models):** Ranked comparison table with "Why Selected / Why Not Picked" reasoning, visual RMSE chart, PCA vs. LDA summary, and per-Region & per-Category RMSE breakdowns.
  - **Store × Product & What-If Simulator:** Real-time inference simulator (Store, Product, Month, Discount %, Promo) + interactive Store × Product 2-year deep-dive chart.
  - **Tableau-Style Drag & Drop Visual Explorer:** Drag or click Dimensions & Measures to run live Pandas `groupby` aggregations (`SUM` / `AVG` / `COUNT`) as Bar, Line, or Doughnut charts.

---

## 8-Model Evaluation Results (2-Year Unseen Holdout: 2024–2025)

| Model | Family | RMSE ↓ | MAE ↓ | $R^2$ ↑ |
| :--- | :--- | ---: | ---: | ---: |
| **XGBoost Regression** | Gradient Boosting | **406.54** | **237.75** | **0.7364** |
| Random Forest (50 trees) | Bagging Ensemble | 412.38 | 248.24 | 0.7287 |
| XGBoost + PCA (16 comps) | Boosting + Dim. Reduction | 414.19 | 250.06 | 0.7264 |
| Decision Tree (depth=10) | Single Tree | 422.74 | 247.91 | 0.7149 |
| Linear Regression + PCA | Linear + Dim. Reduction | 424.89 | 256.96 | 0.7120 |
| Ridge Regression (L2) | Regularized Linear | 425.52 | 256.27 | 0.7112 |
| Linear Regression | Linear Baseline | 426.45 | 257.03 | 0.7099 |
| Baseline (Item Average) | Naive Benchmark | 448.57 | 257.10 | 0.6790 |

*(Note: Minor metric differences of ~1–2 RMSE points can occur across OS/library versions; the app automatically selects and highlights the lowest-RMSE model dynamically.)*

---

## REST API Endpoints (`app.py`)
- `GET /` — Renders the interactive dashboard (`templates/index.html`)
- `GET /api/overview` — Dataset KPIs, historical monthly series, and explorer schema
- `GET /api/metrics` — 8-model benchmark, PCA vs. LDA summary, Region/Category RMSE, and 2-year holdout series
- `GET /api/forecast?months=6` — Future monthly sales forecast (`1 <= months <= 24`, HTTP `400` if invalid)
- `GET /api/store-product?store_id=STORE_01&product_id=PROD_001` — Store × Product 2-year deep-dive series
- `POST /api/predict-single` — Real-time What-If sales prediction for custom store/product/discount/promo inputs
- `POST /api/explore` — Live Pandas `groupby` aggregation powering the Drag & Drop Explorer
- `POST /api/upload` — Server-side validated `.csv` upload (max 50 MB) triggering live chronological split & retraining
- `POST /api/reset` — Restores the default 119,650-row 10-year retail dataset

---

## Project Structure
```text
sales-predictor/
├── app.py                        # Flask REST API server & in-memory model cache
├── train.py                      # CLI script to train & benchmark all 8 ML models
├── requirements.txt              # Python dependencies (including gunicorn)
├── scripts/
│   └── generate_sample_data.py   # Reproducible 10-year (120,300-row) dataset generator
├── preprocessing/
│   └── data_cleaning.py          # Data cleaning, outlier capping & 8yr/2yr chronological split
├── src/
│   └── ml_pipeline.py            # Feature engineering, PCA/LDA, 8-model training & forecasting
├── templates/
│   └── index.html                # 4-tab interactive dashboard UI
├── static/
│   ├── css/style.css             # Modern responsive dashboard styling
│   └── js/dashboard.js           # Chart.js visualizations, simulator & Drag & Drop JS
└── tests/
    └── test_preprocessing.py     # Automated pytest unit tests (5/5 passing)
```

---

## Run Locally on Any Laptop
```powershell
git clone https://github.com/aaishwarya-a/sales-predictor.git
cd sales-predictor
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_sample_data.py
python preprocessing/data_cleaning.py
python -m pytest tests/test_preprocessing.py -v
python train.py
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.
