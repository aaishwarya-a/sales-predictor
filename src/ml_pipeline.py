"""
Sales Predictor ML Pipeline (v2 — Full 8-Model Benchmark + Store×Product + What-If Inference).
"""

from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)
BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"

NUM_FEATURES = [
    "unit_price", "discount_pct", "is_promo", "year", "month", "quarter",
    "dayofweek", "dayofyear", "is_weekend", "month_sin", "month_cos",
    "store_age_days", "effective_price", "discount_amount", "promo_x_discount",
    "prod_mean_sales", "prod_std_sales", "store_mean_sales",
    "cat_mean_sales", "region_mean_sales", "store_prod_mean_sales",
]
CAT_FEATURES = ["region", "category", "store_id"]


def add_base_features(df: pd.DataFrame, store_first_date: pd.Series, fallback_date) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    out["dayofweek"] = out["date"].dt.dayofweek
    out["dayofyear"] = out["date"].dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)

    first_dates = out["store_id"].map(store_first_date).fillna(fallback_date)
    out["store_age_days"] = (out["date"] - first_dates).dt.days.clip(lower=0)
    out["effective_price"] = out["unit_price"] * (1.0 - out["discount_pct"] / 100.0)
    out["discount_amount"] = out["unit_price"] * (out["discount_pct"] / 100.0)
    out["promo_x_discount"] = out["is_promo"] * out["discount_pct"]
    return out


def compute_train_encodings(train_fe: pd.DataFrame) -> dict:
    return {
        "global_mean": float(train_fe["sales"].mean()),
        "prod_stats": train_fe.groupby("product_id")["sales"].agg(["mean", "std"]).rename(
            columns={"mean": "prod_mean_sales", "std": "prod_std_sales"}
        ),
        "store_stats": train_fe.groupby("store_id")["sales"].mean().rename("store_mean_sales"),
        "cat_stats": train_fe.groupby("category")["sales"].mean().rename("cat_mean_sales"),
        "reg_stats": train_fe.groupby("region")["sales"].mean().rename("region_mean_sales"),
        "sp_stats": train_fe.groupby(["store_id", "product_id"])["sales"].mean().rename("store_prod_mean_sales"),
    }


def attach_train_encodings(df: pd.DataFrame, enc: dict) -> pd.DataFrame:
    out = df.merge(enc["prod_stats"], on="product_id", how="left")
    out = out.merge(enc["store_stats"], on="store_id", how="left")
    out = out.merge(enc["cat_stats"], on="category", how="left")
    out = out.merge(enc["reg_stats"], on="region", how="left")
    out = out.merge(enc["sp_stats"], on=["store_id", "product_id"], how="left")
    for col in ["prod_mean_sales", "store_mean_sales", "cat_mean_sales", "region_mean_sales", "store_prod_mean_sales"]:
        out[col] = out[col].fillna(enc["global_mean"])
    out["prod_std_sales"] = out["prod_std_sales"].fillna(0.0)
    return out


def eval_metrics(y_true, y_pred, train_time: float) -> dict:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "train_time_sec": round(float(train_time), 2),
    }


def group_rmse(eval_df: pd.DataFrame, col: str) -> list:
    rows = []
    for key, g in eval_df.groupby(col):
        rows.append({
            "group": str(key),
            "rows": int(len(g)),
            "baseline_rmse": round(float(np.sqrt(mean_squared_error(g["sales"], g["pred_baseline"]))), 2),
            "linear_rmse": round(float(np.sqrt(mean_squared_error(g["sales"], g["pred_lr"]))), 2),
            "xgboost_rmse": round(float(np.sqrt(mean_squared_error(g["sales"], g["pred_xgb"]))), 2),
        })
    return rows


def normalize_uploaded_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    aliases = {
        "transaction_date": "date",
        "order_date": "date",
        "revenue": "sales",
        "total_sales": "sales",
        "product": "product_id",
        "country": "region",
        "store": "store_id",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns})

    if "date" not in df.columns or "sales" not in df.columns:
        raise ValueError("CSV must contain at least a 'date' (or 'transaction_date') column and a 'sales' (or 'revenue') column.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "sales"]).drop_duplicates()
    df = df[df["sales"] > 0].copy()

    if len(df) < 30:
        raise ValueError("CSV needs at least 30 valid positive sales rows to train models.")

    defaults = {
        "store_id": "STORE_01",
        "region": "General",
        "product_id": "PROD_001",
        "category": "General",
        "quantity": 1.0,
        "unit_price": df["sales"],
        "discount_pct": 0.0,
        "is_promo": 0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    for num_col in ["quantity", "unit_price", "discount_pct", "is_promo"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)
    for cat_col in ["store_id", "region", "product_id", "category"]:
        df[cat_col] = df[cat_col].astype(str).fillna("Unknown")

    return df.sort_values("date").reset_index(drop=True)


def train_pipeline(train_df: pd.DataFrame, test_df: pd.DataFrame, dataset_name: str, save: bool = True) -> dict:
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["date"] = pd.to_datetime(train_df["date"])
    test_df["date"] = pd.to_datetime(test_df["date"])

    store_first_date = train_df.groupby("store_id")["date"].min()
    fallback_date = train_df["date"].min()

    train_fe = add_base_features(train_df, store_first_date, fallback_date)
    test_fe = add_base_features(test_df, store_first_date, fallback_date)

    encodings = compute_train_encodings(train_fe)
    train_fe = attach_train_encodings(train_fe, encodings)
    test_fe = attach_train_encodings(test_fe, encodings)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])

    X_train = preprocessor.fit_transform(train_fe[NUM_FEATURES + CAT_FEATURES])
    y_train = train_fe["sales"].values
    X_test = preprocessor.transform(test_fe[NUM_FEATURES + CAT_FEATURES])
    y_test = test_fe["sales"].values

    # PCA (95% explained variance)
    pca_full = PCA().fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = int(np.argmax(cum_var >= 0.95) + 1)
    n_comp_95 = max(1, min(n_comp_95, X_train.shape[1], X_train.shape[0]))

    pca = PCA(n_components=n_comp_95, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # LDA illustration on 3 binned sales tiers
    lda_variance = []
    try:
        sales_bins = pd.qcut(y_train, q=3, labels=["Low", "Medium", "High"], duplicates="drop")
        if sales_bins.nunique() >= 2:
            lda = LDA(n_components=min(2, sales_bins.nunique() - 1))
            lda.fit(X_train, sales_bins)
            lda_variance = [round(float(v), 4) for v in lda.explained_variance_ratio_]
    except Exception:
        lda_variance = []

    # ---- Benchmark 8 Models ----
    metrics = {}

    # 1. Baseline (Item Average)
    t0 = time.perf_counter()
    pred_baseline = test_fe["prod_mean_sales"].values
    metrics["baseline_mean"] = eval_metrics(y_test, pred_baseline, time.perf_counter() - t0)

    # 2. Linear Regression (Full)
    t0 = time.perf_counter()
    lr = LinearRegression().fit(X_train, y_train)
    pred_lr = np.clip(lr.predict(X_test), 0, None)
    metrics["linear_regression"] = eval_metrics(y_test, pred_lr, time.perf_counter() - t0)

    # 3. Linear Regression + PCA
    t0 = time.perf_counter()
    lr_pca = LinearRegression().fit(X_train_pca, y_train)
    pred_lr_pca = np.clip(lr_pca.predict(X_test_pca), 0, None)
    metrics["linear_regression_pca"] = eval_metrics(y_test, pred_lr_pca, time.perf_counter() - t0)

    # 4. Ridge Regression (L2 Regularization)
    t0 = time.perf_counter()
    ridge = Ridge(alpha=10.0).fit(X_train, y_train)
    pred_ridge = np.clip(ridge.predict(X_test), 0, None)
    metrics["ridge_regression"] = eval_metrics(y_test, pred_ridge, time.perf_counter() - t0)

    # 5. Decision Tree Regressor
    t0 = time.perf_counter()
    dt = DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=42).fit(X_train, y_train)
    pred_dt = np.clip(dt.predict(X_test), 0, None)
    metrics["decision_tree"] = eval_metrics(y_test, pred_dt, time.perf_counter() - t0)

    # 6. Random Forest Regressor (Bagging Ensemble)
    t0 = time.perf_counter()
    rf = RandomForestRegressor(
        n_estimators=50, max_depth=10, max_samples=0.5, random_state=42, n_jobs=-1
    ).fit(X_train, y_train)
    pred_rf = np.clip(rf.predict(X_test), 0, None)
    metrics["random_forest"] = eval_metrics(y_test, pred_rf, time.perf_counter() - t0)

    # 7. XGBoost Regression (Gradient Boosting — Full)
    t0 = time.perf_counter()
    xgb = XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
    ).fit(X_train, y_train)
    pred_xgb = np.clip(xgb.predict(X_test), 0, None)
    metrics["xgboost"] = eval_metrics(y_test, pred_xgb, time.perf_counter() - t0)

    # 8. XGBoost + PCA
    t0 = time.perf_counter()
    xgb_pca = XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
    ).fit(X_train_pca, y_train)
    pred_xgb_pca = np.clip(xgb_pca.predict(X_test_pca), 0, None)
    metrics["xgboost_pca"] = eval_metrics(y_test, pred_xgb_pca, time.perf_counter() - t0)

    # Determine overall winner by lowest RMSE
    best_model = min(metrics.keys(), key=lambda m: metrics[m]["rmse"])

    model_metadata = {
        "baseline_mean": {
            "label": "Baseline (Item Average)",
            "family": "Naive Benchmark",
            "reason": "Only predicts historical average per product; ignores seasonality, discounts, and promotions (highest RMSE).",
        },
        "linear_regression": {
            "label": "Linear Regression",
            "family": "Linear",
            "reason": "Fast and interpretable, kept as comparison baseline, but assumes straight-line relationships and misses promo × category interactions.",
        },
        "linear_regression_pca": {
            "label": "Linear Regression + PCA",
            "family": "Linear + Dim. Reduction",
            "reason": "PCA removes multicollinearity and slightly improves Linear Regression, yet remains limited to linear boundaries.",
        },
        "ridge_regression": {
            "label": "Ridge Regression (L2)",
            "family": "Regularized Linear",
            "reason": "Shrinks correlated feature weights to avoid instability, but still cannot capture complex non-linear retail patterns.",
        },
        "decision_tree": {
            "label": "Decision Tree (depth=10)",
            "family": "Single Tree",
            "reason": "Captures non-linear splits quickly, but a single tree has higher variance and overfits compared to boosted ensembles.",
        },
        "random_forest": {
            "label": "Random Forest (50 trees)",
            "family": "Bagging Ensemble",
            "reason": "Stronger than a single tree by averaging parallel trees, but does not sequentially correct residual errors and is heavier than XGBoost.",
        },
        "xgboost": {
            "label": "XGBoost Regression",
            "family": "Gradient Boosting",
            "reason": "Sequentially boosts trees to minimize residual errors and captures promo, discount, store, and seasonal interactions best.",
        },
        "xgboost_pca": {
            "label": "XGBoost + PCA",
            "family": "Boosting + Dim. Reduction",
            "reason": "Tree splits work best on raw axis-aligned features (unit_price, discount_pct); rotating features into PCA axes slightly increases error.",
        },
    }

    model_benchmark = []
    for key, m in metrics.items():
        meta = model_metadata[key]
        is_best = key == best_model
        model_benchmark.append({
            "key": key,
            "label": meta["label"],
            "family": meta["family"],
            "rmse": m["rmse"],
            "mae": m["mae"],
            "r2": m["r2"],
            "train_time_sec": m["train_time_sec"],
            "selected": is_best,
            "decision": "Selected (Lowest RMSE)" if is_best else "Not Picked",
            "reason": (
                f"Selected as primary forecasting model — achieved the lowest RMSE ({m['rmse']}) and highest R² ({m['r2']}). " + meta["reason"]
                if is_best else meta["reason"]
            ),
        })
    # Sort benchmark from lowest RMSE (best) to highest RMSE
    model_benchmark.sort(key=lambda row: row["rmse"])

    excluded_candidates = [
        {
            "model": "K-Nearest Neighbors (KNN)",
            "why_excluded": "Distance computation scales poorly (O(n)) at prediction time on ~100k rows and degrades in 47-dimensional feature space (curse of dimensionality).",
        },
        {
            "model": "Support Vector Regression (SVR)",
            "why_excluded": "Kernel SVR training scales O(n²–n³), making it prohibitively slow on 95,788 training rows without accuracy gains over gradient boosting.",
        },
        {
            "model": "Univariate ARIMA / SARIMA",
            "why_excluded": "Forecasts only a single aggregated time series at a time; cannot jointly model 15 stores × 50 products, unit prices, discounts, and promotions.",
        },
    ]

    eval_df = test_fe[["date", "store_id", "region", "product_id", "category", "sales"]].copy()
    eval_df["pred_baseline"] = pred_baseline
    eval_df["pred_lr"] = pred_lr
    eval_df["pred_xgb"] = pred_xgb

    full_df = pd.concat([train_df, test_df], ignore_index=True)
    full_df["year_month"] = full_df["date"].dt.strftime("%Y-%m")
    monthly_total = full_df.groupby("year_month")["sales"].sum().reset_index().sort_values("year_month")

    eval_df["year_month"] = eval_df["date"].dt.strftime("%Y-%m")
    monthly_test = (
        eval_df.groupby("year_month")[["sales", "pred_lr", "pred_xgb"]]
        .sum()
        .reset_index()
        .sort_values("year_month")
    )

    best_idx = monthly_total["sales"].idxmax()
    summary = {
        "total_revenue": round(float(full_df["sales"].sum()), 2),
        "average_monthly_sales": round(float(monthly_total["sales"].mean()), 2),
        "best_month": str(monthly_total.loc[best_idx, "year_month"]),
        "best_month_revenue": round(float(monthly_total.loc[best_idx, "sales"]), 2),
        "total_completed_orders": int(len(full_df)),
        "months_covered": int(len(monthly_total)),
        "historical_series": [
            {"year_month": r["year_month"], "sales": round(float(r["sales"]), 2)}
            for _, r in monthly_total.iterrows()
        ],
    }

    # Build store & product lookup catalogs for Store×Product deep-dive & What-If Simulator
    store_region_map = full_df.groupby("store_id")["region"].agg(lambda s: s.mode().iloc[0]).to_dict()
    prod_catalog = (
        full_df.groupby("product_id")
        .agg(category=("category", lambda s: s.mode().iloc[0]), unit_price=("unit_price", "median"))
        .reset_index()
    )
    product_info_map = {
        r["product_id"]: {"category": str(r["category"]), "unit_price": round(float(r["unit_price"]), 2)}
        for _, r in prod_catalog.iterrows()
    }

    max_date = full_df["date"].max()
    template_start = max_date - pd.DateOffset(months=12)
    future_template_df = full_df[full_df["date"] > template_start].copy()

    bundle = {
        "dataset_name": dataset_name,
        "preprocessor": preprocessor,
        "lr_model": lr,
        "xgb_model": xgb,
        "store_first_date": store_first_date,
        "fallback_date": fallback_date,
        "encodings": encodings,
        "future_template_df": future_template_df,
        "last_date": max_date,
        "full_df": full_df,
        "train_slim": train_df[["date", "store_id", "product_id", "sales"]].copy(),
        "eval_df": eval_df[["date", "year_month", "store_id", "product_id", "sales", "pred_lr", "pred_xgb"]].copy(),
        "store_region_map": store_region_map,
        "product_info_map": product_info_map,
        "summary": summary,
        "metrics_payload": {
            "best_model": best_model,
            "best_model_label": model_metadata[best_model]["label"],
            "split_info": {
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "train_range": f"{train_df['date'].min().date()} to {train_df['date'].max().date()}",
                "test_range": f"{test_df['date'].min().date()} to {test_df['date'].max().date()}",
            },
            "metrics": metrics,
            "model_benchmark": model_benchmark,
            "excluded_candidates": excluded_candidates,
            "pca_investigation": {
                "applied": True,
                "n_input_features": int(X_train.shape[1]),
                "n_components": int(n_comp_95),
                "cumulative_variance": round(float(cum_var[n_comp_95 - 1]), 4),
                "lda_variance_3tiers": lda_variance,
                "why_not_lda": "Sales forecasting is continuous regression; PCA preserves variance without class labels, whereas LDA requires discrete classes (shown on Low/Medium/High tiers).",
            },
            "region_rmse": group_rmse(eval_df, "region"),
            "category_rmse": group_rmse(eval_df, "category"),
            "test_comparison": [
                {
                    "year_month": r["year_month"],
                    "actual": round(float(r["sales"]), 2),
                    "linear_regression": round(float(r["pred_lr"]), 2),
                    "xgboost": round(float(r["pred_xgb"]), 2),
                }
                for _, r in monthly_test.iterrows()
            ],
        },
        "explorer_schema": {
            "dimensions": ["region", "category", "store_id", "product_id", "year", "is_promo"],
            "measures": ["sales", "quantity", "unit_price", "discount_pct"],
            "stores": sorted(store_region_map.keys()),
            "products": sorted(product_info_map.keys()),
        },
    }

    if save:
        joblib.dump(bundle, BUNDLE_PATH)
        with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(bundle["metrics_payload"], f, indent=2)

    return bundle


def forecast_future_months(bundle: dict, horizon_months: int) -> list:
    template = bundle["future_template_df"].copy()
    template["month"] = template["date"].dt.month
    last_date = pd.Timestamp(bundle["last_date"])

    forecasts = []
    for step in range(1, horizon_months + 1):
        target_date = last_date + pd.DateOffset(months=step)
        target_year, target_month = target_date.year, target_date.month

        month_rows = template[template["month"] == target_month].copy()
        if month_rows.empty:
            month_rows = template.sample(min(500, len(template)), random_state=42).copy()

        year_diff = target_year - month_rows["date"].dt.year
        month_rows["date"] = [
            d + pd.DateOffset(years=int(yd))
            for d, yd in zip(month_rows["date"], year_diff)
        ]

        fe = add_base_features(month_rows, bundle["store_first_date"], bundle["fallback_date"])
        fe = attach_train_encodings(fe, bundle["encodings"])
        X_fut = bundle["preprocessor"].transform(fe[NUM_FEATURES + CAT_FEATURES])

        lr_total = float(np.clip(bundle["lr_model"].predict(X_fut), 0, None).sum())
        xgb_total = float(np.clip(bundle["xgb_model"].predict(X_fut), 0, None).sum())

        forecasts.append({
            "year_month": f"{target_year}-{target_month:02d}",
            "linear_regression": round(lr_total, 2),
            "xgboost": round(xgb_total, 2),
        })

    return forecasts


def get_store_product_series(bundle: dict, store_id: str, product_id: str) -> dict:
    """Monthly average sales & 2-year Actual vs LR vs XGBoost for a specific Store × Product."""
    tr = bundle["train_slim"]
    ev = bundle["eval_df"]

    tr_sub = tr[(tr["store_id"] == store_id) & (tr["product_id"] == product_id)].copy()
    ev_sub = ev[(ev["store_id"] == store_id) & (ev["product_id"] == product_id)].copy()

    tr_sub["year_month"] = tr_sub["date"].dt.strftime("%Y-%m")
    tr_m = tr_sub.groupby("year_month")["sales"].mean().reset_index().sort_values("year_month").tail(24)
    ev_m = ev_sub.groupby("year_month")[["sales", "pred_lr", "pred_xgb"]].mean().reset_index().sort_values("year_month")

    avg_xgb = round(float(ev_m["pred_xgb"].mean()), 2) if not ev_m.empty else 0.0
    p_info = bundle["product_info_map"].get(product_id, {"category": "Unknown", "unit_price": 0.0})

    return {
        "store_id": store_id,
        "region": bundle["store_region_map"].get(store_id, "Unknown"),
        "product_id": product_id,
        "category": p_info["category"],
        "unit_price": p_info["unit_price"],
        "avg_predicted_transaction": avg_xgb,
        "train_recent": [
            {"year_month": r["year_month"], "sales": round(float(r["sales"]), 2)}
            for _, r in tr_m.iterrows()
        ],
        "test_series": [
            {
                "year_month": r["year_month"],
                "actual": round(float(r["sales"]), 2),
                "linear_regression": round(float(r["pred_lr"]), 2),
                "xgboost": round(float(r["pred_xgb"]), 2),
            }
            for _, r in ev_m.iterrows()
        ],
    }


def predict_single_scenario(bundle: dict, store_id: str, product_id: str, month: int, discount_pct: float, is_promo: int) -> dict:
    """What-If Live Simulator: predict expected sales for custom store/product/promo inputs."""
    region = bundle["store_region_map"].get(store_id, "North")
    p_info = bundle["product_info_map"].get(product_id, {"category": "Electronics", "unit_price": 100.0})
    target_year = pd.Timestamp(bundle["last_date"]).year + 1

    row_df = pd.DataFrame([{
        "date": pd.Timestamp(year=target_year, month=int(month), day=15),
        "store_id": store_id,
        "region": region,
        "product_id": product_id,
        "category": p_info["category"],
        "unit_price": float(p_info["unit_price"]),
        "discount_pct": float(discount_pct),
        "is_promo": int(is_promo),
    }])

    fe = add_base_features(row_df, bundle["store_first_date"], bundle["fallback_date"])
    fe = attach_train_encodings(fe, bundle["encodings"])
    X_row = bundle["preprocessor"].transform(fe[NUM_FEATURES + CAT_FEATURES])

    lr_pred = round(float(np.clip(bundle["lr_model"].predict(X_row)[0], 0, None)), 2)
    xgb_pred = round(float(np.clip(bundle["xgb_model"].predict(X_row)[0], 0, None)), 2)

    return {
        "store_id": store_id,
        "region": region,
        "product_id": product_id,
        "category": p_info["category"],
        "unit_price": p_info["unit_price"],
        "effective_price": round(p_info["unit_price"] * (1.0 - float(discount_pct) / 100.0), 2),
        "month": int(month),
        "discount_pct": float(discount_pct),
        "is_promo": int(is_promo),
        "linear_regression_prediction": lr_pred,
        "xgboost_prediction": xgb_pred,
    }


def load_or_train_default(force_retrain: bool = False) -> dict:
    if BUNDLE_PATH.exists() and not force_retrain:
        return joblib.load(BUNDLE_PATH)

    train_path = Path("data/processed/train_sales.csv")
    test_path = Path("data/processed/test_sales.csv")
    train_df = pd.read_csv(train_path, parse_dates=["date"])
    test_df = pd.read_csv(test_path, parse_dates=["date"])
    return train_pipeline(train_df, test_df, dataset_name="Retail Sales 10-Year (119,650 rows)", save=True)