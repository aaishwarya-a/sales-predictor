from flask import Flask, jsonify, render_template, request
import pandas as pd

from src.ml_pipeline import (
    forecast_future_months,
    get_store_product_series,
    load_or_train_default,
    normalize_uploaded_df,
    predict_single_scenario,
    train_pipeline,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload

# Load saved trained models & 119,650-row dataset once into memory (caching!)
print("Loading trained ML models and dataset into memory...")
CURRENT_BUNDLE = load_or_train_default()
print(f"Ready! Active dataset: {CURRENT_BUNDLE['dataset_name']}")


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"error": "File is too large. Maximum allowed size is 50 MB."}), 413


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    return jsonify({
        "dataset_name": CURRENT_BUNDLE["dataset_name"],
        "summary": CURRENT_BUNDLE["summary"],
        "explorer_schema": CURRENT_BUNDLE["explorer_schema"],
    })


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify(CURRENT_BUNDLE["metrics_payload"])


@app.route("/api/forecast", methods=["GET"])
def api_forecast():
    raw_months = request.args.get("months", "6")
    try:
        months = int(raw_months)
    except ValueError:
        return jsonify({"error": "months must be a whole number."}), 400

    if months < 1 or months > 24:
        return jsonify({"error": "months must be between 1 and 24."}), 400

    forecasts = forecast_future_months(CURRENT_BUNDLE, months)
    return jsonify({"horizon_months": months, "forecasts": forecasts})


@app.route("/api/store-product", methods=["GET"])
def api_store_product():
    stores = CURRENT_BUNDLE["explorer_schema"]["stores"]
    products = CURRENT_BUNDLE["explorer_schema"]["products"]

    store_id = request.args.get("store_id", stores[0]).strip()
    product_id = request.args.get("product_id", products[0]).strip()

    if store_id not in stores:
        return jsonify({"error": f"Unknown store_id '{store_id}'."}), 400
    if product_id not in products:
        return jsonify({"error": f"Unknown product_id '{product_id}'."}), 400

    return jsonify(get_store_product_series(CURRENT_BUNDLE, store_id, product_id))


@app.route("/api/predict-single", methods=["POST"])
def api_predict_single():
    payload = request.get_json(silent=True) or {}
    stores = CURRENT_BUNDLE["explorer_schema"]["stores"]
    products = CURRENT_BUNDLE["explorer_schema"]["products"]

    store_id = str(payload.get("store_id", stores[0])).strip()
    product_id = str(payload.get("product_id", products[0])).strip()

    try:
        month = int(payload.get("month", 11))
        discount_pct = float(payload.get("discount_pct", 10.0))
        is_promo = int(payload.get("is_promo", 1))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid numeric values for month, discount, or promo."}), 400

    if store_id not in stores or product_id not in products:
        return jsonify({"error": "Invalid store_id or product_id."}), 400
    if not (1 <= month <= 12):
        return jsonify({"error": "Month must be between 1 and 12."}), 400
    if not (0.0 <= discount_pct <= 80.0):
        return jsonify({"error": "Discount must be between 0% and 80%."}), 400
    if is_promo not in (0, 1):
        return jsonify({"error": "is_promo must be 0 or 1."}), 400

    result = predict_single_scenario(
        CURRENT_BUNDLE, store_id, product_id, month, discount_pct, is_promo
    )
    return jsonify(result)


@app.route("/api/explore", methods=["POST"])
def api_explore():
    payload = request.get_json(silent=True) or {}
    dimension = str(payload.get("dimension", "")).strip()
    measure = str(payload.get("measure", "")).strip()
    aggregation = str(payload.get("aggregation", "sum")).strip().lower()

    allowed_dims = CURRENT_BUNDLE["explorer_schema"]["dimensions"]
    allowed_measures = CURRENT_BUNDLE["explorer_schema"]["measures"]

    if dimension not in allowed_dims:
        return jsonify({"error": f"Invalid dimension '{dimension}'."}), 400
    if measure not in allowed_measures:
        return jsonify({"error": f"Invalid measure '{measure}'."}), 400
    if aggregation not in ["sum", "mean", "count"]:
        return jsonify({"error": "Aggregation must be sum, mean, or count."}), 400

    df = CURRENT_BUNDLE["full_df"]
    if dimension == "year":
        group_col = df["date"].dt.year.astype(str)
    elif dimension == "is_promo":
        group_col = df["is_promo"].map({1: "Promo", 0: "No Promo"}).fillna("Unknown")
    else:
        group_col = df[dimension].astype(str)

    grouped = df.groupby(group_col)[measure].agg(aggregation)
    if dimension == "year":
        grouped = grouped.sort_index()
    else:
        grouped = grouped.sort_values(ascending=False).head(15)

    return jsonify({
        "dimension": dimension,
        "measure": measure,
        "aggregation": aggregation,
        "labels": [str(x) for x in grouped.index.tolist()],
        "values": [round(float(v), 2) for v in grouped.values.tolist()],
    })


@app.route("/api/upload", methods=["POST"])
def api_upload():
    global CURRENT_BUNDLE

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file selected."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only .csv files are allowed."}), 400

    try:
        raw_df = pd.read_csv(file)
        clean_df = normalize_uploaded_df(raw_df)
    except Exception as exc:
        return jsonify({"error": f"CSV validation failed: {exc}"}), 400

    split_idx = int(len(clean_df) * 0.80)
    train_df = clean_df.iloc[:split_idx].copy()
    test_df = clean_df.iloc[split_idx:].copy()

    CURRENT_BUNDLE = train_pipeline(
        train_df, test_df, dataset_name=file.filename, save=False
    )

    return jsonify({
        "message": (
            f"Uploaded '{file.filename}' ({len(clean_df):,} rows)! "
            f"Retrained all 8 models — Best: {CURRENT_BUNDLE['metrics_payload']['best_model_label']}."
        )
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    global CURRENT_BUNDLE
    CURRENT_BUNDLE = load_or_train_default()
    return jsonify({"message": "Reset to default 10-year retail dataset."})


if __name__ == "__main__":
    app.run(port=5000, debug=True)