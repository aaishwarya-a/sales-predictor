from src.ml_pipeline import load_or_train_default

print("Benchmarking all 8 models on the 10-year retail dataset (~25 seconds)...")
bundle = load_or_train_default(force_retrain=True)

print("\n=== 8-MODEL BENCHMARK (Sorted Best -> Worst by RMSE) ===")
for row in bundle["metrics_payload"]["model_benchmark"]:
    print(f"{row['label']:<26} | RMSE: {row['rmse']:>6.2f} | MAE: {row['mae']:>6.2f} | R2: {row['r2']:.4f} | Time: {row['train_time_sec']:>4.2f}s | {row['decision']}")