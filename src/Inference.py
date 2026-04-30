import joblib
import polars as pl

# Load the production-ready pipeline
pipeline = joblib.load("models/inference_pipeline.joblib")

# Load new daily SMART data
new_data = pl.read_csv("your_new_daily_data.csv")

# Get failure probabilities and alerts
results = pipeline.score(new_data)
print(results[["serial_number", "failure_prob", "alert"]])
