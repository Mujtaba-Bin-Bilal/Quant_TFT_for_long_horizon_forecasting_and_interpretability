from src.data_loader import download_data
from src.feature_engineering import create_features
from src.model import train_pipeline
from src.evaluate import evaluate_results

print("Downloading data...")
raw = download_data()

print("Creating features...")
df = create_features(raw)

print("Training model...")
actual, pred, ranking = train_pipeline(df)

print("Evaluating...")
evaluate_results(actual, pred, ranking)