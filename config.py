import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "sentinel.db"
MODEL_PATH = MODEL_DIR / "xgboost_fraud.joblib"
REFERENCE_DATA_PATH = DATA_DIR / "reference_data.csv"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
NUM_TRAINING_SAMPLES = int(os.getenv("NUM_TRAINING_SAMPLES", "10000"))
FRAUD_RATIO = float(os.getenv("FRAUD_RATIO", "0.035"))
MERCHANT_CATEGORIES = [
    "grocery", "electronics", "gas_station", "restaurant",
    "online_shopping", "travel", "entertainment", "healthcare",
    "clothing", "jewelry", "cash_advance", "money_transfer",
]

HIGH_RISK_CATEGORIES = ["jewelry", "electronics", "cash_advance", "money_transfer"]
XGBOOST_PARAMS = {
    "max_depth": 6,
    "n_estimators": 200,
    "learning_rate": 0.1,
    "eval_metric": "aucpr",
    "use_label_encoder": False,
    "random_state": 42,
    "n_jobs": -1,
}

TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
FRAUD_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
F1_ALERT_THRESHOLD = float(os.getenv("F1_ALERT_THRESHOLD", "0.85"))
DRIFT_CONFIDENCE = float(os.getenv("DRIFT_CONFIDENCE", "0.95"))
MIN_FEEDBACK_FOR_ALERT = int(os.getenv("MIN_FEEDBACK_FOR_ALERT", "50"))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8050"))
