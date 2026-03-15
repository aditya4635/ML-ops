from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from ml.features import get_feature_matrix

class FraudPredictor:

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or config.MODEL_PATH
        self.model = None
        self._load_model()

    def _load_model(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Run `python -m ml.train` first."
            )
        self.model = joblib.load(self.model_path)

    def predict(self, transaction: dict) -> dict:

        df = pd.DataFrame([transaction])
        X = get_feature_matrix(df)

        proba = float(self.model.predict_proba(X)[:, 1][0])
        is_fraud = int(proba >= config.FRAUD_THRESHOLD)
        if proba >= 0.8:
            risk_level = "CRITICAL"
        elif proba >= 0.6:
            risk_level = "HIGH"
        elif proba >= 0.4:
            risk_level = "MEDIUM"
        elif proba >= 0.2:
            risk_level = "LOW"
        else:
            risk_level = "MINIMAL"

        return {
            "fraud_probability": round(proba, 4),
            "is_fraud": is_fraud,
            "risk_level": risk_level,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:

        X = get_feature_matrix(df)
        probas = self.model.predict_proba(X)[:, 1]

        result = df.copy()
        result["fraud_probability"] = probas.round(4)
        result["is_fraud_predicted"] = (probas >= config.FRAUD_THRESHOLD).astype(int)
        result["risk_level"] = pd.cut(
            probas,
            bins=[-0.01, 0.2, 0.4, 0.6, 0.8, 1.01],
            labels=["MINIMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
        )

        return result
