from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from ml.features import get_feature_matrix, FEATURE_COLUMNS

class FraudExplainer:

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or config.MODEL_PATH
        self.model = None
        self.explainer = None
        self._initialize()

    def _initialize(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Run training first."
            )
        self.model = joblib.load(self.model_path)
        self.explainer = shap.TreeExplainer(self.model)

    def explain_prediction(self, transaction: dict) -> dict:

        df = pd.DataFrame([transaction])
        X = get_feature_matrix(df)

        shap_values = self.explainer.shap_values(X)
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0]

        base_value = self.explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(base_value[1]) if len(base_value) > 1 else float(base_value[0])
        else:
            base_value = float(base_value)
        feature_importance = []
        for i, col in enumerate(FEATURE_COLUMNS):
            feature_importance.append({
                "feature": col,
                "shap_value": round(float(sv[i]), 4),
                "feature_value": round(float(X.iloc[0, i]), 4),
                "direction": "increases fraud risk" if sv[i] > 0 else "decreases fraud risk",
            })
        feature_importance.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        top_reasons = self._generate_explanation(feature_importance[:5])

        return {
            "shap_values": {
                col: round(float(sv[i]), 4) for i, col in enumerate(FEATURE_COLUMNS)
            },
            "base_value": round(base_value, 4),
            "feature_values": {
                col: round(float(X.iloc[0, i]), 4) for i, col in enumerate(FEATURE_COLUMNS)
            },
            "top_reasons": top_reasons,
            "feature_importance": feature_importance[:8],
        }

    def _generate_explanation(self, top_features: list[dict]) -> str:

        FEATURE_DESCRIPTIONS = {
            "log_amount": "transaction amount",
            "amount_zscore": "how unusual the amount is compared to average",
            "hour_of_day": "time of day",
            "day_of_week": "day of the week",
            "is_weekend": "occurring on a weekend",
            "is_night": "occurring during nighttime hours",
            "is_high_risk_category": "merchant being in a high-risk category",
            "merchant_category_encoded": "type of merchant",
            "distance_from_origin": "geographic location of the merchant",
            "tx_frequency": "frequency of transactions on this card",
            "avg_amount_ratio": "amount relative to typical spending on this card",
            "amount_velocity": "variability in spending amounts on this card",
        }

        reasons = []
        for feat in top_features:
            name = feat["feature"]
            desc = FEATURE_DESCRIPTIONS.get(name, name)
            direction = feat["direction"]

            if feat["shap_value"] > 0:
                reasons.append(f"The {desc} {direction} (value: {feat['feature_value']:.2f})")
            else:
                reasons.append(f"The {desc} {direction} (value: {feat['feature_value']:.2f})")

        if not reasons:
            return "No significant features contributed to this prediction."

        explanation = "This transaction was flagged because: " + "; ".join(reasons) + "."
        return explanation

    def get_shap_summary_data(self, df: pd.DataFrame) -> dict:

        X = get_feature_matrix(df)
        shap_values = self.explainer.shap_values(X)

        if isinstance(shap_values, list):
            sv = shap_values[1]
        elif len(shap_values.shape) == 3:
            sv = shap_values[:, :, 1]
        else:
            sv = shap_values

        mean_abs_shap = np.abs(sv).mean(axis=0)
        importance = {
            FEATURE_COLUMNS[i]: round(float(mean_abs_shap[i]), 4)
            for i in range(len(FEATURE_COLUMNS))
        }
        importance = dict(
            sorted(importance.items(), key=lambda x: x[1], reverse=True)
        )

        return {"global_feature_importance": importance}
