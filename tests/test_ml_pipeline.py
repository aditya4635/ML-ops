import sys
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestFeatureEngineering:

    def _make_sample_df(self, n=50):
        from data.generator import TransactionGenerator
        gen = TransactionGenerator(num_cards=5, num_merchants=5)
        return gen.generate(n)

    def test_features_produced(self):
        from ml.features import engineer_features, FEATURE_COLUMNS
        df = self._make_sample_df()
        featured = engineer_features(df)
        for col in FEATURE_COLUMNS:
            assert col in featured.columns, f"Missing feature: {col}"

    def test_no_nans_in_features(self):
        from ml.features import get_feature_matrix
        df = self._make_sample_df()
        X = get_feature_matrix(df)
        assert not X.isnull().any().any(), "Unexpected NaN values in features"

    def test_log_amount_positive(self):
        from ml.features import engineer_features
        df = self._make_sample_df()
        featured = engineer_features(df)
        assert (featured["log_amount"] >= 0).all()

    def test_time_features_valid_range(self):
        from ml.features import engineer_features
        df = self._make_sample_df()
        featured = engineer_features(df)
        assert featured["hour_of_day"].between(0, 23).all()
        assert featured["day_of_week"].between(0, 6).all()

    def test_binary_features(self):
        from ml.features import engineer_features
        df = self._make_sample_df()
        featured = engineer_features(df)
        assert set(featured["is_weekend"].unique()).issubset({0, 1})
        assert set(featured["is_night"].unique()).issubset({0, 1})

    def test_single_transaction_features(self):

        from ml.features import get_feature_matrix
        single = pd.DataFrame([{
            "amount": 150.0,
            "timestamp": "2025-06-15T14:30:00",
            "merchant_category": "grocery",
            "merchant_lat": 40.0,
            "merchant_lon": -74.0,
            "card_id": "card1",
        }])
        X = get_feature_matrix(single)
        assert len(X) == 1
        assert not X.isnull().any().any()

class TestModelTraining:

    def test_model_trains_and_saves(self, tmp_path):
        from data.generator import TransactionGenerator
        from ml.train import train_model

        gen = TransactionGenerator(num_cards=10, num_merchants=5)
        df = gen.generate(500)

        model_path = tmp_path / "test_model.joblib"
        metrics = train_model(df=df, save_path=model_path)

        assert model_path.exists()
        assert "f1_score" in metrics
        assert "auc_roc" in metrics
        assert metrics["f1_score"] >= 0
        assert metrics["auc_roc"] >= 0

    def test_model_produces_valid_predictions(self, tmp_path):
        from data.generator import TransactionGenerator
        from ml.train import train_model
        from ml.predict import FraudPredictor

        gen = TransactionGenerator(num_cards=10, num_merchants=5)
        df = gen.generate(500)

        model_path = tmp_path / "test_model.joblib"
        train_model(df=df, save_path=model_path)

        predictor = FraudPredictor(model_path=model_path)
        result = predictor.predict({
            "amount": 5000.0,
            "timestamp": "2025-06-15T03:00:00",
            "merchant_category": "jewelry",
            "merchant_lat": 50.0,
            "merchant_lon": 20.0,
            "card_id": "test_card",
            "merchant_id": "merch1",
        })

        assert 0 <= result["fraud_probability"] <= 1
        assert result["is_fraud"] in [0, 1]
        assert result["risk_level"] in ["MINIMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

class TestExplainer:

    def test_shap_explanation(self, tmp_path):
        from data.generator import TransactionGenerator
        from ml.train import train_model
        from ml.explainer import FraudExplainer
        from ml.features import FEATURE_COLUMNS

        gen = TransactionGenerator(num_cards=10, num_merchants=5)
        df = gen.generate(500)

        model_path = tmp_path / "test_model.joblib"
        train_model(df=df, save_path=model_path)

        explainer = FraudExplainer(model_path=model_path)
        result = explainer.explain_prediction({
            "amount": 5000.0,
            "timestamp": "2025-06-15T03:00:00",
            "merchant_category": "jewelry",
            "merchant_lat": 50.0,
            "merchant_lon": 20.0,
            "card_id": "test_card",
            "merchant_id": "merch1",
        })

        assert "shap_values" in result
        assert "top_reasons" in result
        assert "feature_importance" in result
        assert len(result["shap_values"]) == len(FEATURE_COLUMNS)
        assert isinstance(result["top_reasons"], str)
        assert len(result["top_reasons"]) > 0
