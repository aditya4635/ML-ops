import sys
from pathlib import Path

import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestTransactionInputSchema:

    def _make_valid_tx(self, **overrides):
        base = {
            "card_id": "card123",
            "amount": 100.50,
            "merchant_id": "merch001",
            "merchant_category": "grocery",
            "merchant_lat": 40.7128,
            "merchant_lon": -74.0060,
        }
        base.update(overrides)
        return base

    def test_valid_transaction(self):
        from api.schemas import TransactionInput
        tx = TransactionInput(**self._make_valid_tx())
        assert tx.amount == 100.50
        assert tx.merchant_category == "grocery"

    def test_amount_must_be_positive(self):
        from api.schemas import TransactionInput
        with pytest.raises(Exception):
            TransactionInput(**self._make_valid_tx(amount=-10))

    def test_amount_zero_rejected(self):
        from api.schemas import TransactionInput
        with pytest.raises(Exception):
            TransactionInput(**self._make_valid_tx(amount=0))

    def test_invalid_category_rejected(self):
        from api.schemas import TransactionInput
        with pytest.raises(Exception):
            TransactionInput(**self._make_valid_tx(merchant_category="invalid_cat"))

    def test_missing_required_field(self):
        from api.schemas import TransactionInput
        with pytest.raises(Exception):
            TransactionInput(amount=100.0)

    def test_amount_rounding(self):
        from api.schemas import TransactionInput
        tx = TransactionInput(**self._make_valid_tx(amount=99.999))
        assert tx.amount == 100.0

    def test_all_valid_categories(self):
        from api.schemas import TransactionInput
        import config
        for cat in config.MERCHANT_CATEGORIES:
            tx = TransactionInput(**self._make_valid_tx(merchant_category=cat))
            assert tx.merchant_category == cat

    def test_latitude_bounds(self):
        from api.schemas import TransactionInput
        with pytest.raises(Exception):
            TransactionInput(**self._make_valid_tx(merchant_lat=100))

    def test_longitude_bounds(self):
        from api.schemas import TransactionInput
        with pytest.raises(Exception):
            TransactionInput(**self._make_valid_tx(merchant_lon=200))

class TestFeedbackInputSchema:

    def test_valid_feedback(self):
        from api.schemas import FeedbackInput
        fb = FeedbackInput(transaction_id="tx-001", actual_label=1)
        assert fb.actual_label == 1

    def test_invalid_label(self):
        from api.schemas import FeedbackInput
        with pytest.raises(Exception):
            FeedbackInput(transaction_id="tx-001", actual_label=2)

    def test_empty_transaction_id(self):
        from api.schemas import FeedbackInput
        with pytest.raises(Exception):
            FeedbackInput(transaction_id="", actual_label=0)

class TestDataGenerator:

    def test_generates_correct_count(self):
        from data.generator import TransactionGenerator
        gen = TransactionGenerator(num_cards=10, num_merchants=5)
        df = gen.generate(100)
        assert len(df) == 100

    def test_fraud_ratio_approximate(self):
        from data.generator import TransactionGenerator
        gen = TransactionGenerator(num_cards=10, num_merchants=5, fraud_ratio=0.1)
        df = gen.generate(1000)
        actual_ratio = df["is_fraud"].mean()
        assert 0.05 <= actual_ratio <= 0.15

    def test_required_columns_present(self):
        from data.generator import TransactionGenerator
        gen = TransactionGenerator(num_cards=5, num_merchants=5)
        df = gen.generate(50)
        expected_cols = [
            "transaction_id", "timestamp", "card_id", "amount",
            "merchant_id", "merchant_category", "is_fraud",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_amounts_are_positive(self):
        from data.generator import TransactionGenerator
        gen = TransactionGenerator(num_cards=5, num_merchants=5)
        df = gen.generate(100)
        assert (df["amount"] > 0).all()

    def test_fraud_labels_binary(self):
        from data.generator import TransactionGenerator
        gen = TransactionGenerator(num_cards=5, num_merchants=5)
        df = gen.generate(100)
        assert set(df["is_fraud"].unique()).issubset({0, 1})

class TestTransactionDB:

    def test_create_and_query(self, tmp_path):
        from data.database import TransactionDB
        from data.generator import TransactionGenerator

        db = TransactionDB(db_path=tmp_path / "test.db")
        gen = TransactionGenerator(num_cards=5, num_merchants=5)
        df = gen.generate(20)
        inserted = db.insert_transactions(df)
        assert inserted == 20

        result = db.get_transactions(limit=10)
        assert len(result) <= 10

    def test_insert_prediction(self, tmp_path):
        from data.database import TransactionDB

        db = TransactionDB(db_path=tmp_path / "test.db")
        db.insert_prediction(
            transaction_id="tx-test-001",
            fraud_probability=0.85,
            is_fraud_predicted=1,
            risk_level="HIGH",
            explanation="Test explanation",
        )
        stats = db.get_stats()
        assert stats["predictions_count"] == 1

    def test_insert_feedback(self, tmp_path):
        from data.database import TransactionDB

        db = TransactionDB(db_path=tmp_path / "test.db")
        db.insert_feedback("tx-test-001", 1)
        stats = db.get_stats()
        assert stats["feedback_count"] == 1

    def test_get_stats(self, tmp_path):
        from data.database import TransactionDB

        db = TransactionDB(db_path=tmp_path / "test.db")
        stats = db.get_stats()
        assert "transactions_count" in stats
        assert "predictions_count" in stats
