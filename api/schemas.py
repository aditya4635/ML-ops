from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

class TransactionInput(BaseModel):

    transaction_id: Optional[str] = Field(
        default=None,
        description="Unique transaction identifier (auto-generated if not provided)",
    )
    timestamp: Optional[str] = Field(
        default=None,
        description="ISO format timestamp (defaults to current time)",
    )
    card_id: str = Field(
        ..., min_length=1, max_length=50,
        description="Credit card identifier",
    )
    amount: float = Field(
        ..., gt=0, le=1_000_000,
        description="Transaction amount in USD",
    )
    merchant_id: str = Field(
        ..., min_length=1, max_length=50,
        description="Merchant identifier",
    )
    merchant_category: str = Field(
        ..., min_length=1,
        description="Merchant category",
    )
    merchant_lat: Optional[float] = Field(
        default=0.0, ge=-90, le=90,
        description="Merchant latitude",
    )
    merchant_lon: Optional[float] = Field(
        default=0.0, ge=-180, le=180,
        description="Merchant longitude",
    )

    @field_validator("merchant_category")
    @classmethod
    def validate_category(cls, v: str) -> str:

        v = v.lower().strip()
        if v not in config.MERCHANT_CATEGORIES:
            valid = ", ".join(config.MERCHANT_CATEGORIES)
            raise ValueError(
                f"Invalid category '{v}'. Must be one of: {valid}"
            )
        return v

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, v: float) -> float:

        if v <= 0:
            raise ValueError("Amount must be positive")
        return round(v, 2)

class PredictionResponse(BaseModel):

    transaction_id: str
    fraud_probability: float = Field(ge=0, le=1)
    is_fraud: int = Field(ge=0, le=1)
    risk_level: str
    explanation: Optional[str] = None
    feature_importance: Optional[list[dict]] = None

class FeedbackInput(BaseModel):

    transaction_id: str = Field(
        ..., min_length=1,
        description="Transaction ID to provide feedback for",
    )
    actual_label: int = Field(
        ..., ge=0, le=1,
        description="Ground truth: 0 = legitimate, 1 = fraudulent",
    )

class FeedbackResponse(BaseModel):

    status: str
    transaction_id: str
    message: str

class HealthResponse(BaseModel):

    status: str
    model_loaded: bool
    database_stats: dict
    model_metrics: Optional[dict] = None

class MetricsResponse(BaseModel):

    total_predictions: int
    total_feedback: int
    f1_score: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    alert_active: bool = False
    alerts: list[dict] = []

class DriftReportResponse(BaseModel):

    drift_detected: bool
    num_drifted_features: int
    total_features: int
    drifted_features: list[str]
    details: Optional[dict] = None
