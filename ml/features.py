import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
FEATURE_COLUMNS = [
    "log_amount",
    "amount_zscore",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_night",
    "is_high_risk_category",
    "merchant_category_encoded",
    "distance_from_origin",
    "tx_frequency",
    "avg_amount_ratio",
    "amount_velocity",
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["log_amount"] = np.log1p(df["amount"].clip(lower=0))

    amount_mean = df["amount"].mean()
    amount_std = df["amount"].std()
    if amount_std > 0:
        df["amount_zscore"] = (df["amount"] - amount_mean) / amount_std
    else:
        df["amount_zscore"] = 0.0
    if "timestamp" in df.columns and pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["hour_of_day"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype(int)
    else:
        df["hour_of_day"] = 12
        df["day_of_week"] = 0
        df["is_weekend"] = 0
        df["is_night"] = 0
    category_map = {
        cat: idx for idx, cat in enumerate(config.MERCHANT_CATEGORIES)
    }
    df["merchant_category_encoded"] = (
        df["merchant_category"]
        .map(category_map)
        .fillna(len(config.MERCHANT_CATEGORIES))
        .astype(int)
    )
    df["is_high_risk_category"] = (
        df["merchant_category"]
        .isin(config.HIGH_RISK_CATEGORIES)
        .astype(int)
    )
    if "merchant_lat" in df.columns and "merchant_lon" in df.columns:
        df["distance_from_origin"] = np.sqrt(
            df["merchant_lat"].fillna(0) ** 2
            + df["merchant_lon"].fillna(0) ** 2
        )
    else:
        df["distance_from_origin"] = 0.0
    if "card_id" in df.columns and len(df) > 1:
        card_counts = df["card_id"].value_counts()
        df["tx_frequency"] = df["card_id"].map(card_counts).fillna(1).astype(float)
        card_avg = df.groupby("card_id")["amount"].transform("mean")
        df["avg_amount_ratio"] = (df["amount"] / card_avg.clip(lower=1.0)).fillna(1.0)
        card_std = df.groupby("card_id")["amount"].transform("std").fillna(0)
        df["amount_velocity"] = card_std
    else:
        df["tx_frequency"] = 1.0
        df["avg_amount_ratio"] = 1.0
        df["amount_velocity"] = 0.0

    return df

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:

    featured = engineer_features(df)
    for col in FEATURE_COLUMNS:
        if col not in featured.columns:
            featured[col] = 0.0
    return featured[FEATURE_COLUMNS].astype(float)
