import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data.generator import TransactionGenerator
from data.database import TransactionDB
from ml.features import engineer_features, get_feature_matrix, FEATURE_COLUMNS

def train_model(
    df: pd.DataFrame = None,
    save_path: Path = None,
) -> dict:

    save_path = save_path or config.MODEL_PATH
    if df is None:
        print("[TRAIN] Generating synthetic training data...")
        gen = TransactionGenerator()
        df = gen.generate(config.NUM_TRAINING_SAMPLES)

    print(f"[TRAIN] Dataset size: {len(df)} transactions")
    print(f"[TRAIN] Fraud rate: {df['is_fraud'].mean():.2%}")
    X = get_feature_matrix(df)
    y = df["is_fraud"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=42,
    )

    print(f"[TRAIN] Train set: {len(X_train)} | Test set: {len(X_test)}")
    print(f"[TRAIN] Train fraud rate: {y_train.mean():.2%}")
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    print(f"[TRAIN] scale_pos_weight: {scale_pos_weight:.2f}")
    params = config.XGBOOST_PARAMS.copy()
    params["scale_pos_weight"] = scale_pos_weight

    model = XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        "f1_score": round(f1, 4),
        "auc_roc": round(auc_roc, 4),
        "avg_precision": round(avg_precision, 4),
        "precision": round(report["1"]["precision"], 4),
        "recall": round(report["1"]["recall"], 4),
        "confusion_matrix": cm,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "fraud_rate": round(df["is_fraud"].mean(), 4),
        "scale_pos_weight": round(scale_pos_weight, 2),
        "feature_columns": FEATURE_COLUMNS,
    }

    print(f"\n[TRAIN] ═══ Model Performance ═══")
    print(f"  F1 Score:           {metrics['f1_score']}")
    print(f"  AUC-ROC:            {metrics['auc_roc']}")
    print(f"  Avg Precision:      {metrics['avg_precision']}")
    print(f"  Precision (fraud):  {metrics['precision']}")
    print(f"  Recall (fraud):     {metrics['recall']}")
    print(f"  Confusion Matrix:   {cm}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)
    print(f"\n[TRAIN] Model saved to: {save_path}")
    metrics_path = save_path.with_suffix(".metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[TRAIN] Metrics saved to: {metrics_path}")
    ref_df = engineer_features(df)
    ref_features = ref_df[FEATURE_COLUMNS + ["is_fraud"]].copy()
    ref_features.to_csv(config.REFERENCE_DATA_PATH, index=False)
    print(f"[TRAIN] Reference data saved to: {config.REFERENCE_DATA_PATH}")
    db = TransactionDB()
    inserted = db.insert_transactions(df)
    print(f"[TRAIN] Stored {inserted} transactions in database")

    return metrics

if __name__ == "__main__":
    metrics = train_model()
    print(f"\n[TRAIN] Training complete! Metrics: {json.dumps(metrics, indent=2)}")
