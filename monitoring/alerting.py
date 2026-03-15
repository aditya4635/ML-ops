import logging
from datetime import datetime
from typing import Optional

import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger("sentinel-mlops.alerting")

class AlertService:

    def __init__(self, db):

        self.db = db
        self.threshold = config.F1_ALERT_THRESHOLD
        self.min_feedback = config.MIN_FEEDBACK_FOR_ALERT

    def check_and_alert(self) -> Optional[dict]:

        from sklearn.metrics import f1_score, precision_score, recall_score

        pf = self.db.get_predictions_with_feedback()

        if len(pf) < self.min_feedback:
            return None

        try:
            f1 = f1_score(pf["actual_label"], pf["is_fraud_predicted"])
            precision = precision_score(
                pf["actual_label"], pf["is_fraud_predicted"], zero_division=0
            )
            recall = recall_score(
                pf["actual_label"], pf["is_fraud_predicted"], zero_division=0
            )
        except Exception as e:
            logger.error(f"Could not compute metrics: {e}")
            return None

        if f1 < self.threshold:
            message = (
                f"⚠ ALERT: F1-score dropped to {f1:.4f} "
                f"(threshold: {self.threshold}). "
                f"Precision: {precision:.4f}, Recall: {recall:.4f}. "
                f"Based on {len(pf)} feedback samples. "
                f"Model retraining may be required."
            )

            logger.warning(message)

            self.db.insert_alert(
                alert_type="f1_degradation",
                message=message,
                metric_value=round(f1, 4),
                threshold=self.threshold,
            )

            return {
                "alert_type": "f1_degradation",
                "f1_score": round(f1, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "threshold": self.threshold,
                "num_samples": len(pf),
                "message": message,
            }

        logger.info(
            f"F1 check passed: {f1:.4f} ≥ {self.threshold} "
            f"({len(pf)} samples)"
        )
        return None

    def get_status(self) -> dict:

        from sklearn.metrics import f1_score

        pf = self.db.get_predictions_with_feedback()
        alerts = self.db.get_alerts(limit=5)

        current_f1 = None
        if len(pf) >= self.min_feedback:
            try:
                current_f1 = round(
                    f1_score(pf["actual_label"], pf["is_fraud_predicted"]), 4
                )
            except Exception:
                pass

        return {
            "threshold": self.threshold,
            "current_f1": current_f1,
            "feedback_count": len(pf),
            "min_feedback_required": self.min_feedback,
            "alert_active": current_f1 is not None and current_f1 < self.threshold,
            "recent_alerts": alerts,
        }
