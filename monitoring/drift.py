import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from ml.features import engineer_features, FEATURE_COLUMNS

logger = logging.getLogger("sentinel-mlops.drift")

class DriftMonitor:

    def __init__(self, reference_data_path: Optional[Path] = None):
        self.reference_path = reference_data_path or config.REFERENCE_DATA_PATH
        self.reference_data = None
        self._load_reference()

    def _load_reference(self):

        if self.reference_path.exists():
            self.reference_data = pd.read_csv(self.reference_path)
            logger.info(
                f"Loaded reference data: {len(self.reference_data)} rows"
            )
        else:
            logger.warning(
                f"Reference data not found at {self.reference_path}. "
                "Train the model first."
            )

    def detect_drift(self, current_data: pd.DataFrame) -> dict:

        if self.reference_data is None:
            return {
                "drift_detected": False,
                "num_drifted_features": 0,
                "total_features": len(FEATURE_COLUMNS),
                "drifted_features": [],
                "details": {"error": "No reference data available"},
            }

        try:
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset
            current_featured = engineer_features(current_data)
            common_cols = [
                c for c in FEATURE_COLUMNS
                if c in self.reference_data.columns
                and c in current_featured.columns
            ]

            if not common_cols:
                return {
                    "drift_detected": False,
                    "num_drifted_features": 0,
                    "total_features": len(FEATURE_COLUMNS),
                    "drifted_features": [],
                    "details": {"error": "No common features for drift analysis"},
                }

            ref = self.reference_data[common_cols].dropna()
            cur = current_featured[common_cols].dropna()
            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref, current_data=cur)

            result = report.as_dict()
            drift_info = result.get("metrics", [{}])[0].get("result", {})
            dataset_drift = drift_info.get("dataset_drift", False)
            n_drifted = drift_info.get("number_of_drifted_columns", 0)
            drift_by_columns = drift_info.get("drift_by_columns", {})
            drifted_features = [
                col for col, info in drift_by_columns.items()
                if info.get("column_drifted", False)
            ]

            return {
                "drift_detected": dataset_drift,
                "num_drifted_features": n_drifted,
                "total_features": len(common_cols),
                "drifted_features": drifted_features,
                "details": {
                    "share_of_drifted_columns": drift_info.get(
                        "share_of_drifted_columns", 0
                    ),
                    "dataset_drift": dataset_drift,
                },
            }

        except ImportError:
            logger.warning("EvidentlyAI not installed. Using fallback drift detection.")
            return self._fallback_drift_detection(current_data)

        except Exception as e:
            logger.error(f"Drift detection error: {e}")
            return self._fallback_drift_detection(current_data)

    def _fallback_drift_detection(self, current_data: pd.DataFrame) -> dict:

        if self.reference_data is None:
            return {
                "drift_detected": False,
                "num_drifted_features": 0,
                "total_features": len(FEATURE_COLUMNS),
                "drifted_features": [],
                "details": {"method": "fallback", "error": "No reference data"},
            }

        current_featured = engineer_features(current_data)
        common_cols = [
            c for c in FEATURE_COLUMNS
            if c in self.reference_data.columns
            and c in current_featured.columns
        ]

        drifted = []
        for col in common_cols:
            ref_vals = self.reference_data[col].dropna()
            cur_vals = current_featured[col].dropna()

            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue
            ref_mean, ref_std = ref_vals.mean(), ref_vals.std()
            cur_mean, cur_std = cur_vals.mean(), cur_vals.std()

            if ref_std > 0:
                mean_shift = abs(cur_mean - ref_mean) / ref_std
                if mean_shift > 2.0:
                    drifted.append(col)

        return {
            "drift_detected": len(drifted) > len(common_cols) * 0.3,
            "num_drifted_features": len(drifted),
            "total_features": len(common_cols),
            "drifted_features": drifted,
            "details": {"method": "statistical_fallback"},
        }
