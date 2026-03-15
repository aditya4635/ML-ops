import json
import uuid
import logging
import traceback
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from api.schemas import (
    TransactionInput,
    PredictionResponse,
    FeedbackInput,
    FeedbackResponse,
    HealthResponse,
    MetricsResponse,
    DriftReportResponse,
)
from data.database import TransactionDB
from ml.predict import FraudPredictor
from ml.explainer import FraudExplainer
from monitoring.drift import DriftMonitor
from monitoring.alerting import AlertService
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sentinel-mlops")
app = FastAPI(
    title="Sentinel-MLOps",
    description="Real-Time Fraud Detection System with ML Prediction, "
                "SHAP Explainability, and Drift Monitoring",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
db = TransactionDB()
predictor = None
explainer_service = None
drift_monitor = None
alert_service = AlertService(db)

@app.on_event("startup")
async def startup():

    global predictor, explainer_service, drift_monitor

    try:
        predictor = FraudPredictor()
        logger.info("✓ Fraud predictor loaded")
    except FileNotFoundError as e:
        logger.warning(f"⚠ Model not found: {e}")

    try:
        explainer_service = FraudExplainer()
        logger.info("✓ SHAP explainer loaded")
    except FileNotFoundError as e:
        logger.warning(f"⚠ Explainer not initialized: {e}")

    try:
        drift_monitor = DriftMonitor()
        logger.info("✓ Drift monitor initialized")
    except Exception as e:
        logger.warning(f"⚠ Drift monitor not initialized: {e}")
@app.middleware("http")
async def log_requests(request: Request, call_next):

    start = datetime.now()
    response = await call_next(request)
    duration = (datetime.now() - start).total_seconds()
    logger.info(
        f"{request.method} {request.url.path} → {response.status_code} "
        f"({duration:.3f}s)"
    )
    return response

@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: TransactionInput):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first.",
        )
    tx_data = transaction.model_dump()
    if not tx_data.get("transaction_id"):
        tx_data["transaction_id"] = str(uuid.uuid4())
    if not tx_data.get("timestamp"):
        tx_data["timestamp"] = datetime.now().isoformat()

    try:
        result = predictor.predict(tx_data)
        explanation = None
        feature_importance = None
        if explainer_service:
            try:
                shap_result = explainer_service.explain_prediction(tx_data)
                explanation = shap_result["top_reasons"]
                feature_importance = shap_result["feature_importance"]
            except Exception as e:
                logger.warning(f"SHAP explanation failed: {e}")
        import pandas as pd
        tx_df = pd.DataFrame([tx_data])
        db.insert_transactions(tx_df)
        db.insert_prediction(
            transaction_id=tx_data["transaction_id"],
            fraud_probability=result["fraud_probability"],
            is_fraud_predicted=result["is_fraud"],
            risk_level=result["risk_level"],
            explanation=explanation,
        )

        logger.info(
            f"Prediction: tx={tx_data['transaction_id'][:8]}... "
            f"prob={result['fraud_probability']:.4f} "
            f"risk={result['risk_level']}"
        )

        return PredictionResponse(
            transaction_id=tx_data["transaction_id"],
            fraud_probability=result["fraud_probability"],
            is_fraud=result["is_fraud"],
            risk_level=result["risk_level"],
            explanation=explanation,
            feature_importance=feature_importance,
        )

    except Exception as e:
        logger.error(f"Prediction error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(fb: FeedbackInput):

    try:
        db.insert_feedback(fb.transaction_id, fb.actual_label)
        alert_service.check_and_alert()

        logger.info(
            f"Feedback: tx={fb.transaction_id[:8]}... "
            f"label={fb.actual_label}"
        )

        return FeedbackResponse(
            status="success",
            transaction_id=fb.transaction_id,
            message=f"Ground truth label ({fb.actual_label}) recorded.",
        )

    except Exception as e:
        logger.error(f"Feedback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", response_model=HealthResponse)
async def health():

    model_metrics = None
    metrics_path = config.MODEL_PATH.with_suffix(".metrics.json")
    if metrics_path.exists():
        with open(metrics_path) as f:
            model_metrics = json.load(f)

    return HealthResponse(
        status="healthy" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        database_stats=db.get_stats(),
        model_metrics=model_metrics,
    )

@app.get("/metrics", response_model=MetricsResponse)
async def metrics():

    from sklearn.metrics import f1_score, precision_score, recall_score

    stats = db.get_stats()
    pf = db.get_predictions_with_feedback()

    f1 = precision = recall = None
    if len(pf) > 0:
        try:
            f1 = round(f1_score(pf["actual_label"], pf["is_fraud_predicted"]), 4)
            precision = round(precision_score(pf["actual_label"], pf["is_fraud_predicted"], zero_division=0), 4)
            recall = round(recall_score(pf["actual_label"], pf["is_fraud_predicted"], zero_division=0), 4)
        except Exception:
            pass

    alerts = db.get_alerts(limit=10)
    alert_active = f1 is not None and f1 < config.F1_ALERT_THRESHOLD

    return MetricsResponse(
        total_predictions=stats.get("predictions_count", 0),
        total_feedback=stats.get("feedback_count", 0),
        f1_score=f1,
        precision=precision,
        recall=recall,
        alert_active=alert_active,
        alerts=alerts,
    )

@app.get("/drift-report", response_model=DriftReportResponse)
async def drift_report():

    if drift_monitor is None:
        raise HTTPException(
            status_code=503,
            detail="Drift monitor not initialized. Ensure reference data exists.",
        )

    try:
        recent = db.get_recent_predictions(limit=200)
        if len(recent) < 10:
            return DriftReportResponse(
                drift_detected=False,
                num_drifted_features=0,
                total_features=len(config.MERCHANT_CATEGORIES),
                drifted_features=[],
                details={"message": "Not enough data for drift analysis (need ≥10 predictions)"},
            )

        report = drift_monitor.detect_drift(recent)
        return DriftReportResponse(**report)

    except Exception as e:
        logger.error(f"Drift report error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/dashboard-data")
async def dashboard_data():

    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        confusion_matrix,
    )

    stats = db.get_stats()
    pf = db.get_predictions_with_feedback()
    recent = db.get_recent_predictions(limit=50)
    alerts = db.get_alerts(limit=20)
    metrics_data = {
        "f1_score": None,
        "precision": None,
        "recall": None,
        "confusion_matrix": None,
    }
    if len(pf) > 0:
        try:
            metrics_data["f1_score"] = round(
                f1_score(pf["actual_label"], pf["is_fraud_predicted"]), 4
            )
            metrics_data["precision"] = round(
                precision_score(pf["actual_label"], pf["is_fraud_predicted"], zero_division=0), 4
            )
            metrics_data["recall"] = round(
                recall_score(pf["actual_label"], pf["is_fraud_predicted"], zero_division=0), 4
            )
            cm = confusion_matrix(
                pf["actual_label"], pf["is_fraud_predicted"]
            ).tolist()
            metrics_data["confusion_matrix"] = cm
        except Exception:
            pass
    model_metrics = None
    metrics_path = config.MODEL_PATH.with_suffix(".metrics.json")
    if metrics_path.exists():
        with open(metrics_path) as f:
            model_metrics = json.load(f)
    shap_importance = None
    if explainer_service and len(recent) > 0:
        try:
            shap_data = explainer_service.get_shap_summary_data(recent.head(20))
            shap_importance = shap_data.get("global_feature_importance")
        except Exception:
            pass
    recent_list = []
    if len(recent) > 0:
        for _, row in recent.head(20).iterrows():
            recent_list.append({
                "transaction_id": str(row.get("transaction_id", ""))[:8] + "...",
                "amount": float(row.get("amount", 0)),
                "merchant_category": str(row.get("merchant_category", "")),
                "fraud_probability": float(row.get("fraud_probability", 0)),
                "risk_level": str(row.get("risk_level", "UNKNOWN")),
                "is_fraud_predicted": int(row.get("is_fraud_predicted", 0)),
            })

    return {
        "stats": stats,
        "live_metrics": metrics_data,
        "model_metrics": model_metrics,
        "shap_importance": shap_importance,
        "recent_transactions": recent_list,
        "alerts": alerts,
        "f1_threshold": config.F1_ALERT_THRESHOLD,
    }
