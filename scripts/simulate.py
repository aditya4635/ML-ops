import sys
import time
import json
import random
import os
from pathlib import Path

import requests
import pandas as pd
import numpy as np
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

API_BASE = os.getenv("API_URL", "http://localhost:8000")
NUM_TRANSACTIONS = 1000

def run_simulation():

    print("=" * 70)
    print("  SENTINEL-MLOps -- Transaction Simulation")
    print("=" * 70)
    print(f"  Transactions to simulate: {NUM_TRANSACTIONS}")
    print(f"  API endpoint: {API_BASE}/predict")
    print()
    print("[1/4] Generating synthetic transactions...")
    from data.generator import TransactionGenerator
    gen = TransactionGenerator()
    df = gen.generate(NUM_TRANSACTIONS)
    print(f"  Generated {len(df)} transactions")
    print(f"  Actual fraud rate: {df['is_fraud'].mean():.2%}")
    print()
    print("[2/4] Sending transactions to /predict endpoint...")
    results = []
    errors = 0
    start_time = time.time()

    session = requests.Session()

    for idx, row in df.iterrows():
        tx_payload = {
            "transaction_id": row["transaction_id"],
            "timestamp": str(row["timestamp"]),
            "card_id": row["card_id"],
            "amount": float(row["amount"]),
            "merchant_id": row["merchant_id"],
            "merchant_category": row["merchant_category"],
            "merchant_lat": float(row.get("merchant_lat", 0)),
            "merchant_lon": float(row.get("merchant_lon", 0)),
        }

        try:
            resp = session.post(
                f"{API_BASE}/predict",
                json=tx_payload,
                timeout=10,
            )
            if resp.status_code == 200:
                pred = resp.json()
                results.append({
                    "transaction_id": row["transaction_id"],
                    "actual": int(row["is_fraud"]),
                    "predicted": pred["is_fraud"],
                    "probability": pred["fraud_probability"],
                    "risk_level": pred["risk_level"],
                })
            else:
                errors += 1
        except requests.exceptions.RequestException as e:
            errors += 1
        done = idx + 1
        if done % 100 == 0 or done == len(df):
            elapsed = time.time() - start_time
            rate = done / elapsed if elapsed > 0 else 0
            print(f"  Processed: {done}/{len(df)} ({rate:.0f} tx/s) | Errors: {errors}")

    elapsed_total = time.time() - start_time
    print(f"  [OK] Completed in {elapsed_total:.1f}s")
    print()
    print("[3/4] Submitting ground-truth feedback...")
    feedback_count = 0
    for r in results:
        try:
            resp = session.post(
                f"{API_BASE}/feedback",
                json={
                    "transaction_id": r["transaction_id"],
                    "actual_label": r["actual"],
                },
                timeout=5,
            )
            if resp.status_code == 200:
                feedback_count += 1
        except requests.exceptions.RequestException:
            pass

        if (feedback_count) % 200 == 0 and feedback_count > 0:
            print(f"  Submitted: {feedback_count}")

    print(f"  [OK] {feedback_count} feedback labels submitted")
    print()
    print("[4/4] Calculating performance metrics...")
    print()

    if not results:
        print("  [FAIL] No results to analyze. Ensure the API is running.")
        return

    res_df = pd.DataFrame(results)
    actuals = res_df["actual"].values
    predicted = res_df["predicted"].values
    probas = res_df["probability"].values

    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        accuracy_score, confusion_matrix,
        average_precision_score, roc_auc_score,
        classification_report,
    )

    f1 = f1_score(actuals, predicted)
    precision = precision_score(actuals, predicted, zero_division=0)
    recall = recall_score(actuals, predicted, zero_division=0)
    accuracy = accuracy_score(actuals, predicted)
    auc_roc = roc_auc_score(actuals, probas)
    avg_precision = average_precision_score(actuals, probas)
    cm = confusion_matrix(actuals, predicted)

    total_flagged = int(predicted.sum())
    true_fraud = int(actuals.sum())
    false_positives = int(cm[0][1]) if cm.shape[0] > 1 else 0
    false_negatives = int(cm[1][0]) if cm.shape[0] > 1 else 0
    risk_dist = res_df["risk_level"].value_counts().to_dict()

    print("=" * 70)
    print("  SIMULATION RESULTS")
    print("=" * 70)
    print(f"  Transactions Processed:  {len(results)}")
    print(f"  Errors:                  {errors}")
    print(f"  Processing Time:         {elapsed_total:.1f}s")
    print(f"  Throughput:              {len(results)/elapsed_total:.0f} tx/s")
    print()
    print("  --- Classification Metrics ---")
    f1_status = "[PASS]" if f1 >= 0.85 else "[WARN] BELOW THRESHOLD"
    print(f"  F1 Score:                {f1:.4f}  {f1_status}")
    print(f"  Precision:               {precision:.4f}")
    print(f"  Recall:                  {recall:.4f}")
    print(f"  Accuracy:                {accuracy:.4f}")
    print(f"  AUC-ROC:                 {auc_roc:.4f}")
    print(f"  Avg Precision:           {avg_precision:.4f}")
    print()
    print("  --- Confusion Matrix ---")
    print(f"  True Positives:          {cm[1][1] if cm.shape[0] > 1 else 0}")
    print(f"  True Negatives:          {cm[0][0]}")
    print(f"  False Positives:         {false_positives}")
    print(f"  False Negatives:         {false_negatives}")
    print()
    print("  --- Summary ---")
    print(f"  Actual Fraud Count:      {true_fraud} ({true_fraud/len(results)*100:.1f}%)")
    print(f"  Total Flagged:           {total_flagged}")
    fpr = false_positives / (cm[0][0] + false_positives) * 100 if (cm[0][0] + false_positives) > 0 else 0
    print(f"  False Positive Rate:     {fpr:.1f}%")
    print()
    print("  --- Risk Distribution ---")
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "MINIMAL"]:
        count = risk_dist.get(level, 0)
        bar = "#" * min(count // 2, 40)
        print(f"  {level:10s}  {count:4d}  {bar}")
    print()
    print("=" * 70)
    print(f"  Simulation complete. F1={f1:.4f}")
    print("=" * 70)
    report = {
        "total_transactions": len(results),
        "errors": errors,
        "elapsed_seconds": round(elapsed_total, 2),
        "throughput_tx_per_sec": round(len(results)/elapsed_total, 1),
        "f1_score": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
        "auc_roc": round(auc_roc, 4),
        "avg_precision": round(avg_precision, 4),
        "confusion_matrix": cm.tolist(),
        "actual_fraud_count": int(true_fraud),
        "total_flagged": int(total_flagged),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "risk_distribution": risk_dist,
    }

    report_path = config.DATA_DIR / "simulation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved to: {report_path}")

if __name__ == "__main__":
    run_simulation()
