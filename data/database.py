import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

class TransactionDB:

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = str(db_path or config.DB_PATH)
        self.create_tables()

    def _connect(self) -> sqlite3.Connection:

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def create_tables(self):

        conn = self._connect()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    card_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    merchant_id TEXT,
                    merchant_category TEXT,
                    merchant_lat REAL,
                    merchant_lon REAL,
                    is_fraud INTEGER
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT NOT NULL,
                    fraud_probability REAL NOT NULL,
                    is_fraud_predicted INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    explanation TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id)
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT NOT NULL,
                    actual_label INTEGER NOT NULL,
                    created_at TEXT DEFAULT (datetime('now')),
                    FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metric_value REAL,
                    threshold REAL,
                    created_at TEXT DEFAULT (datetime('now'))
                );
            """)
            conn.commit()
        finally:
            conn.close()

    def insert_transactions(self, df: pd.DataFrame) -> int:

        conn = self._connect()
        try:
            records = df.to_dict("records")
            inserted = 0
            for rec in records:
                try:
                    conn.execute(
                        """INSERT OR IGNORE INTO transactions
                           (transaction_id, timestamp, card_id, amount,
                            merchant_id, merchant_category, merchant_lat,
                            merchant_lon, is_fraud)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            rec["transaction_id"],
                            str(rec["timestamp"]),
                            rec["card_id"],
                            rec["amount"],
                            rec["merchant_id"],
                            rec["merchant_category"],
                            rec.get("merchant_lat"),
                            rec.get("merchant_lon"),
                            rec.get("is_fraud"),
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    pass
            conn.commit()
            return inserted
        finally:
            conn.close()

    def insert_prediction(
        self,
        transaction_id: str,
        fraud_probability: float,
        is_fraud_predicted: int,
        risk_level: str,
        explanation: Optional[str] = None,
    ):

        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO predictions
                   (transaction_id, fraud_probability, is_fraud_predicted,
                    risk_level, explanation)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    transaction_id,
                    fraud_probability,
                    is_fraud_predicted,
                    risk_level,
                    explanation,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def insert_feedback(self, transaction_id: str, actual_label: int):

        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO feedback
                   (transaction_id, actual_label)
                   VALUES (?, ?)""",
                (transaction_id, actual_label),
            )
            conn.commit()
        finally:
            conn.close()

    def insert_alert(
        self,
        alert_type: str,
        message: str,
        metric_value: float,
        threshold: float,
    ):

        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO alerts
                   (alert_type, message, metric_value, threshold)
                   VALUES (?, ?, ?, ?)""",
                (alert_type, message, metric_value, threshold),
            )
            conn.commit()
        finally:
            conn.close()

    def get_transactions(
        self, limit: int = 1000, offset: int = 0
    ) -> pd.DataFrame:

        conn = self._connect()
        try:
            df = pd.read_sql_query(
                "SELECT * FROM transactions ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                conn,
                params=(limit, offset),
            )
            return df
        finally:
            conn.close()

    def get_predictions_with_feedback(self) -> pd.DataFrame:

        conn = self._connect()
        try:
            df = pd.read_sql_query(
                """SELECT p.transaction_id, p.fraud_probability,
                          p.is_fraud_predicted, p.risk_level,
                          f.actual_label
                   FROM predictions p
                   INNER JOIN feedback f
                       ON p.transaction_id = f.transaction_id""",
                conn,
            )
            return df
        finally:
            conn.close()

    def get_recent_predictions(self, limit: int = 100) -> pd.DataFrame:

        conn = self._connect()
        try:
            df = pd.read_sql_query(
                """SELECT p.*, t.amount, t.merchant_category,
                          t.merchant_lat, t.merchant_lon, t.card_id
                   FROM predictions p
                   LEFT JOIN transactions t
                       ON p.transaction_id = t.transaction_id
                   ORDER BY p.created_at DESC
                   LIMIT ?""",
                conn,
                params=(limit,),
            )
            return df
        finally:
            conn.close()

    def get_alerts(self, limit: int = 50) -> list[dict]:

        conn = self._connect()
        try:
            cursor = conn.execute(
                "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_stats(self) -> dict:

        conn = self._connect()
        try:
            stats = {}
            for table in ["transactions", "predictions", "feedback", "alerts"]:
                cursor = conn.execute(f"SELECT COUNT(*) FROM {table}")
                stats[f"{table}_count"] = cursor.fetchone()[0]
            return stats
        finally:
            conn.close()
