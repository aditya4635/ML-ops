import random
import uuid
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

class TransactionGenerator:

    def __init__(
        self,
        num_cards: int = 500,
        num_merchants: int = 200,
        fraud_ratio: float = config.FRAUD_RATIO,
    ):
        self.num_cards = num_cards
        self.num_merchants = num_merchants
        self.fraud_ratio = fraud_ratio
        self.cards = self._generate_cards()
        self.merchants = self._generate_merchants()

    def _generate_cards(self) -> list[dict]:

        cards = []
        for _ in range(self.num_cards):
            home_lat = float(fake.latitude())
            home_lon = float(fake.longitude())
            cards.append({
                "card_id": str(uuid.uuid4())[:12],
                "holder_name": fake.name(),
                "avg_monthly_spend": round(random.uniform(500, 8000), 2),
                "home_lat": home_lat,
                "home_lon": home_lon,
                "preferred_categories": random.sample(
                    config.MERCHANT_CATEGORIES,
                    k=random.randint(3, 6),
                ),
            })
        return cards

    def _generate_merchants(self) -> list[dict]:

        merchants = []
        for _ in range(self.num_merchants):
            merchants.append({
                "merchant_id": str(uuid.uuid4())[:10],
                "merchant_name": fake.company(),
                "category": random.choice(config.MERCHANT_CATEGORIES),
                "lat": float(fake.latitude()),
                "lon": float(fake.longitude()),
            })
        return merchants

    def _generate_normal_transaction(
        self, card: dict, timestamp: datetime
    ) -> dict:
        if random.random() < 0.7:
            preferred = [
                m for m in self.merchants
                if m["category"] in card["preferred_categories"]
            ]
            merchant = random.choice(preferred) if preferred else random.choice(self.merchants)
        else:
            merchant = random.choice(self.merchants)
        avg = card["avg_monthly_spend"] / 30
        amount = round(max(1.0, np.random.lognormal(np.log(avg), 0.8)), 2)
        amount = min(amount, card["avg_monthly_spend"] * 0.5)

        return {
            "transaction_id": str(uuid.uuid4()),
            "timestamp": timestamp.isoformat(),
            "card_id": card["card_id"],
            "amount": round(amount, 2),
            "merchant_id": merchant["merchant_id"],
            "merchant_category": merchant["category"],
            "merchant_lat": merchant["lat"],
            "merchant_lon": merchant["lon"],
            "is_fraud": 0,
        }

    def _generate_fraud_transaction(
        self, card: dict, timestamp: datetime
    ) -> dict:

        fraud_type = random.choice([
            "high_amount", "unusual_category", "geographic_anomaly",
            "rapid_succession", "night_transaction",
        ])

        merchant = random.choice(self.merchants)
        tx = {
            "transaction_id": str(uuid.uuid4()),
            "timestamp": timestamp.isoformat(),
            "card_id": card["card_id"],
            "merchant_id": merchant["merchant_id"],
            "merchant_category": merchant["category"],
            "merchant_lat": merchant["lat"],
            "merchant_lon": merchant["lon"],
            "is_fraud": 1,
        }

        if fraud_type == "high_amount":
            tx["amount"] = round(
                card["avg_monthly_spend"] * random.uniform(0.3, 1.0), 2
            )
            high_risk = [
                m for m in self.merchants
                if m["category"] in config.HIGH_RISK_CATEGORIES
            ]
            if high_risk:
                m = random.choice(high_risk)
                tx["merchant_id"] = m["merchant_id"]
                tx["merchant_category"] = m["category"]
                tx["merchant_lat"] = m["lat"]
                tx["merchant_lon"] = m["lon"]

        elif fraud_type == "unusual_category":
            unusual = [
                c for c in config.MERCHANT_CATEGORIES
                if c not in card["preferred_categories"]
            ]
            if unusual:
                cat = random.choice(unusual)
                matching = [m for m in self.merchants if m["category"] == cat]
                if matching:
                    m = random.choice(matching)
                    tx["merchant_id"] = m["merchant_id"]
                    tx["merchant_category"] = m["category"]
                    tx["merchant_lat"] = m["lat"]
                    tx["merchant_lon"] = m["lon"]
            tx["amount"] = round(random.uniform(200, 5000), 2)

        elif fraud_type == "geographic_anomaly":
            tx["merchant_lat"] = card["home_lat"] + random.uniform(20, 60)
            tx["merchant_lon"] = card["home_lon"] + random.uniform(20, 60)
            tx["amount"] = round(random.uniform(100, 3000), 2)

        elif fraud_type == "rapid_succession":
            tx["amount"] = round(random.uniform(50, 500), 2)
            tx["timestamp"] = (
                timestamp - timedelta(minutes=random.randint(1, 5))
            ).isoformat()

        elif fraud_type == "night_transaction":
            night_time = timestamp.replace(
                hour=random.randint(2, 4),
                minute=random.randint(0, 59),
            )
            tx["timestamp"] = night_time.isoformat()
            tx["amount"] = round(random.uniform(200, 4000), 2)

        return tx

    def generate(
        self,
        num_transactions: int = config.NUM_TRAINING_SAMPLES,
        start_date: Optional[datetime] = None,
    ) -> pd.DataFrame:

        if start_date is None:
            start_date = datetime(2025, 1, 1)

        num_fraud = int(num_transactions * self.fraud_ratio)
        num_normal = num_transactions - num_fraud

        transactions = []
        for _ in range(num_normal):
            card = random.choice(self.cards)
            ts = start_date + timedelta(
                days=random.randint(0, 90),
                hours=random.randint(6, 22),
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59),
            )
            transactions.append(self._generate_normal_transaction(card, ts))
        for _ in range(num_fraud):
            card = random.choice(self.cards)
            ts = start_date + timedelta(
                days=random.randint(0, 90),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59),
            )
            transactions.append(self._generate_fraud_transaction(card, ts))

        df = pd.DataFrame(transactions)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        return df

if __name__ == "__main__":
    gen = TransactionGenerator()
    df = gen.generate(1000)
    print(f"Generated {len(df)} transactions")
    print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
    print(f"\nSample transactions:")
    print(df.head(10).to_string())
