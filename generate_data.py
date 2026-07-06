"""
generate_data.py — This script generates our fake credit card transactions.

Why generate synthetic data instead of just downloading a Kaggle dataset?
Most real fraud datasets (like the famous ULB Kaggle one) use PCA-transformed features 
(V1, V2, V3...) to protect user privacy. That's great for privacy, but terrible for 
building a portfolio project because you can't explain what "V17" means in an interview.
By generating my own data, I can use real, understandable features.

Here's why I chose these specific features:
- transaction_amount: Fraud usually happens at the extremes (draining the card or tiny tests). 
  Normal purchases hover around the person's usual habits.
- distance_from_home: If you buy coffee in New York and 5 minutes later buy a TV in London, 
  that's physically impossible. Distance is a massive red flag.
- time_since_last_trans: Used alongside distance to catch impossible travel.
- declined_last_24h: Fraudsters often test stolen cards with small amounts first. If they get 
  declined a few times, a big purchase right after is highly suspicious.
- avg_amount_ratio: A $2k purchase is normal for a rich person, but an anomaly for a student. 
  This ratio normalizes spending behavior.
- online_transaction: Card-not-present (online) is always riskier.
- foreign_transaction: Swiping abroad adds risk, especially if it's a huge amount.

I also threw in some intentional noise. Real data is messy, and some fraud looks exactly 
like normal behavior. This ensures our model won't hit an unrealistic 100% accuracy.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
NUM_TRANSACTIONS = 60_000
FRAUD_RATE = 0.012  # 1.2% fraud — realistic for retail card networks


def generate_genuine(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generates the normal, boring everyday purchases."""
    return pd.DataFrame({
        "transaction_amount": rng.lognormal(mean=3.5, sigma=0.9, size=n).clip(1, 800),
        "distance_from_home": rng.exponential(scale=8, size=n).clip(0, 120),
        "time_since_last_trans": rng.exponential(scale=300, size=n).clip(1, 2000),
        "declined_last_24h": rng.choice([0, 1], size=n, p=[0.92, 0.08]),
        "avg_amount_ratio": rng.lognormal(mean=0.0, sigma=0.4, size=n).clip(0.1, 5.0),
        "online_transaction": rng.choice([0, 1], size=n, p=[0.6, 0.4]),
        "foreign_transaction": rng.choice([0, 1], size=n, p=[0.95, 0.05]),
        "is_fraud": 0,
    })


def generate_fraud(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Generates fraudulent transactions using three distinct patterns:
    1. High-value drain (maxing out the card)
    2. Impossible travel (buying something far away right after another purchase)
    3. Card testing (trying small amounts online after getting declined)
    """
    n_drain = int(n * 0.40)
    n_travel = int(n * 0.35)
    n_testing = n - n_drain - n_travel

    # Pattern 1: The High-Value Drain (~40% of our fraud)
    drain = pd.DataFrame({
        "transaction_amount": rng.lognormal(mean=6.5, sigma=0.8, size=n_drain).clip(300, 5000),
        "distance_from_home": rng.exponential(scale=15, size=n_drain).clip(0, 200),
        "time_since_last_trans": rng.exponential(scale=400, size=n_drain).clip(5, 3000),
        "declined_last_24h": rng.choice([0, 1, 2], size=n_drain, p=[0.5, 0.3, 0.2]),
        "avg_amount_ratio": rng.uniform(8, 80, size=n_drain),
        "online_transaction": rng.choice([0, 1], size=n_drain, p=[0.3, 0.7]),
        "foreign_transaction": rng.choice([0, 1], size=n_drain, p=[0.5, 0.5]),
        "is_fraud": 1,
    })

    # Pattern 2: Impossible Travel (~40% of our fraud)
    travel = pd.DataFrame({
        "transaction_amount": rng.lognormal(mean=4.5, sigma=0.7, size=n_travel).clip(50, 1500),
        "distance_from_home": rng.uniform(200, 600, size=n_travel),
        "time_since_last_trans": rng.uniform(1, 10, size=n_travel),  # minutes — impossible
        "declined_last_24h": rng.choice([0, 1], size=n_travel, p=[0.7, 0.3]),
        "avg_amount_ratio": rng.lognormal(mean=1.5, sigma=0.6, size=n_travel).clip(0.5, 20),
        "online_transaction": rng.choice([0, 1], size=n_travel, p=[0.4, 0.6]),
        "foreign_transaction": rng.choice([0, 1], size=n_travel, p=[0.3, 0.7]),
        "is_fraud": 1,
    })

    # Pattern 3: Card Testing (~20% of our fraud)
    testing = pd.DataFrame({
        "transaction_amount": rng.lognormal(mean=4.0, sigma=0.5, size=n_testing).clip(20, 800),
        "distance_from_home": rng.exponential(scale=20, size=n_testing).clip(0, 150),
        "time_since_last_trans": rng.exponential(scale=60, size=n_testing).clip(1, 500),
        "declined_last_24h": rng.choice([2, 3, 4, 5], size=n_testing, p=[0.4, 0.3, 0.2, 0.1]),
        "avg_amount_ratio": rng.lognormal(mean=0.8, sigma=0.5, size=n_testing).clip(0.5, 15),
        "online_transaction": rng.choice([0, 1], size=n_testing, p=[0.5, 0.5]),
        "foreign_transaction": rng.choice([0, 1], size=n_testing, p=[0.6, 0.4]),
        "is_fraud": 1,
    })

    return pd.concat([drain, travel, testing], ignore_index=True)


def add_noise(df: pd.DataFrame, rng: np.random.Generator, noise_rate: float = 0.03) -> pd.DataFrame:
    """
    Adds some random noise by flipping a small percentage of the labels. 
    This prevents the model from just memorizing the patterns perfectly.
    """
    n_flip = int(len(df) * noise_rate)
    flip_idx = rng.choice(df.index, size=n_flip, replace=False)
    df.loc[flip_idx, "is_fraud"] = 1 - df.loc[flip_idx, "is_fraud"]
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED)

    n_fraud = int(NUM_TRANSACTIONS * FRAUD_RATE)
    n_genuine = NUM_TRANSACTIONS - n_fraud

    print("\n[1/3] Generating genuine transactions...")
    genuine = generate_genuine(n_genuine, rng)
    fraud = generate_fraud(n_fraud, rng)

    df = pd.concat([genuine, fraud], ignore_index=True)
    df = add_noise(df, rng)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    output_path = "credit_card_transactions.csv"
    df.to_csv(output_path, index=False)

    fraud_count = df["is_fraud"].sum()
    print(f"Dataset saved -> {output_path}")
    print(f"  Total rows  : {len(df):,}")
    print(f"  Genuine     : {len(df) - fraud_count:,}")
    print(f"  Fraud       : {fraud_count:,}  ({fraud_count / len(df) * 100:.2f}%)")
