"""
utils.py — Just some shared helper functions I use for loading data and scaling.

Why did I use RobustScaler instead of StandardScaler?
Transaction amounts have crazy outliers (like someone buying a $5k TV). 
RobustScaler uses the median and IQR instead of the mean and standard deviation, 
so those extreme purchases don't completely mess up the scaling for normal transactions.

Also, notice how I only fit the scaler on the *training* data and save it. 
When making a new prediction, I load that same saved scaler. If I fit it on the 
entire dataset or test set, that's data leakage! (A very common interview trap).
"""

import joblib
import pandas as pd
from sklearn.preprocessing import RobustScaler

# These are the exact features the model was trained on, in this exact order.
# When the Express server calls predict.py, it HAS to send them in this order.
FEATURE_COLUMNS = [
    "transaction_amount",
    "distance_from_home",
    "time_since_last_trans",
    "declined_last_24h",
    "avg_amount_ratio",
    "online_transaction",
    "foreign_transaction",
]

# I only want to scale the continuous numbers. Binary flags (0 or 1) stay as they are.
COLUMNS_TO_SCALE = [
    "transaction_amount",
    "distance_from_home",
    "time_since_last_trans",
    "avg_amount_ratio",
]


def load_data(filepath: str) -> pd.DataFrame:
    """Just a quick wrapper to load the CSV."""
    return pd.read_csv(filepath)


def fit_and_save_scaler(X_train: pd.DataFrame, scaler_path: str) -> RobustScaler:
    """
    Fits the scaler purely on the training set and saves it to a file.
    Doing this prevents information from the test set leaking into the training phase.
    """
    scaler = RobustScaler()
    scaler.fit(X_train[COLUMNS_TO_SCALE])
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved -> {scaler_path}")
    return scaler


def apply_scaler(X: pd.DataFrame, scaler: RobustScaler) -> pd.DataFrame:
    """Applies the pre-fit scaler to the dataframe. Leaves the binary columns alone."""
    X = X.copy()
    X[COLUMNS_TO_SCALE] = scaler.transform(X[COLUMNS_TO_SCALE])
    return X


def load_scaler(scaler_path: str) -> RobustScaler:
    """Loads the scaler we saved earlier from disk."""
    return joblib.load(scaler_path)
