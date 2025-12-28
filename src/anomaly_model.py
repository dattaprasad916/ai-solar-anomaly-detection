from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import numpy as np

def train_anomaly_models(X):
    # Global anomaly detector
    iso_model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42
    )
    iso_model.fit(X)

    # Local anomaly detector
    lof_model = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.02
    )
    lof_preds = lof_model.fit_predict(X)

    return iso_model, lof_preds


def detect_anomalies(iso_model, lof_preds, X, df):
    iso_preds = iso_model.predict(X)

    df["iso_anomaly"] = (iso_preds == -1).astype(int)
    df["lof_anomaly"] = (lof_preds == -1).astype(int)

    # Ensemble decision
    df["final_anomaly"] = (
        (df["iso_anomaly"] == 1) |
        (df["lof_anomaly"] == 1)
    ).astype(int)

    return df
