import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    # Base features
    df["DC_AC_RATIO"] = df["DC_POWER"] / (df["AC_POWER"] + 1)

    # Rolling window features (1 hour = 60 samples)
    df["AC_POWER_MEAN_1H"] = df["AC_POWER"].rolling(window=60).mean()
    df["AC_POWER_STD_1H"] = df["AC_POWER"].rolling(window=60).std()

    # Feature list
    features = [
        "DC_POWER",
        "AC_POWER",
        "DC_AC_RATIO",
        "AC_POWER_MEAN_1H",
        "AC_POWER_STD_1H",
        "DAILY_YIELD"
    ]

    # Drop rows with NaN (rolling creates NaNs)
    df_clean = df.dropna(subset=features).reset_index(drop=True)

    X = df_clean[features]

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, df_clean
