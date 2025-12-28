import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

def build_autoencoder(input_dim):
    input_layer = Input(shape=(input_dim,))

    encoded = Dense(16, activation="relu")(input_layer)
    encoded = Dense(8, activation="relu")(encoded)

    decoded = Dense(16, activation="relu")(encoded)
    decoded = Dense(input_dim, activation="linear")(decoded)

    autoencoder = Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(
        optimizer="adam",
        loss="mse"
    )

    return autoencoder


def train_autoencoder(X):
    autoencoder = build_autoencoder(X.shape[1])

    early_stop = EarlyStopping(
        monitor="loss",
        patience=5,
        restore_best_weights=True
    )

    autoencoder.fit(
        X,
        X,
        epochs=50,
        batch_size=256,
        shuffle=True,
        callbacks=[early_stop],
        verbose=1
    )

    return autoencoder


def detect_autoencoder_anomalies(autoencoder, X, df, threshold_percentile=95):
    reconstructions = autoencoder.predict(X)
    mse = np.mean(np.square(X - reconstructions), axis=1)

    threshold = np.percentile(mse, threshold_percentile)

    df["ae_error"] = mse
    df["ae_anomaly"] = (mse > threshold).astype(int)

    return df
