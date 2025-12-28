import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.callbacks import EarlyStopping

def create_sequences(X, seq_len=24):
    sequences = []
    for i in range(len(X) - seq_len):
        sequences.append(X[i:i + seq_len])
    return np.array(sequences)


def build_lstm_autoencoder(seq_len, n_features):
    inputs = Input(shape=(seq_len, n_features))

    encoded = LSTM(64, activation="relu", return_sequences=False)(inputs)
    decoded = RepeatVector(seq_len)(encoded)
    decoded = LSTM(64, activation="relu", return_sequences=True)(decoded)
    outputs = TimeDistributed(Dense(n_features))(decoded)

    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")

    return model


def train_lstm_autoencoder(X_scaled, seq_len=24):
    X_seq = create_sequences(X_scaled, seq_len)

    model = build_lstm_autoencoder(seq_len, X_seq.shape[2])

    early_stop = EarlyStopping(
        monitor="loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_seq,
        X_seq,
        epochs=30,
        batch_size=128,
        shuffle=False,
        callbacks=[early_stop],
        verbose=1
    )

    return model, X_seq


def detect_lstm_anomalies(model, X_seq, df, seq_len=24, percentile=95):
    recon = model.predict(X_seq)
    mse = np.mean(np.square(X_seq - recon), axis=(1, 2))

    threshold = np.percentile(mse, percentile)

    flags = (mse > threshold).astype(int)

    df = df.iloc[seq_len:].copy()
    df["lstm_error"] = mse
    df["lstm_anomaly"] = flags

    return df
