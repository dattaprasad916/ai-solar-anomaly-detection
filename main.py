from src.load_data import load_solar_data
from src.preprocess import preprocess_data
from src.anomaly_model import train_anomaly_models, detect_anomalies
from src.autoencoder import train_autoencoder, detect_autoencoder_anomalies
from src.lstm_autoencoder import train_lstm_autoencoder, detect_lstm_anomalies
from src.visualize import plot_anomalies

DATA_PATH = r"C:\Users\acer\Desktop\solar.csv"

def main():
    # Load data
    df = load_solar_data(DATA_PATH)

    # Preprocess
    X_scaled, df_clean = preprocess_data(df)

    # Ensemble ML
    iso_model, lof_preds = train_anomaly_models(X_scaled)
    df_ml = detect_anomalies(iso_model, lof_preds, X_scaled, df_clean)

    # Dense Autoencoder
    ae_model = train_autoencoder(X_scaled)
    df_ai = detect_autoencoder_anomalies(ae_model, X_scaled, df_ml)

    # LSTM Autoencoder
    lstm_model, X_seq = train_lstm_autoencoder(X_scaled)
    df_lstm = detect_lstm_anomalies(lstm_model, X_seq, df_ai)

    # Ultimate anomaly (raw)
    df_lstm["ULTIMATE_AI_ANOMALY"] = (
        (df_lstm["final_anomaly"] == 1) |
        (df_lstm["ae_anomaly"] == 1) |
        (df_lstm["lstm_anomaly"] == 1)
    ).astype(int)

    # ─────────────────────────────
    # Persistence logic
    # ─────────────────────────────
    WINDOW = 5
    MIN_HITS = 3

    df_lstm["PERSISTENT_ANOMALY"] = (
        df_lstm["ULTIMATE_AI_ANOMALY"]
        .rolling(WINDOW)
        .sum()
        .fillna(0)
        >= MIN_HITS
    ).astype(int)

    # Print results
    print("Isolation Forest:", df_lstm["iso_anomaly"].sum())
    print("LOF:", df_lstm["lof_anomaly"].sum())
    print("Ensemble ML:", df_lstm["final_anomaly"].sum())
    print("Autoencoder:", df_lstm["ae_anomaly"].sum())
    print("LSTM anomalies:", df_lstm["lstm_anomaly"].sum())
    print("ULTIMATE AI (raw):", df_lstm["ULTIMATE_AI_ANOMALY"].sum())
    print("PERSISTENT anomalies:", df_lstm["PERSISTENT_ANOMALY"].sum())

    # Plot
    plot_anomalies(df_lstm)

if __name__ == "__main__":
    main()
