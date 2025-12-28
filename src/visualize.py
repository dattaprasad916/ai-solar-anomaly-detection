def plot_anomalies(df):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 6))

    normal = df[df["PERSISTENT_ANOMALY"] == 0]
    anomaly = df[df["PERSISTENT_ANOMALY"] == 1]

    plt.plot(normal["DATE_TIME"], normal["AC_POWER"], ".", markersize=2)
    plt.plot(anomaly["DATE_TIME"], anomaly["AC_POWER"], "r.", markersize=6)

    plt.title("Persistent AI-Based Solar Power Anomalies")
    plt.xlabel("Time")
    plt.ylabel("AC Power")
    plt.tight_layout()
    plt.show()
