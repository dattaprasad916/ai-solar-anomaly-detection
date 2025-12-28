import pandas as pd

def load_solar_data(path):
    df = pd.read_csv(path)

    df["DATE_TIME"] = pd.to_datetime(
        df["DATE_TIME"],
        dayfirst=True,
        errors="coerce"
    )

    df = df.sort_values("DATE_TIME").reset_index(drop=True)

    return df
