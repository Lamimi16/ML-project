





import pandas as pd
import numpy as np

# =========================================================
# CLEAN + AGRÉGATION JOURNALIÈRE PROPRE
# =========================================================
def clean_data(df):

    print("\n🔧 Filtrage + nettoyage SCB...")

    df["ds"] = pd.to_datetime(df["ds"])

    # 🚨 GARDER UNIQUEMENT 2021-2022
    df = df[(df["ds"].dt.year >= 2021) & (df["ds"].dt.year <= 2022)]

    df = df.sort_values("ds")

    # agrégation journalière
    df = df.groupby("ds", as_index=False).agg({
        "y": "sum",
        "pu": "mean"
    })

    print(f"📊 Dataset filtré (2021-2022) : {len(df)} lignes")

    return df

# =========================================================
# FEATURES TEMPORELLES
# =========================================================
def add_temporal_features(df):

    df = df.sort_values("ds").copy()

    # time
    df["month"] = df["ds"].dt.month
    df["year"] = df["ds"].dt.year
    df["dayofweek"] = df["ds"].dt.dayofweek

    # cyclic
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # 🔥 LAGS FORTS
    df["lag_1"] = df["y"].shift(1)
    df["lag_7"] = df["y"].shift(7)
    df["lag_30"] = df["y"].shift(30)

    # 🔥 MOVING AVERAGES
    df["ma_7"] = df["y"].rolling(7).mean()
    df["ma_30"] = df["y"].rolling(30).mean()
    
    # 🔥 LAGS LONG TERME (très important)
    df["lag_14"] = df["y"].shift(14)
    df["lag_365"] = df["y"].shift(365)

  
     
    # trend simple
    df["trend"] = np.arange(len(df))

    # clean
    df = df.dropna()

    return df


# =========================================================
# FEATURES
# =========================================================
def prepare_features_dict():

    return {
        "regression": [
            "month_sin",
            "month_cos",
            "year",
            "quarter",
            "y_last_month",
            "y_last_2",
            "rolling_mean_3",
            "pu_last_month"
        ]
    }