import pandas as pd
import numpy as np

def create_features(df):

    df = df.sort_values(["ticker", "Date"])

    # Daily return
    df["return_1d"] = df.groupby("ticker")["Close"].pct_change(fill_method=None)

    # Moving averages
    df["ma_5"] = df.groupby("ticker")["Close"].transform(
        lambda x: x.rolling(5).mean()
    )

    df["ma_10"] = df.groupby("ticker")["Close"].transform(
        lambda x: x.rolling(10).mean()
    )

    df["ma_20"] = df.groupby("ticker")["Close"].transform(
        lambda x: x.rolling(20).mean()
    )

    # Volatility
    df["vol_20"] = df.groupby("ticker")["return_1d"].transform(
        lambda x: x.rolling(20).std()
    )

    # Momentum
    df["momentum_20"] = df["Close"] / df["ma_20"] - 1

    # Volume trend
    df["volume_ma_10"] = df.groupby("ticker")["Volume"].transform(
        lambda x: x.rolling(10).mean()
    )

    df["volume_ratio"] = df["Volume"] / df["volume_ma_10"]

    # RSI proxy
    gain = df["return_1d"].clip(lower=0)
    loss = -df["return_1d"].clip(upper=0)

    avg_gain = gain.groupby(df["ticker"]).transform(
        lambda x: x.rolling(14).mean()
    )

    avg_loss = loss.groupby(df["ticker"]).transform(
        lambda x: x.rolling(14).mean()
    )

    rs = avg_gain / (avg_loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    # Target: future 5-day return
    df["target"] = (
        df.groupby("ticker")["Close"].shift(-5) /
        df["Close"] - 1
    )

    # Time index
    df["time_idx"] = df.groupby("ticker").cumcount()

    df = df.dropna()

    return df