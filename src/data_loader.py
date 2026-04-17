import pandas as pd
import yfinance as yf
from .config import TICKERS, START_DATE

def download_data():

    frames = []

    for ticker in TICKERS:
        print(f"Downloading {ticker}...")

        df = yf.download(
            ticker,
            start=START_DATE,
            auto_adjust=True,
            progress=False
        )

        df = df.reset_index()

        # flatten columns if needed
        df.columns = [str(col[0]) if isinstance(col, tuple) else str(col) for col in df.columns]

        df["ticker"] = ticker

        frames.append(df)

    final = pd.concat(frames, ignore_index=True)

    return final