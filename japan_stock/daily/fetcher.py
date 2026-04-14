import os
import pandas as pd
import jquantsapi as jq

LOOKBACK = 400


def fetch(symbol: str) -> tuple[pd.DataFrame, pd.Series]:
    api_key = os.environ.get("JQUANTS_API_KEY")
    if not api_key:
        raise EnvironmentError("JQUANTS_API_KEY environment variable is not set.")

    client = jq.ClientV2(api_key=api_key)

    df = client.get_eq_bars_daily(code=symbol)
    if df is None or df.empty:
        raise ValueError(f"No data returned for symbol: {symbol}")

    df = df.sort_values("Date").reset_index(drop=True)
    df = df.tail(LOOKBACK).reset_index(drop=True)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.rename(columns={
        "O": "open",
        "H": "high",
        "L": "low",
        "C": "close",
        "Vo": "volume",
        "Va": "amount",
    })

    timestamps = df["Date"].reset_index(drop=True)
    ohlcv = df[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)

    return ohlcv, timestamps
