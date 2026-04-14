import os
import datetime
from datetime import date, timedelta

import pandas as pd
import jquantsapi as jq

# 約2年分の営業日（1時間足で約2500本）
LOOKBACK_DAYS = 504


def fetch(symbol: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    J-Quants から1分足を取得し、1時間足にリサンプリングして返す。
    取引時間外（昼休み・時間外）は除外済み。

    Returns:
        ohlcv      : DataFrame [open, high, low, close, volume]（1時間足）
        timestamps : Series[Timestamp]（各バーの開始時刻）
    """
    api_key = os.environ.get("JQUANTS_API_KEY")
    if not api_key:
        raise EnvironmentError("JQUANTS_API_KEY environment variable is not set.")

    client = jq.ClientV2(api_key=api_key)

    end_date   = date.today()
    start_date = end_date - timedelta(days=int(LOOKBACK_DAYS * 365 / 250))

    # J-Quants 分足データは契約開始日以降のみ取得可能
    # 契約開始日より前を指定すると 400 エラーになるため、安全側に丸める
    SUBSCRIPTION_START = date(2024, 4, 14)
    if start_date < SUBSCRIPTION_START:
        start_date = SUBSCRIPTION_START

    df = client.get_eq_bars_minute(
        code=symbol,
        from_yyyymmdd=start_date.strftime("%Y%m%d"),
        to_yyyymmdd=end_date.strftime("%Y%m%d"),
    )
    if df is None or df.empty:
        raise ValueError(f"No intraday data returned for symbol: {symbol}")

    # カラム: Date, Time, Code, O, H, L, C, Vo, Va
    # Date + Time を結合して DatetimeIndex を作る
    df["DateTime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str)
    )
    df = df.set_index("DateTime").sort_index()

    df = df.rename(columns={
        "O":  "open",
        "H":  "high",
        "L":  "low",
        "C":  "close",
        "Vo": "volume",
    })

    df = _filter_trading_hours(df)
    df_hourly = _resample_hourly(df)

    timestamps = df_hourly.index.to_series().reset_index(drop=True)
    ohlcv = df_hourly[["open", "high", "low", "close", "volume"]].reset_index(drop=True)

    return ohlcv, timestamps


def _filter_trading_hours(df: pd.DataFrame) -> pd.DataFrame:
    """昼休み・時間外を除去する。"""
    t = df.index.time
    am_start = datetime.time(9, 0)
    am_end   = datetime.time(11, 30)
    pm_start = datetime.time(12, 30)
    pm_end   = datetime.time(15, 30)
    mask = ((t >= am_start) & (t < am_end)) | ((t >= pm_start) & (t <= pm_end))
    return df[mask]


def _resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """1分足 → 1時間足にリサンプリング。不完全な足は除去する。"""
    hourly = df.resample("1h", closed="left", label="left").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna(subset=["open", "close"])

    t = hourly.index.time
    am_start = datetime.time(9, 0)
    pm_end   = datetime.time(15, 0)
    mask = (t >= am_start) & (t <= pm_end)
    return hourly[mask]
