import os
import datetime
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import jquantsapi as jq

# キャッシュディレクトリ（japan_stock/cache/minutely/<symbol>/YYYY-MM-DD.parquet）
CACHE_DIR = Path(__file__).parent.parent / "cache" / "minutely"


def fetch(symbol: str, network: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """
    1分足を取得し、1時間足にリサンプリングして返す。
    network=False: CSVキャッシュのみ使用（デフォルト）
    network=True : CSVがない日をAPIから取得してキャッシュに保存

    Returns:
        ohlcv      : DataFrame [open, high, low, close, volume]（1時間足）
        timestamps : Series[Timestamp]（各バーの開始時刻）
    """
    end_date   = date.today()
    start_date = end_date - timedelta(days=365 * 2) + timedelta(days=1)

    symbol_cache_dir = CACHE_DIR / symbol
    symbol_cache_dir.mkdir(parents=True, exist_ok=True)

    if network:
        _fetch_and_cache(symbol, symbol_cache_dir, start_date, end_date)

    # キャッシュから全件読み込み
    df_minute = _load_cache(symbol_cache_dir, start_date, end_date)
    if df_minute is None or df_minute.empty:
        raise ValueError(f"No intraday data available for symbol: {symbol}")

    df_minute = _filter_trading_hours(df_minute)
    df_hourly = _resample_hourly(df_minute)

    timestamps = df_hourly.index.to_series().reset_index(drop=True)
    ohlcv = df_hourly[["open", "high", "low", "close", "volume"]].reset_index(drop=True)

    return ohlcv, timestamps



def _fetch_and_cache(symbol: str, cache_dir: Path, start_date: date, end_date: date) -> None:
    """CSVがない日をAPIから取得してキャッシュに保存する。"""
    api_key = os.environ.get("JQUANTS_API_KEY")
    if not api_key:
        raise EnvironmentError("JQUANTS_API_KEY environment variable is not set.")

    existing = {
        datetime.datetime.strptime(p.stem, "%Y-%m-%d").date()
        for p in cache_dir.glob("*.csv")
    }

    missing = [d for d in _daterange(start_date, end_date) if d not in existing]
    if not missing:
        print("[cache] all dates cached, skipping API.")
        return

    # 連続する日付をまとめて1リクエストに
    ranges = []
    range_start = prev = missing[0]
    for d in missing[1:]:
        if (d - prev).days > 1:
            ranges.append((range_start, prev))
            range_start = d
        prev = d
    ranges.append((range_start, prev))

    client = jq.ClientV2(api_key=api_key)
    for from_date, to_date in ranges:
        print(f"[network] fetching {symbol} {from_date} - {to_date} ...")
        raw = client.get_eq_bars_minute(
            code=symbol,
            from_yyyymmdd=from_date.strftime("%Y%m%d"),
            to_yyyymmdd=to_date.strftime("%Y%m%d"),
        )
        if raw is None or raw.empty:
            continue
        raw["DateTime"] = pd.to_datetime(raw["Date"].astype(str) + " " + raw["Time"].astype(str))
        raw = raw.set_index("DateTime").sort_index()
        raw = raw.rename(columns={"O": "open", "H": "high", "L": "low", "C": "close", "Vo": "volume"})
        for day, group in raw.groupby(raw.index.date):
            path = cache_dir / f"{day}.csv"
            if not path.exists():
                group[["open", "high", "low", "close", "volume"]].to_csv(path)


def _daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _load_cache(cache_dir: Path, start_date: date, end_date: date) -> pd.DataFrame | None:
    """指定期間のCSVを読み込んで結合する。"""
    parts = []
    for path in sorted(cache_dir.glob("*.csv")):
        d = datetime.datetime.strptime(path.stem, "%Y-%m-%d").date()
        if start_date <= d <= end_date:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if not df.empty:
                parts.append(df)
    if not parts:
        return None
    return pd.concat(parts).sort_index()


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
