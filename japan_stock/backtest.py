import argparse
import pandas as pd
import numpy as np
import fetcher
import predictor
import exporter
import os


def run_backtest(symbol: str, start: str, end: str) -> pd.DataFrame:
    print(f"Fetching data for {symbol} ...")
    df, x_timestamp = fetcher.fetch(symbol)
    print(f"Fetched {len(df)} bars. Range: {x_timestamp.iloc[0].date()} ~ {x_timestamp.iloc[-1].date()}")

    print("Loading model (once) ...")
    pred_instance = predictor.load_predictor()

    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    eval_dates = [
        ts for ts in x_timestamp
        if start_dt <= ts <= end_dt
    ]

    if not eval_dates:
        raise ValueError(f"No trading days found between {start} and {end} in the fetched data.")

    print(f"Evaluating {len(eval_dates)} trading days from {start} to {end} ...")

    records = []

    for eval_date in eval_dates:
        eval_idx = x_timestamp[x_timestamp == eval_date].index[0]

        if eval_idx == 0:
            continue

        hist_df = df.iloc[:eval_idx].reset_index(drop=True)
        hist_timestamps = x_timestamp.iloc[:eval_idx].reset_index(drop=True)

        if len(hist_df) < 10:
            continue

        try:
            pred_df = predictor.predict_with_predictor(hist_df, hist_timestamps, pred_instance)
        except Exception as e:
            print(f"  [WARN] {eval_date.date()} prediction failed: {e}")
            continue

        actual_row = df.iloc[eval_idx]

        pred_row = pred_df.iloc[0]
        record = {
            "date": eval_date.date(),
            "pred_open":    round(pred_row["open"],  2),
            "pred_high":    round(pred_row["high"],  2),
            "pred_low":     round(pred_row["low"],   2),
            "pred_close":   round(pred_row["close"], 2),
            "actual_open":  actual_row["open"],
            "actual_high":  actual_row["high"],
            "actual_low":   actual_row["low"],
            "actual_close": actual_row["close"],
        }
        record["close_error"]     = round(record["pred_close"] - record["actual_close"], 2)
        record["close_error_pct"] = round(record["close_error"] / record["actual_close"] * 100, 4)

        if eval_idx >= 1:
            prev_close = df.iloc[eval_idx - 1]["close"]
            actual_dir = record["actual_close"] - prev_close
            pred_dir   = record["pred_close"]   - prev_close
            record["direction_correct"] = (actual_dir * pred_dir) > 0
        else:
            record["direction_correct"] = None

        records.append(record)
        print(f"  {eval_date.date()}  pred={record['pred_close']:.1f}  actual={record['actual_close']:.1f}  err={record['close_error_pct']:+.2f}%")

    result_df = pd.DataFrame(records)
    return result_df


def print_summary(result_df: pd.DataFrame, symbol: str, start: str, end: str):
    if result_df.empty:
        print("No results to summarize.")
        return

    mae   = result_df["close_error"].abs().mean()
    mape  = result_df["close_error_pct"].abs().mean()
    dir_acc = result_df["direction_correct"].dropna().mean() * 100
    corr  = result_df["pred_close"].corr(result_df["actual_close"])

    print()
    print(f"=== Backtest: {symbol} ({start} ~ {end}) ===")
    print(f"評価日数       : {len(result_df)} 日")
    print(f"Close MAE      : {mae:.2f} 円")
    print(f"Close MAPE     : {mape:.2f} %")
    print(f"方向正解率     : {dir_acc:.1f} %")
    print(f"Close 相関係数 : {corr:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Backtest Kronos predictions against actual Japan stock prices")
    parser.add_argument("--symbol", type=str, required=True, help="Stock code (e.g. 7203)")
    parser.add_argument("--start",  type=str, required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",    type=str, required=True, help="End date YYYY-MM-DD")
    args = parser.parse_args()

    result_df = run_backtest(args.symbol, args.start, args.end)

    print_summary(result_df, args.symbol, args.start, args.end)

    os.makedirs(os.path.join(os.path.dirname(__file__), "outputs"), exist_ok=True)
    out_path = os.path.join(
        os.path.dirname(__file__), "outputs",
        f"backtest_{args.symbol}_{args.start.replace('-','')}_{args.end.replace('-','')}.csv"
    )
    result_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
