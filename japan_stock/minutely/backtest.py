"""
分足バックテスト: 直近2年の1時間足データを使い、
各バーを「実際にはそのバーを知らない状態」でロールフォワード予測する。

評価対象: 取引時間内のバーのみ（セッション跨ぎは除外）
予測対象: 次の1時間足の OHLC
"""

import argparse
import os
import datetime

import pandas as pd
import numpy as np

import fetcher
import predictor


# セッション内で「次のバーが存在する」ことが保証できる最終バー開始時刻
# 15:00始まりのバーの次は翌日 → セッション跨ぎなのでスキップ
_SKIP_LAST_BAR_HOUR = 15


def _is_session_boundary(ts: pd.Timestamp) -> bool:
    """このバーの「次」がセッション跨ぎになる場合 True を返す。"""
    h = ts.hour
    # 11:00始まりのバー → 次は12:00ラベル（12:30〜13:30）で昼休み跨ぎ
    # 15:00始まりのバー → 次は翌日
    return h in (_SKIP_LAST_BAR_HOUR, 11)


def run_backtest(symbol: str, start: str, end: str, network: bool = False) -> pd.DataFrame:
    print(f"Fetching 1-hour bars for {symbol} ...")
    df, x_timestamp = fetcher.fetch(symbol, network=network)
    print(
        f"Fetched {len(df)} hourly bars. "
        f"Range: {x_timestamp.iloc[0]} ~ {x_timestamp.iloc[-1]}"
    )

    print("Loading model (once) ...")
    pred_instance = predictor.load_predictor()

    start_dt = pd.Timestamp(start)
    end_dt   = pd.Timestamp(end)

    # 評価対象バー: 指定期間内かつセッション跨ぎでないもの
    eval_indices = [
        i for i, ts in enumerate(x_timestamp)
        if start_dt <= ts <= end_dt and not _is_session_boundary(ts)
    ]

    if not eval_indices:
        raise ValueError(f"No valid bars found between {start} and {end}.")

    print(
        f"Evaluating {len(eval_indices)} hourly bars "
        f"(session boundaries excluded) ..."
    )

    records = []

    for eval_idx in eval_indices:
        # eval_idx のバーを「知らない状態」で予測するため、
        # 入力は eval_idx より前のバー
        if eval_idx == 0:
            continue

        hist_df         = df.iloc[:eval_idx].reset_index(drop=True)
        hist_timestamps = x_timestamp.iloc[:eval_idx].reset_index(drop=True)

        if len(hist_df) < 10:
            continue

        ts = x_timestamp.iloc[eval_idx]

        try:
            pred_df = predictor.predict_with_predictor(
                hist_df, hist_timestamps, pred_instance
            )
        except Exception as e:
            print(f"  [WARN] {ts} prediction failed: {e}")
            continue

        actual_row = df.iloc[eval_idx]
        pred_row   = pred_df.iloc[0]

        record = {
            "datetime":     ts,
            "pred_open":    round(float(pred_row["open"]),  2),
            "pred_high":    round(float(pred_row["high"]),  2),
            "pred_low":     round(float(pred_row["low"]),   2),
            "pred_close":   round(float(pred_row["close"]), 2),
            "actual_open":  float(actual_row["open"]),
            "actual_high":  float(actual_row["high"]),
            "actual_low":   float(actual_row["low"]),
            "actual_close": float(actual_row["close"]),
        }

        record["close_error"]     = round(record["pred_close"] - record["actual_close"], 2)
        record["close_error_pct"] = round(
            record["close_error"] / record["actual_close"] * 100, 4
        )

        # 方向正解: 直前バーのcloseからの変化方向が一致するか
        prev_close          = float(df.iloc[eval_idx - 1]["close"])
        actual_dir          = record["actual_close"] - prev_close
        pred_dir            = record["pred_close"]   - prev_close
        record["direction_correct"] = bool((actual_dir * pred_dir) > 0)

        records.append(record)
        print(
            f"  {ts}  "
            f"pred={record['pred_close']:.1f}  "
            f"actual={record['actual_close']:.1f}  "
            f"err={record['close_error_pct']:+.2f}%  "
            f"dir={'OK' if record['direction_correct'] else 'NG'}"
        )

    return pd.DataFrame(records)


def print_summary(result_df: pd.DataFrame, symbol: str, start: str, end: str):
    if result_df.empty:
        print("No results to summarize.")
        return

    mae     = result_df["close_error"].abs().mean()
    mape    = result_df["close_error_pct"].abs().mean()
    dir_acc = result_df["direction_correct"].mean() * 100
    corr    = result_df["pred_close"].corr(result_df["actual_close"])

    print()
    print(f"=== Backtest (1h): {symbol} ({start} ~ {end}) ===")
    print(f"評価バー数     : {len(result_df)} 本")
    print(f"Close MAE      : {mae:.2f} 円")
    print(f"Close MAPE     : {mape:.2f} %")
    print(f"方向正解率     : {dir_acc:.1f} %")
    print(f"Close 相関係数 : {corr:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Backtest Kronos 1-hour predictions for Japan stocks"
    )
    parser.add_argument("--symbol", type=str, required=True, help="Stock code (e.g. 7203)")
    parser.add_argument("--start",   type=str, required=True, help="Start datetime YYYY-MM-DD or YYYY-MM-DD HH:MM")
    parser.add_argument("--end",     type=str, required=True, help="End datetime YYYY-MM-DD or YYYY-MM-DD HH:MM")
    parser.add_argument("--network", action="store_true", help="Fetch missing dates from API and update cache")
    args = parser.parse_args()

    result_df = run_backtest(args.symbol, args.start, args.end, network=args.network)

    print_summary(result_df, args.symbol, args.start, args.end)

    os.makedirs(os.path.join(os.path.dirname(__file__), "outputs"), exist_ok=True)
    out_path = os.path.join(
        os.path.dirname(__file__), "outputs",
        f"backtest_1h_{args.symbol}_{args.start.replace('-','').replace(' ','_').replace(':','')}_{args.end.replace('-','').replace(' ','_').replace(':','')}.csv",
    )
    result_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
