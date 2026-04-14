import argparse
import fetcher
import predictor


def main():
    parser = argparse.ArgumentParser(
        description="Japan stock 1-hour predictor using Kronos"
    )
    parser.add_argument("--symbol", type=str, required=True, help="Stock code (e.g. 7203)")
    parser.add_argument("--network", action="store_true", help="Fetch missing dates from API and update cache")
    args = parser.parse_args()

    print(f"Fetching 1-hour bars for {args.symbol} ...")
    df, x_timestamp = fetcher.fetch(args.symbol, network=args.network)
    print(f"Fetched {len(df)} bars. Last bar: {x_timestamp.iloc[-1]}")

    print("Running Kronos prediction ...")
    pred_df = predictor.predict(df, x_timestamp)

    pred_ts  = pred_df.index[0] if hasattr(pred_df.index[0], "hour") else pred_df.index[0]
    row      = pred_df.iloc[0]

    print(f"\n--- Prediction for {args.symbol} ---")
    print(f"Target bar : {pred_ts}")
    print(f"Open       : {row['open']:.2f}")
    print(f"High       : {row['high']:.2f}")
    print(f"Low        : {row['low']:.2f}")
    print(f"Close      : {row['close']:.2f}")


if __name__ == "__main__":
    main()
