import argparse
import fetcher
import predictor
import exporter


def main():
    parser = argparse.ArgumentParser(description="Japan stock predictor using Kronos")
    parser.add_argument("--symbol", type=str, required=True, help="Stock code (e.g. 7203)")
    args = parser.parse_args()

    print(f"Fetching daily data for {args.symbol} ...")
    df, x_timestamp = fetcher.fetch(args.symbol)
    print(f"Fetched {len(df)} bars. Last date: {x_timestamp.iloc[-1].date()}")

    print("Running Kronos prediction ...")
    pred_df = predictor.predict(df, x_timestamp)

    exporter.export(pred_df, args.symbol)


if __name__ == "__main__":
    main()
