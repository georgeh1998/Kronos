import os
import glob
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(__file__), "../cache/minutely/7203")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "7203_minutely_train.csv")
TEST_CUTOFF = "2026-01-01"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(CACHE_DIR, "*.csv")))
    print(f"Found {len(csv_files)} CSV files")

    dfs = []
    skipped = 0
    for path in csv_files:
        filename = os.path.basename(path)
        date_str = filename.replace(".csv", "")
        if date_str >= TEST_CUTOFF:
            skipped += 1
            continue

        df = pd.read_csv(path)
        df = df.rename(columns={"DateTime": "timestamps"})
        df["amount"] = 0
        df = df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]
        dfs.append(df)

    print(f"Skipped {skipped} files (test data: {TEST_CUTOFF} and later)")

    combined = pd.concat(dfs, ignore_index=True)
    combined["timestamps"] = pd.to_datetime(combined["timestamps"])
    combined = combined.sort_values("timestamps").reset_index(drop=True)

    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"Output: {OUTPUT_PATH}")
    print(f"Total rows: {len(combined)}")
    print(f"Period: {combined['timestamps'].min()} ~ {combined['timestamps'].max()}")


if __name__ == "__main__":
    main()
