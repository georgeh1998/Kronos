import os
from datetime import datetime
import pandas as pd

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def export(pred_df: pd.DataFrame, symbol: str) -> str:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"pred_{symbol}_{timestamp}.csv"
    filepath = os.path.join(OUTPUTS_DIR, filename)

    pred_df.to_csv(filepath)

    pred_date = pred_df.index[0]
    row = pred_df.iloc[0]
    print(f"\n--- Prediction for {symbol} ---")
    print(f"Date  : {pred_date.date() if hasattr(pred_date, 'date') else pred_date}")
    print(f"Open  : {row['open']:.2f}")
    print(f"High  : {row['high']:.2f}")
    print(f"Low   : {row['low']:.2f}")
    print(f"Close : {row['close']:.2f}")
    print(f"\nSaved : {filepath}")

    return filepath
