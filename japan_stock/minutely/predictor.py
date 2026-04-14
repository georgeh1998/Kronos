import sys
import pandas as pd

sys.path.append("../..")
from model import Kronos, KronosTokenizer, KronosPredictor

# コンテキスト500本（1時間足）
CONTEXT_BARS = 500

TOKENIZER_PRETRAINED = "NeoQuasar/Kronos-Tokenizer-base"
MODEL_PRETRAINED      = "NeoQuasar/Kronos-base"
MAX_CONTEXT           = 512

TOKENIZER_FINETUNED = "/Users/george/Documents/Kronos/Kronos/finetune_csv/finetuned/7203-minutely/tokenizer/best_model"
MODEL_FINETUNED     = "/Users/george/Documents/Kronos/Kronos/finetune_csv/finetuned/7203-minutely/basemodel/best_model"


def load_predictor(finetuned: bool = False) -> KronosPredictor:
    tokenizer_path = TOKENIZER_FINETUNED if finetuned else TOKENIZER_PRETRAINED
    model_path     = MODEL_FINETUNED     if finetuned else MODEL_PRETRAINED
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_path)
    model     = Kronos.from_pretrained(model_path)
    return KronosPredictor(model, tokenizer, max_context=MAX_CONTEXT)


def predict_with_predictor(
    df: pd.DataFrame,
    x_timestamp: pd.Series,
    predictor_instance: KronosPredictor,
) -> pd.DataFrame:
    """
    直近 CONTEXT_BARS 本の1時間足を使って次の1時間足を予測する。

    Returns:
        pred_df: 予測結果 DataFrame（open, high, low, close, volume）
    """
    # コンテキストを最大 CONTEXT_BARS 本に制限
    if len(df) > CONTEXT_BARS:
        df          = df.iloc[-CONTEXT_BARS:].reset_index(drop=True)
        x_timestamp = x_timestamp.iloc[-CONTEXT_BARS:].reset_index(drop=True)

    last_ts  = x_timestamp.iloc[-1]
    next_ts  = _next_trading_hour(last_ts)
    y_timestamp = pd.Series([next_ts])

    pred_df = predictor_instance.predict(
        df=df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=1,
        T=1.0,
        top_p=0.9,
        sample_count=1,
        verbose=False,
    )

    return pred_df


def predict(df: pd.DataFrame, x_timestamp: pd.Series) -> pd.DataFrame:
    """モデルをロードして次の1時間足を予測する（単発実行用）。"""
    tokenizer  = KronosTokenizer.from_pretrained(TOKENIZER_PRETRAINED)
    model      = Kronos.from_pretrained(MODEL_PRETRAINED)
    pred       = KronosPredictor(model, tokenizer, max_context=MAX_CONTEXT)

    if len(df) > CONTEXT_BARS:
        df          = df.iloc[-CONTEXT_BARS:].reset_index(drop=True)
        x_timestamp = x_timestamp.iloc[-CONTEXT_BARS:].reset_index(drop=True)

    last_ts     = x_timestamp.iloc[-1]
    next_ts     = _next_trading_hour(last_ts)
    y_timestamp = pd.Series([next_ts])

    pred_df = pred.predict(
        df=df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=1,
        T=1.0,
        top_p=0.9,
        sample_count=5,
        verbose=True,
    )

    return pred_df


def _next_trading_hour(ts: pd.Timestamp) -> pd.Timestamp:
    """
    直前バーの開始時刻から次の有効な1時間足開始時刻を返す。

    取引時間のバー開始時刻:
        前場: 9:00, 10:00, 11:00
        後場: 12:00（12:30〜13:30 → 12:00ラベル）, 13:00, 14:00, 15:00
    ※ resample("1h", label="left") でラベルが付く時刻に合わせる
    """
    import datetime

    # 同日の次の時刻への遷移テーブル
    NEXT_HOUR: dict[datetime.time, datetime.time | None] = {
        datetime.time( 9, 0): datetime.time(10, 0),
        datetime.time(10, 0): datetime.time(11, 0),
        datetime.time(11, 0): datetime.time(12, 0),  # 12:00ラベル = 12:30〜13:30
        datetime.time(12, 0): datetime.time(13, 0),
        datetime.time(13, 0): datetime.time(14, 0),
        datetime.time(14, 0): datetime.time(15, 0),
        datetime.time(15, 0): None,                  # 最終バー → 翌営業日9:00へ
    }

    current_time = ts.time().replace(second=0, microsecond=0)
    # 念のため分を丸める（リサンプル後は整時のはず）
    current_time = datetime.time(current_time.hour, 0)

    next_time = NEXT_HOUR.get(current_time)

    if next_time is not None:
        return ts.replace(hour=next_time.hour, minute=0, second=0, microsecond=0)
    else:
        # 翌営業日の9:00
        next_day = ts.normalize() + pd.offsets.BDay(1)
        return next_day.replace(hour=9, minute=0, second=0, microsecond=0)
