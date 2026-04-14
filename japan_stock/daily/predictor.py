import sys
import pandas as pd

sys.path.append("../..")
from model import Kronos, KronosTokenizer, KronosPredictor

# Kronos-mini  : 4.1M params,  context=2048, tokenizer=Kronos-Tokenizer-2k  (軽量・高速)
# TOKENIZER_PRETRAINED = "NeoQuasar/Kronos-Tokenizer-2k"
# MODEL_PRETRAINED = "NeoQuasar/Kronos-mini"
# MAX_CONTEXT = 2048

# Kronos-small : 24.7M params, context=512,  tokenizer=Kronos-Tokenizer-base (バランス型)
# TOKENIZER_PRETRAINED = "NeoQuasar/Kronos-Tokenizer-base"
# MODEL_PRETRAINED = "NeoQuasar/Kronos-small"
# MAX_CONTEXT = 512

# Kronos-base  : 102.3M params, context=512, tokenizer=Kronos-Tokenizer-base (高精度)
TOKENIZER_PRETRAINED = "NeoQuasar/Kronos-Tokenizer-base"
MODEL_PRETRAINED = "NeoQuasar/Kronos-base"
MAX_CONTEXT = 512


def load_predictor() -> KronosPredictor:
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_PRETRAINED)
    model = Kronos.from_pretrained(MODEL_PRETRAINED)
    return KronosPredictor(model, tokenizer, max_context=MAX_CONTEXT)


def predict_with_predictor(df: pd.DataFrame, x_timestamp: pd.Series, predictor_instance: KronosPredictor) -> pd.DataFrame:
    last_date = x_timestamp.iloc[-1]
    next_date = pd.bdate_range(start=last_date, periods=2)[1]
    y_timestamp = pd.Series([next_date])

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
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_PRETRAINED)
    model = Kronos.from_pretrained(MODEL_PRETRAINED)
    predictor = KronosPredictor(model, tokenizer, max_context=MAX_CONTEXT)

    last_date = x_timestamp.iloc[-1]
    next_date = pd.bdate_range(start=last_date, periods=2)[1]
    y_timestamp = pd.Series([next_date])

    pred_df = predictor.predict(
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
