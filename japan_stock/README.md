# Japan Stock Predictor

Kronosモデルを使って日本株を予測するスクリプト群。

## ディレクトリ構成

```
japan_stock/
├── daily/           # 日足 → 翌営業日OHLC予測
│   ├── fetcher.py
│   ├── predictor.py
│   ├── backtest.py
│   ├── main.py
│   ├── exporter.py
│   └── outputs/
├── minutely/        # 1時間足 → 次の1時間足OHLC予測
│   ├── fetcher.py
│   ├── predictor.py
│   ├── backtest.py
│   ├── main.py
│   └── outputs/
├── docs/
│   └── backtest_evaluation_criteria.md
└── .venv/           # 共通仮想環境
```

## セットアップ

```bash
cd japan_stock
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r daily/requirements.txt
```

## 環境変数

| 変数名 | 説明 |
|--------|------|
| `JQUANTS_API_KEY` | J-Quants APIキー |

```bash
export JQUANTS_API_KEY=your_api_key
```

## 実行

### 日足（翌営業日予測）

```bash
source .venv/bin/activate
cd daily
python main.py --symbol 7203
```

### 1時間足（次の1時間足予測）

```bash
source .venv/bin/activate
cd minutely
python main.py --symbol 7203
```

### バックテスト（日足）

```bash
cd daily
python backtest.py --symbol 7203 --start 2025-01-01 --end 2026-01-01
```

### バックテスト（1時間足）

```bash
cd minutely
python backtest.py --symbol 7203 --start 2025-01-01 --end 2026-01-01
```

## 注意事項

- 1時間足はJ-Quants Light+Adon契約（分足APIアクセス）が必要
- 日足はJ-Quants Lightプラン（¥1,650/月）で利用可能
- Kronosモデルは初回実行時にHugging Faceから自動ダウンロード（数百MB）
- 1時間足バックテストは取引時間内のバーのみ評価（昼休み・セッション最終バー除外）
