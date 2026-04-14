# Japan Stock Predictor

Kronosモデルを使って日本株の翌営業日のOHLCVを予測するスクリプト。

## セットアップ

```bash
# リポジトリルートから実行
cd japan_stock

# venv を作成・有効化
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 依存ライブラリをインストール（親ディレクトリの requirements.txt を含む）
pip install -r requirements.txt
```

## 環境変数

| 変数名 | 説明 |
|--------|------|
| `JQUANTS_API_KEY` | J-Quants APIキー（ダッシュボードから取得） |

```bash
export JQUANTS_API_KEY=your_api_key
```

## 実行

```bash
# venv を有効化してから実行
source .venv/bin/activate

python main.py --symbol 7203   # トヨタ
python main.py --symbol 6758   # ソニー
python main.py --symbol 9984   # ソフトバンクG
```

## 出力

予測結果は `outputs/pred_{symbol}_{YYYYMMDD_HHMMSS}.csv` に保存される。

```
--- Prediction for 7203 ---
Date  : 2026-04-15
Open  : 2450.00
High  : 2480.00
Low   : 2430.00
Close : 2460.00

Saved : outputs/pred_7203_20260414_120000.csv
```

## ディレクトリ構成

```
japan_stock/
├── main.py          # エントリーポイント（--symbol で銘柄コードを指定）
├── fetcher.py       # J-Quants APIからデータ取得
├── predictor.py     # Kronosモデルのラップ・予測実行
├── exporter.py      # CSV出力・コンソール表示
├── requirements.txt # 依存ライブラリ（親の requirements.txt を継承）
└── outputs/         # 予測結果CSVの保存先（.gitignore 済み）
```

## 注意事項

- J-Quants Lightプラン（¥1,650/月）が必要
- Kronosモデルは初回実行時にHugging Faceから自動ダウンロード（数百MB）
- 祝日は考慮しないため、祝日前日の実行では翌営業日がずれる場合がある
