# マルチデバイス・センサデータの収集・同期から学習・推論までの MLOps パイプライン

複数のセンサーが非同期に出す時系列データを収集してオブジェクトストレージに貯め、時刻を揃えて特徴量にし、学習・評価してモデルとマニフェストを公開するまでのパイプラインです。Python 3 と NumPy だけでローカルで最後まで動き、同じコードを Amazon S3 / SageMaker に載せるためのアダプタとコンテナ契約を備えています。

2023 年頃の MLOps 構成の見本（Airflow / Kubeflow / KFServing などのマニフェスト集）は `legacy/` に移しました。このパッケージ `mlops_pipeline/` は、その考え方を「ローカルで実行でき、テストが通る一つのパイプライン」に作り直したものです。

## パイプライン

```text
3 デバイス（温度 0.5Hz / 振動 4Hz / 電流 1Hz、時刻はずれて到着）
        │  sensors.simulate_streams + collect_to_store
        ▼
オブジェクトストレージ  raw/date=2026-01-01/hour=00/device=<name>/part-NNNN.jsonl
        │  sensors.load_readings + sync_windows（10 秒窓に集約）
        ▼
窓ごとの統計量（mean / std / min / max / count × 3 デバイス、欠測フラグ）
        │  時系列順に 70% / 30% で分割（ランダムシャッフルなし）
        ▼
特徴量の標準化（学習側だけで fit）→ ロジスティック回帰（クラス重み付き、NumPy 実装）
        │
        ▼
models/<version>/  model.json（前処理込み） / metrics.json / manifest.json（SHA-256）
```

- **収集**: デバイスごとに読み取りをバッチ化し、日付・時間・デバイスでパーティションした JSONL として保存します
- **同期**: 異なるサンプリング周期のデバイスを共通の 10 秒窓にまとめ、窓内の統計量を作ります。その窓に観測が無いデバイスは NaN のまま保持し、標準化時に学習側の平均で補完して欠測インジケータを足します
- **学習と評価**: 時系列の前後で分割し、前処理の統計も学習分割だけで計算します。AUROC、precision、recall、F1 を evaluator が返します
- **公開**: モデル・指標・マニフェストを保存し、マニフェストの SHA-256 で成果物の改変を検出できます（`verify_manifest`）

## 構成

```
mlops_pipeline/storage.py        ObjectStore 契約、LocalObjectStore、S3ObjectStore（boto3）
mlops_pipeline/sensors.py        デバイスシミュレーション、JSONL 収集、時刻窓の同期
mlops_pipeline/features.py       特徴量スキーマ、学習側だけで fit する標準化
mlops_pipeline/model.py          クラス重み付きロジスティック回帰（NumPy）
mlops_pipeline/metrics.py        AUROC などの二値分類指標
mlops_pipeline/io_utils.py       窓テーブルの CSV 入出力
mlops_pipeline/pipeline.py       ローカルの一気通貫実行（収集 → 同期 → 学習 → 公開）
mlops_pipeline/feature_job.py    SageMaker Processing 契約の特徴量ジョブ
mlops_pipeline/train_job.py      SageMaker Training 契約の学習ジョブ（SM_CHANNEL_TRAIN / SM_MODEL_DIR）
mlops_pipeline/sagemaker_spec.py 独自 JSON の Pipeline 仕様（dry-run）と ProcessingStep だけの SDK 生成
mlops_pipeline/__main__.py       CLI（demo / sagemaker-spec）
deploy/terraform/main.tf         S3、ECR、SageMaker 実行ロールの Terraform
deploy/sagemaker_pipeline.json   生成済みの独自 JSON Pipeline 仕様（例示アカウントのプレースホルダ入り）
deploy/README.md                 AWS に載せるときの構成と手順
tests/                           8 件のテスト（S3 はフェイククライアントで検証）
legacy/                          元のマニフェスト集（当時のまま）
```

## 使い方

```bash
pip install -r requirements.txt
python -m pytest -q
python -m mlops_pipeline demo --seed 0
python -m mlops_pipeline sagemaker-spec --bucket mlops-sensor-data --account-id 123456789012
```

`python -m mlops_pipeline demo` は合成センサー 3 台・30 分のデータでパイプラインを最後まで実行します。手元での実行結果の一例です。

```
collected 9900 readings in 50 raw objects
synced 180 windows (125 train / 55 held-out, time-ordered split)

held-out (time-ordered) metrics:
  accuracy  0.836
  precision 0.905
  recall    0.731
  f1        0.809
  auroc     0.919
manifest checksum ok: True
```

数値は合成データに対するもので、実データの性能ではありません。

## AWS への対応

| ローカル | AWS |
|---|---|
| `LocalObjectStore` | `S3ObjectStore`（boto3 の `put_object` / `get_object` / `list_objects_v2`。接続先バケットとプレフィクスを指定） |
| `python -m mlops_pipeline.feature_job --raw-dir ... --out-dir ... --labels-json ...`（直接スクリプト実行も可） | SageMaker Processing ジョブ（S3 の `raw/` と `labels/labels.json` を入力し `features/` へ出力。ラベル JSON が無い・読めない場合は例外） |
| `python -m mlops_pipeline.train_job`（`SM_CHANNEL_TRAIN` / `SM_MODEL_DIR`） | SageMaker Training ジョブ（ラベルなし・片方クラス欠落の CSV は拒否） |
| `python -m mlops_pipeline sagemaker-spec` | SageMaker Pipeline 相当の構成を表す独自 JSON（Processing → Training → RegisterModel）。SDK で実際に生成するのは ProcessingStep のみ |
| — | `deploy/terraform/main.tf`（S3、ECR、SageMaker ロール） |

S3 アダプタとコンテナ契約はユニットテストで検証していますが、**実際の AWS アカウントでは実行していません**。Terraform も `terraform validate` と `terraform apply` は未実施です。推論エンドポイントの作成コードは未実装です。SageMaker 向けの仕様は独自 JSON（dry-run）で、SDK で生成できるのは ProcessingStep までです。`deploy/sagemaker_pipeline.json` は例示アカウントのプレースホルダを含みます。

## テスト

`tests/test_mlops_pipeline.py`（9 件）は次を確認します。

- ローカルストアと S3 ストアの読み書き・一覧・存在確認（S3 はページネーションとプレフィクスを含む）
- デバイスの非同期ストリーム生成と決定性、パーティション付き JSONL の収集と再読み込み
- 10 秒窓での時刻同期、ラベル付け、欠測インジケータ
- 特徴量ジョブ → 学習ジョブのコンテナ契約（CSV と `model.json` / `metrics.json` の受け渡し）
- ローカルの一気通貫実行、マニフェストのチェックサム検証、改ざん検出
- SageMaker 仕様 JSON のステップ構成と出力、ラベル欠落時の例外、スクリプト直接実行

## 制限事項

- センサーは合成データです（実機のロボットやカメラのデータは含みません）。時刻同期は単一時計 + ジッタによるシミュレーションです
- モデルは小さなロジスティック回帰で、深層モデルや GPU 学習は含みません。シード 0〜7 で F1 は 0.62〜0.92 と振れることを確認しています
- AWS 上での実行、Terraform の validate/apply、SageMaker エンドポイントの作成は未検証です。推論エンドポイントは未実装です
- `deploy/sagemaker_pipeline.json` は独自 JSON の dry-run 仕様で、SDK で生成できるのは ProcessingStep のみです。Terraform の ECR リポジトリは自前イメージ用で既定仕様からは参照していません
- マニフェストの SHA-256 は偶発的な破損の検出用で、署名ではありません
- 旧 `legacy/` のマニフェストは当時のまま残しており、動作しません。`legacy/` には `admin` / `mlflow-password` などのダミー認証情報が含まれますが、実際の環境では使用しないでください
