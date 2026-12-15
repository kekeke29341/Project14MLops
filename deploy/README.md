# デプロイ設計（AWS）

このディレクトリには、ローカルで検証したパイプラインを AWS の S3 / SageMaker に載せるときの定義を置いています。**このリポジトリのテストはローカル実装のみを実行しており、実際の AWS アカウントへの適用は行っていません。**

## 構成

| ファイル | 内容 |
|---|---|
| `terraform/main.tf` | S3 バケット（バージョニング、SSE-S3、パブリックアクセス拒否）、ECR リポジトリ、SageMaker 実行ロール |
| `sagemaker_pipeline.json` | Processing → Training → RegisterModel の 3 ステップからなる SageMaker Pipeline の仕様（`python -m mlops_pipeline sagemaker-spec` で生成） |

## S3 のキー配置

```
s3://<bucket>/
  raw/date=YYYY-MM-DD/hour=HH/device=<name>/part-NNNN.jsonl
  labels/labels.json
  features/train.csv, test.csv, *.schema.json
  models/<version>/model.json, metrics.json, manifest.json
```

- `raw/` は端末側のコレクタが書き込む想定の連番 JSONL です。レコードは `{"ts": ..., "device": ..., "value": ...}`
- `feature_job.py` が `raw/` と `labels/labels.json` を読み、デバイス間で時刻を揃えた 10 秒窓の統計量を `features/` に書きます
- `train_job.py` は `SM_CHANNEL_TRAIN` と `SM_MODEL_DIR` の SageMaker コンテナ契約に従い、`model.json` と `metrics.json` を出力します

## 手順（実環境で使う場合）

```bash
# 1. インフラ
cd deploy/terraform
terraform init
terraform plan -var="bucket_name=<unique-bucket>"
terraform apply -var="bucket_name=<unique-bucket>"

# 2. パイプライン仕様の生成（アカウント ID とリージョンを指定）
cd ../..
python -m mlops_pipeline sagemaker-spec \
  --bucket <unique-bucket> --region ap-northeast-1 --account-id <ACCOUNT_ID>

# 3. SageMaker SDK を使う場合は mlops_pipeline.sagemaker_spec.create_pipeline(spec)
#    で ProcessingStep を含む Pipeline オブジェクトを作成できます（sagemaker パッケージが必要）
```

コンテナイメージの URI はアカウント依存のため、仕様 JSON では `<ACCOUNT_ID>` のプレースホルダにしています。自前のイメージを使う場合は ECR リポジトリの URL に差し替えてください。
