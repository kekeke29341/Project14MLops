# 元の構成例（2023 年頃）

このリポジトリの元の内容です。学習・パイプライン・配信・監視のマニフェストをディレクトリで分けた見本でしたが、単体では動かず、ファイル間の import の不一致（`model_architecture` など）もありました。履歴として残しています。保守していません。

- `models/` — PyTorch の学習・推論スクリプトの見本
- `pipelines/` — Airflow DAG、Kubeflow Pipelines、MLflow、Terraform、Helm の見本
- `serving/` — KFServing / Istio のマニフェスト
- `monitoring/` — Prometheus / Grafana の設定例

現在の実装は親ディレクトリの `mlops_pipeline/` と `deploy/` にあります。

注意: `legacy/` の YAML / Terraform 見本には `admin` や `mlflow-password` などのダミーの認証情報が含まれます。当時の見本をそのまま残したもので、実際の環境では使用しないでください。
