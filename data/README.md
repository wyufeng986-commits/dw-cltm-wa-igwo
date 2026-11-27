# data/

- `download_datasets.py` 从 Netzschleuder / SNAP 拉取原始边表。
- `build_multiplex.py` 生成 `processed/*.npz`（CSR 分层、列归一化、层权）。
- `raw/` 原始下载，勿手改。
- `processed/manifest.json` 是构建后的规模与基尼摘要。
