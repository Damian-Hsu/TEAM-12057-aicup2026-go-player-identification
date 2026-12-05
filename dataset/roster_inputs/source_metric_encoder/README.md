# 抽樣著手均值編碼的來源名單

| 檔案 | 內容 |
|---|---|
| `source_rows.parquet` | 1,733 位來源棋手、60,207 盤的來源名單，抽樣種子 20261121 |
| `provenance.json` | 名單來源、SHA-256 與產生程式 |

抽樣著手均值編碼用這份名單，從主特徵庫對齊每盤一列的 FP32 768 維向量；名單產生程式為 [`tools/preprocessing/rosters/metric_source_selection.py`](../../../tools/preprocessing/rosters/metric_source_selection.py)，訓練設定見 [`models/training/source_mean_encoder.json`](../../../models/training/source_mean_encoder.json)。
