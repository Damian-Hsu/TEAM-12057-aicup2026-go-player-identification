# 資料前處理

取得官方資料、Release 資產與特徵庫，並把每盤棋登錄到特徵主索引。

| 檔案 | 內容 | 輸入 → 輸出 |
|---|---|---|
| `__init__.py` | 匯出 `download_training()`、`download_release_assets()`、`download_features()`、`prepare()`、`generate_rosters()` | — |
| `dataset.py` | 下載並整理官方 v1.1 訓練資料 | 官方下載 → `_training/` |
| `release_download.py` | 安裝原提交權重與官方測試資料，逐檔核對 SHA-256 | GitHub Release → `models/`、`dataset/testing/` |
| `feature_download.py` | 逐包下載、核對並解壓特徵庫 | Google Drive → `_features/` |
| `official.py` | 讀取官方測試檔，建立四池的題目、棋色、候選與模板軸 | `dataset/testing/` → 主索引中的池成員 |
| [`rosters/`](rosters/README.md) | 從原始棋譜與版本化輸入產生各訓練家族的有序名單 | `_training/`、`dataset/roster_inputs/` → `_features/recovery/rosters/` |
