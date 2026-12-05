# 集成設定

新、舊題型集成與排名的設定，以及兩份下載清冊。

| 檔案 | 內容 | 讀取者 |
|---|---|---|
| `statistical.json` | 19 路統計集成係數 `weights`、14 路短名單係數 `shortlist_weights` 與統計參數 | [`tools/modeling/statistical_ensemble.py`](../../tools/modeling/statistical_ensemble.py) |
| `foundation_root.json` | 按 Q（1、2、3、5）組合有序基礎的分支與權重 | [`tools/modeling/foundation.py`](../../tools/modeling/foundation.py) |
| `foundation_preanchor_operations.json`、`foundation_preanchor_heads.json` | 前段 23 項更新及其讀出頭 | `tools/modeling/foundation.py`、`foundation_heads.py` |
| `foundation_capacity_operations.json`、`foundation_capacity_heads.json` | 容量相關 9 項更新及其讀出頭 | 同上 |
| `foundation_later_operations.json` | 後段 7 項更新 | 同上 |
| `final.json` | 32 項有序修正的執行序、Q、係數與規則 `rules` | [`tools/modeling/ensemble.py`](../../tools/modeling/ensemble.py) |
| `pool_policies.json` | Public2、Private2 的池別設定 | `tools/inference/` |
| `producer_intakes.json` | 32 項修正中各產生函式讀取的設定段 | [`tools/modeling/selected_producers.py`](../../tools/modeling/selected_producers.py) |
| `producer_modules.json`、`producer_sources.json` | 各產生函式對應的數學模組與原始碼 SHA-256 | `tools/modeling/selected_producers.py` |
| `refinement_signals.json` | 有序修正讀取的訊號清單 | `tools/modeling/ordered_refinement.py` |
| `delivery_features.json` | 32 項修正各自讀取的特徵 `selected_features`，以及特徵包涵蓋範圍 | [`tools/inference/selected.py`](../../tools/inference/selected.py)、`tools/preprocessing/feature_download.py` |
| `feature_archives.json` | Google Drive 十個特徵檔的檔名、位元組數、SHA-256 與內含目錄 | [`tools/preprocessing/feature_download.py`](../../tools/preprocessing/feature_download.py) |
| `release_assets.json` | GitHub Release 兩個 zip 的網址、SHA-256 與每個內含檔 | [`tools/preprocessing/release_download.py`](../../tools/preprocessing/release_download.py) |
