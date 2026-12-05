# 資料

官方測試資料與訓練名單的版本化輸入。

| 路徑 | 內容 | 來源 | 讀取者 |
|---|---|---|---|
| `testing/` | 官方九個 CSV：新、舊題型 Public／Private 的候選參考棋譜與測試題目，以及提交模板 `sample_submission_player_v2.csv` | GitHub Release `official-test-data.zip`，由 `tools.preprocessing.download_release_assets()` 安裝 | [`tools/preprocessing/official.py`](../tools/preprocessing/official.py) 建立四池的題目、棋色、候選與模板軸 |
| [`roster_inputs/`](roster_inputs/README.md) | 各訓練家族的名單、選樣輸入、可用棋局索引與 SHA 證據 | 隨 repo | [`tools/preprocessing/rosters/`](../tools/preprocessing/rosters/) |
| [`feature_library/`](feature_library/README.md) | 深層時序 CNN 歷史特徵封存的盤序、範圍與來源證據 | 隨 repo | 深層時序 CNN 的訓練資料讀取 |

官方 v1.1 訓練資料的十個 CSV 由 `tools.preprocessing.download_training()` 下載到根目錄 `_training/`。
