# 開發池的抽樣參數

兩個開發池原執行時的抽樣參數。

| 檔案 | 內容 |
|---|---|
| `conditional.json` | 條件式開發池的種子、來源角色與來源清冊 SHA-256 |
| `simulation.json` | 模擬開發池的種子、來源角色與來源清冊 SHA-256 |

對應的設定檔為 [`models/training/conditional_source_pool.json`](../../../models/training/conditional_source_pool.json) 與 [`simulation_source_pool.json`](../../../models/training/simulation_source_pool.json)，由 [`tools/preprocessing/rosters/stratified_pool_inputs.py`](../../../tools/preprocessing/rosters/stratified_pool_inputs.py) 產生候選、查詢及其來源盤名單。
