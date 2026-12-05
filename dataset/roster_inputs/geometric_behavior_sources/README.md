# 幾何行為來源角色

幾何行為統計的來源棋手角色。

| 檔案 | 內容 |
|---|---|
| `parent_roles.parquet` | 上層來源棋手的角色 |
| `roles.parquet` | 幾何行為統計使用的來源棋手角色 |
| `provenance.json` | 兩個檔案的來源、大小與 SHA-256 |

[`tools/training/geometric_behavior.py`](../../../tools/training/geometric_behavior.py) 與 `behavior_workflow.py` 依這條角色鏈從原始棋譜重新綁定 65,774 盤，名單選樣由 [`tools/preprocessing/rosters/selection.py`](../../../tools/preprocessing/rosters/selection.py) 讀取。
