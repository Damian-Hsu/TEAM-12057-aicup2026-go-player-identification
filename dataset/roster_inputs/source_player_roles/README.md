# 來源棋手角色

來源棋手角色生成所需的列號清單。

| 檔案 | 內容 |
|---|---|
| `teacher_cached_row_ids.npy` | Teacher 特徵已抽取的列號 |
| `validation_encoded_row_ids.npy` | 驗證資料已編碼的列號 |
| `provenance.json` | 兩個陣列的 SHA-256、來源索引與可用性判定式 |

[`tools/preprocessing/rosters/source_roles.py`](../../../tools/preprocessing/rosters/source_roles.py) 依這些列號重算棋局可用性與來源棋手角色，設定見 [`models/training/source_role_lineage.json`](../../../models/training/source_role_lineage.json)。
