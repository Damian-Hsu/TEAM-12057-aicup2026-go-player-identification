# 來源覆蓋

補充盤選樣所用的棋手、查詢與回放覆蓋資料。

| 檔案 | 內容 |
|---|---|
| `players.json` | 來源棋手清單 |
| `queries.jsonl.gz` | 每位棋手的查詢棋局覆蓋 |
| `replay.jsonl.gz` | 回放覆蓋紀錄 |
| `manifest.json` | 各檔的 SHA-256 與對應的原始目錄版本 |

[`tools/preprocessing/rosters/additional_roster.py`](../../../tools/preprocessing/rosters/additional_roster.py) 依原始棋譜與這些覆蓋選出補充盤，`source_coverage_replay.py` 核對覆蓋查詢；設定見 [`models/training/additional_source_roster.json`](../../../models/training/additional_source_roster.json)。
