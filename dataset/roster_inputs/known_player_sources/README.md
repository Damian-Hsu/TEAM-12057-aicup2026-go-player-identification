# 已知棋手來源

已知棋手來源名單與排除池的固定輸入。

| 檔案 | 內容 |
|---|---|
| `validation_pool.jsonl.gz` | 固定的驗證池棋局 |
| `exclusion_pool.json` | 排除池的棋手與目標棋局快照 |
| `manifest.json`、`validation_manifest.json` | 兩份輸入的結構、原選樣程式 SHA-256 與對應範圍 |

[`tools/preprocessing/rosters/known_player.py`](../../../tools/preprocessing/rosters/known_player.py) 從原始棋譜重建已知棋手來源與排除池，設定見 [`models/training/known_player_sources.json`](../../../models/training/known_player_sources.json)。
