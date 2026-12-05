# 深層時序 CNN 特徵封存

深層時序 CNN 的訓練特徵共 100,229 盤、2,000 個棋手類別（訓練 96,229 盤、保留 4,000 盤），合計 11,153,147 個著手位置，以 FP16 的 768 維 HumanSL 3K 向量保存。本目錄記錄這批特徵的盤序、範圍與來源；向量本身已轉入特徵庫的標準分片。

| 檔案 | 內容 |
|---|---|
| `manifest.json` | 兩段原始來源（`base`、`additional`）的路徑、大小、形狀、精度與 SHA-256，以及盤數、類別數與位置數 |
| `game_index.parquet` | 每盤的棋局識別、棋色、類別與在原始陣列中的起訖位置 |
| `layout.npz` | 盤軸、棋色與位置範圍的陣列 |
| `extraction_evidence.json` | 抽取設定、精度與硬體紀錄 |
| `storage_audit.json` | 保存位置與容量核對紀錄 |
| `segments/` | 兩段原始來源的佔位目錄；向量已轉入 `_features/katago_humansl_3k/training/` |

讀取這批特徵的程式在 [`tools/modeling/`](../../../tools/modeling/README.md) 的凍結來源讀取模組，例如 `frozen_human_source_bank.py`。
