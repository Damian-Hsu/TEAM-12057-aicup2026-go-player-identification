# 特徵抽取網路

特徵抽取使用的兩個凍結 KataGo 網路。權重由 GitHub Release `model-weights.zip` 安裝。

| 檔案 | 內容 |
|---|---|
| `katago_b18c384_teacher.ckpt` | KataGo Teacher 網路 `kata1-b18c384nbt-s9131461376-d4087399203` |
| `katago_humansl_b18c384_v0.ckpt` | HumanSL 網路 `b18c384nbt-humanv0` 的精簡版，內含模型設定、原始權重與 SWA 權重；3K 與 9D 為同一模型的兩個棋力條件 |
| `KATAGO_NETWORK_LICENSE.txt` | KataGo Neural Network License 全文 |

[`tools/features/katago.py`](../../tools/features/katago.py) 核對檔名與 SHA-256 後載入權重，依棋力條件與配方輸出逐手特徵，寫入 `_features/`。
