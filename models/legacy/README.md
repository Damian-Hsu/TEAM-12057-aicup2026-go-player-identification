# 舊題型統計

舊題型（Public1、Private1）計分用的三份統計。`.npz` 由 GitHub Release `model-weights.zip` 安裝。

| 檔案 | 內容 |
|---|---|
| `EL_all.npz` | 前後段平均特徵的 LDA 與 PLDA 統計 |
| `M_all.npz` | 全部著手平均特徵的統計 |
| `MS.npz` | 平均加標準差特徵的統計 |
| `receipt.json` | 三份統計的樣本量、維度與 SHA-256 |

[`tools/inference/legacy.py`](../../tools/inference/legacy.py) 讀取三份統計，產生舊題型的三路分數。
