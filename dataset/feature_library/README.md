# 歷史特徵封存

深層時序 CNN 訓練所用歷史特徵的封存證據。

| 路徑 | 內容 |
|---|---|
| [`deep50_archive/`](deep50_archive/README.md) | 深層時序 CNN 訓練特徵的盤序、位置範圍、抽取與保存紀錄 |

訓練時實際讀取的特徵分片以 [`_features/index.sqlite`](../../_features/README.md) 為準，已轉成標準分片的盤放在 `_features/katago_humansl_3k/training/`。
