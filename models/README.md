# 模型資產

原提交權重、配套擬合資產、集成設定與訓練設定。權重與統計檔不在 git 內，由 GitHub Release `model-weights.zip` 安裝（`tools.preprocessing.download_release_assets()`）；設定檔隨 repo 提供。[`tools/modeling/assets.py`](../tools/modeling/assets.py) 依 [`assets.json`](assets.json) 解析並核對資產。

| 路徑 | 內容 | 來源 | 讀取者 |
|---|---|---|---|
| `assets.json` | 原提交資產清冊：每項的相對路徑、位元組數與 SHA-256 | 隨 repo | `tools/modeling/assets.py` |
| [`ensemble/`](ensemble/README.md) | 統計集成、有序基礎、32 項修正與池別設定；下載清冊 | 隨 repo | `tools/inference/`、`tools/preprocessing/` |
| [`extractors/`](extractors/README.md) | KataGo Teacher 與 HumanSL 網路權重及授權 | Release | `tools/features/katago.py` |
| [`legacy/`](legacy/README.md) | 舊題型三份統計 | Release；`receipt.json` 隨 repo | `tools/inference/legacy.py` |
| [`neural/`](neural/README.md) | CNN、配對 CNN、關係 Transformer、條件式著手 GRU 的權重與正規化統計 | Release；設定檔隨 repo | `tools/inference/neural.py` 等 |
| [`residual/`](residual/README.md) | 來源殘差小頭、係數與尺度統計 | Release；係數 JSON 隨 repo | `tools/modeling/foundation_heads.py` 等 |
| `statistics/` | 棋盤編碼器、局部棋形詞彙、來源子空間與共變異、支持集校正等 22 份統計資產 | Release | 統計集成與有序基礎 |
| [`training/`](training/README.md) | 96 項訓練／擬合資產的索引與各家族訓練設定 | 隨 repo | `tools/training/workflow.py`、訓練 Notebook |
| `retrained/` | 重訓產生的權重、正規化統計、係數與訓練紀錄 | `tools/training/` 執行時寫入 | 以重訓資產推論時讀取 |
