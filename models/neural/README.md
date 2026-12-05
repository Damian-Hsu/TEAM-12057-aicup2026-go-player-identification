# 神經網路權重

時序 CNN、配對 CNN、關係 Transformer、條件式著手 GRU 與標準參考嵌入的權重和正規化統計。`.pt` 與 `.npz` 由 GitHub Release `model-weights.zip` 安裝，設定檔隨 repo 提供。

| 檔案 | 內容 |
|---|---|
| `temporal_balanced2000.pt`、`temporal_residual1000.pt` | 標準平衡 CNN（2,000 類）與標準殘差 CNN（1,000 類） |
| `temporal_deep50.pt` | 深層時序 CNN |
| `temporal_cosine_a.pt`、`temporal_cosine_b.pt` | 餘弦時序 CNN A、B |
| `temporal_tuned_a.pt`、`temporal_tuned_b.pt` | 微調時序 CNN A、B |
| `paired_same_profile.pt`、`paired_cross_profile.pt` | 同棋力（3K＋3K）與跨棋力（3K＋9D）配對 CNN |
| `relation_main.pt`、`relation_auxiliary.pt` | 主、輔關係 Transformer 的 EMA 權重 |
| `conditional_choice_fold_0.pt`、`conditional_choice_fold_1.pt` | 條件式著手 GRU 的兩折權重 |
| `reference_embedding.npz` | 標準參考嵌入的匯出投影 |
| `standard_normalizer.npz`、`human_normalizer.npz` | 標準與 HumanSL 特徵的正規化統計 |
| `paired_3k_normalizer.npz`、`paired_9d_normalizer.npz` | 配對 CNN 的 3K、9D 正規化統計 |
| `relation_main_normalizer.npz`、`relation_auxiliary_normalizer.npz` | 主、輔關係模型的正規化統計 |
| `assets.json` | 各權重的檔名、位元組數與 SHA-256 |
| `encoders.json` | 七支時序 CNN 的推論裝置、批次與精度 |
| `reference_runtime.json` | 固定 Linux CPU 數值環境的 Python、PyTorch、NumPy 版本與執行緒設定 |
| `cpu_reference_requirements.txt` | 建立該 CPU 環境的套件清單 |

讀取者：[`tools/inference/neural.py`](../../tools/inference/neural.py)、`temporal_runtime.py`、`paired_runtime.py`、`relation_runtime.py` 與 `conditional_choice.py`。
