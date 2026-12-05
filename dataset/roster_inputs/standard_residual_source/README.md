# 標準殘差時序 CNN 名單輸入

標準殘差時序 CNN 的來源名單輸入。名單生成器依 [`models/training/standard_residual_roster.json`](../../../models/training/standard_residual_roster.json) 讀入，輸出 41,761 盤名單、盤序配置與 12,500 步 × 批次 40 的排程。

| 檔案 | 內容 |
|---|---|
| `initial_cohort.json` | 20,000 個起始棋局視角 |
| `initial_split.npz` | 起始名單的訓練與保留切分 |
| `base_roster.json` | 原基底名單 |
| `audited_additional_games.json` | 18,888 盤增補棋局及其原類別 |
| `depth_cohort.json` | 增補時選定的類別與棋局 |
| `prior_replacement_exclusions.json` | 先前替換時排除的棋局 |
| `provenance.json` | 來源 SHA-256 與對應範圍 |

讀取者：[`tools/preprocessing/rosters/residual_source_roots.py`](../../../tools/preprocessing/rosters/residual_source_roots.py)、[`tools/training/cnn_source_axes.py`](../../../tools/training/cnn_source_axes.py) 與 `raw_standard_publication.py`。
