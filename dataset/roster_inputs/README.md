# 名單輸入

各訓練家族抽樣名單的版本化輸入，包含棋局可用性、既有名單、選樣參數與 SHA 證據，不含特徵值或模型權重。[`models/training/`](../../models/training/README.md) 的設定檔指定每份輸入的用途，[`tools/preprocessing/rosters/`](../../tools/preprocessing/rosters/README.md) 讀入後產生 `_features/recovery/rosters/` 的有序名單與核對紀錄。

| 目錄 | 用途 |
|---|---|
| [`balanced_player_source/`](balanced_player_source/README.md) | 標準平衡 CNN 的 2,000 人名單：棋局可用性、先前名單與黑白保留局 |
| [`geometric_behavior_sources/`](geometric_behavior_sources/README.md) | 幾何行為統計的來源棋手角色 |
| [`known_player_sources/`](known_player_sources/README.md) | 已知棋手來源與排除池 |
| [`source_coverage/`](source_coverage/README.md) | 補充盤選樣所用的棋手、查詢與回放覆蓋 |
| [`source_metric_encoder/`](source_metric_encoder/README.md) | 抽樣著手均值編碼的 60,207 盤來源名單 |
| [`source_player_roles/`](source_player_roles/README.md) | 來源棋手角色生成所用的已抽取列號 |
| [`source_pool_execution/`](source_pool_execution/README.md) | 兩個開發池抽樣的原執行參數 |
| [`standard_residual_source/`](standard_residual_source/README.md) | 標準殘差時序 CNN 的起始名單、增補盤與排除條件 |
