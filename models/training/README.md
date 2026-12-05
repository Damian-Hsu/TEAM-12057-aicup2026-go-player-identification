# 訓練設定

96 項訓練／擬合資產的索引，以及各家族的名單、資料、排程與選點設定。[`tools/training/workflow.py`](../../tools/training/workflow.py) 與訓練 Notebook 讀取這些檔案；重訓輸出寫入 `models/retrained/`。

## 索引與歷史

| 檔案 | 內容 |
|---|---|
| `catalog.json` | 96 項資產的功能名稱、家族、訓練入口、種子、排程、設定檔與來源名單 |
| `source_head_methods.json` | 來源小頭與殘差係數各家族的原程式、設定與紀錄 SHA-256 |
| `board_encoder_history.json` | 棋盤編碼器三段訓練的原始設定、評量歷史與父權重 SHA-256 |
| `comparison_runs.json` | 歷史執行紀錄，供比較用 |
| `source_generation_contracts.json` | 各家族來源名單產生方式的約定 |

## 時序 CNN

| 檔案 | 內容 |
|---|---|
| `temporal_balanced2000.json`、`temporal_balanced2000_gpu.json` | 標準平衡 CNN 的模型、輸入、初始化與訓練設定；`_gpu` 為 GPU 重訓配方 |
| `temporal_residual1000.json`、`temporal_residual1000_gpu.json` | 標準殘差 CNN 的設定與 GPU 重訓配方 |
| `temporal_residual1000_submitted.json` | 標準殘差 CNN 原提交存檔的選點 |
| `temporal_deep50.json`、`temporal_deep50_gpu.json` | 深層時序 CNN 的設定與 GPU 重訓配方 |
| `temporal_deep50_data.json` | 深層時序 CNN 訓練特徵的名單、抽取器與輸出位置 |
| `temporal_cosine_a.json`、`temporal_cosine_b.json` | 餘弦時序 CNN A、B |
| `temporal_tuned_a.json`、`temporal_tuned_b.json` | 微調時序 CNN A、B |
| `cnn_normalizers.json`、`cnn_normalizer_sources.json` | CNN 正規化統計的配方與來源名單 |
| `deep_sequence_roster.json` | 深層時序名單的輸入與排程 |
| `deep50_frozen_library.json`、`deep50_indexed_archive.json` | 深層時序 CNN 訓練特徵在主特徵庫中的範圍與盤數 |
| `standard_frozen_library.json`、`standard_indexed_archive.json` | 標準平衡 CNN 訓練特徵在主特徵庫中的範圍 |
| `standard_residual_frozen_library.json`、`standard_residual_indexed_archive.json` | 標準殘差 CNN 訓練特徵在主特徵庫中的範圍 |
| `standard_residual_roster.json`、`standard_residual_source_generation.json` | 標準殘差 CNN 的名單配方與排除條件 |
| `rosters/temporal_deep50.parquet` | 深層時序 CNN 的訓練名單；由 Release 安裝 |

## 配對 CNN、關係模型與條件式著手 GRU

| 檔案 | 內容 |
|---|---|
| `paired_cnn_frozen.json` | 配對 CNN 的初始狀態、種子、學習率與終止步數 |
| `paired_source_axes.json` | 配對 CNN 的盤軸、排程與正規化來源 |
| `relation_main.json`、`relation_auxiliary.json` | 主、輔關係 Transformer 的 episode、種子、步數與早停設定 |
| `capped_reference_inputs.json`、`extended_reference_inputs.json` | 輔關係模型來源名單的上限與延伸 |
| `role_reference_inputs.json` | 主關係模型的增補來源棋局 |
| `deep_reference_contract.json`、`deep_source_inputs.json`、`deep_source_extension.json` | 深層來源棋手的參考棋局與延伸 |
| `limited_reference_inputs.json`、`wide_reference_inputs.json`、`shared_reference_inputs.json` | 參考訓練的增補、15 盤寬名單與共用角色 |
| `move_source_inputs.json` | 條件式著手 GRU 的逐手訓練標籤與來源 |

## 來源統計、檢索與讀出

| 檔案 | 內容 |
|---|---|
| `reference_readout.json` | 標準參考讀出的棋手數、每人訓練與保留盤數、輸入與投影維度 |
| `source_reference_embedding.json` | HumanSL 棋手原型的種子、執行緒與投影維度 |
| `standalone_human_retrieval.json` | HumanSL 獨立檢索的種子、執行緒與投影維度 |
| `frozen_retrieval.json` | 檢索頭讀取的特徵與家族 |
| `source_mean_encoder.json` | 抽樣著手均值編碼的資料、模板、訓練與選點 |
| `source_subspaces.json`、`frozen_source_subspaces.json` | 來源子空間的正規化與空間定義 |
| `local_shapes.json` | 局部棋形的詞彙大小、窗格與排序 |
| `geometric_behavior_data.json` | 幾何行為統計的名單與來源設定 |
| `legacy_standard_sources.json` | 舊題型統計的來源資料 |
| `source_support_corrector.json` | 支持集校正的特徵、依賴、裝置與每池候選數 |

## 名單與開發池

| 檔案 | 內容 |
|---|---|
| `roster_generation.json` | 各家族名單生成的原始來源與設定 |
| `additional_source_roster.json` | 補充盤的種子、每段目標數與來源 |
| `source_expansion_roster.json` | 來源擴充名單的上限與分段 |
| `known_player_sources.json`、`known_player_split.json` | 已知棋手來源與每人前八盤／後兩盤的切分 |
| `protected_source_rosters.json` | 保護名單的來源順序與選樣 |
| `source_player_roles.json`、`source_role_lineage.json` | 來源棋手角色與角色鏈 |
| `source_pool_inputs.json` | 平衡內部驗證池的輸入 |
| `research_source_pools.json` | 三個研究來源池的輸入 |
| `conditional_source_pool.json`、`simulation_source_pool.json` | 條件式與模擬開發池的抽樣設定 |
