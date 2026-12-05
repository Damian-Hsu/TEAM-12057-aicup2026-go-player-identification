# 模型與計分算式

訓練與推論共用的模型結構與計分算式。輸入為特徵張量或上一階段的分數，輸出為類別 logits、讀出、證據分數或各階段修正。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 子套件入口 |
| `assets.py` | 解析提交或重訓資產的路徑，並核對 SHA-256 |
| `paths.py` | 由設定解析執行時路徑 |
| `pool_contracts.py` | 抽取 Teacher 特徵或登錄候選前檢查池的結構 |
| `temporal_cnn.py` | 兩層一維卷積時序 CNN（標準、深層、餘弦、微調），讀取完整己方手序，FP32 正規化 |
| `temporal_inference.py` | 時序 CNN 的批次推論 |
| `paired_cnn.py` | 同棋力（3K＋3K）與跨棋力（3K＋9D）配對 CNN |
| `relation.py` | 關係 Transformer：讀取全部 HumanSL 著手，比較參考與查詢兩組棋局 |
| `conditional_choice.py` | 條件式著手記憶與有序 GRU 盤級表示 |
| `board_move_encoder.py` | 棋盤編碼器與著手編碼 |
| `reference_readout.py` | 標準網路盤摘要與來源棋手投影（標準參考嵌入） |
| `reference_classifier.py` | 只用參考盤，在凍結 CNN logits 上做 PCA、棋色與交叉熵讀出 |
| `reference_pca.py` | 只用參考盤的前 k 主成分分析，以較小的 Gram 矩陣計算 |
| `reference_bins.py` | 主情境比對分支的著手機會次數迴歸 |
| `retrieval_head.py` | HumanSL 獨立檢索的來源正規化投影 |
| `standalone_retrieval.py` | 獨立檢索頭的 CPU 計算 |
| `auxiliary.py` | 標準參考嵌入投影（P1），以及在標準 CNN 短名單上的著手比對（K1） |
| `bayesian_matching.py` | 舊題型的計分方法：16 個抽樣局面的特徵與 LDA／PLDA 比對 |
| `lda_plda.py` | 集合對集合的 LDA 投影與雙共變異 PLDA 計分 |
| `statistical_components.py` | 統計集成的各路分數 |
| `statistical_ensemble.py` | 19 路統計集成與 14 路短名單，讀取 `models/ensemble/statistical.json` 的係數 |
| `source_statistics.py` | 池內貝氏比對所用的來源充分統計量合併 |
| `source_subspaces.py` | 來源子空間的計分算式 |
| `bayes_factors.py` | 來源參數的統計比對算式 |
| `game_bayes.py` | 只用參考盤的黑白兩色盤級貝氏證據，固定相關係數 0.65 |
| `anchored_bayes.py` | 凍結關係殘差頭所用的貝氏因子欄位 |
| `rank_mixture.py` | 棋力密度的混合計分 |
| `quality_pairs.py` | 配對品質特徵 |
| `quality_profile.py` | 品質輪廓特徵 |
| `choice_statistics.py` | 著手意外度、階段與著手統計，搭配只用參考盤的讀出 |
| `latent_geometry.py` | 只用參考盤的潛在分類與支持集幾何 |
| `support_geometry.py` | 共用的非線性支持集幾何與 NumPy 梯度 |
| `move_matching.py` | 候選短名單內的著手比對（表 6 執行序 3 至 5） |
| `selected_producers.py` | 把各池資料接到 32 項修正的產生函式，並核對參考與 Q 軸 |
| `producer_support.py` | 32 項修正產生器的池內路徑與參考長度 metadata |
| `foundation.py` | 組合條件根與三組凍結修正，形成有序基礎 |
| `foundation_heads.py` | 有序基礎中的來源殘差頭訊號 |
| `middle_refinements.py` | 由著手證據與來源係數計算中段修正 |
| `residual_heads.py` | 來源殘差頭的計分算式 |
| `ordered_refinement.py` | 32 項有序修正的分數更新 |
| `ensemble.py` | 最終集成算式與容量限制下的前五名排名 |
| `indexed_bank.py` | 直接讀取索引中的特徵分片，保留完整序列與原資料型別 |
| `indexed_source_bank.py` | 依原順序從主特徵庫讀取歷史來源序列 |
| `indexed_human_source_bank.py` | 經主索引串流封存的 HumanSL 序列 |
| `fresh_source_bank.py` | 從新分片與重建的正規化資產串流 CNN 輸入 |
| `frozen_standard_source_bank.py` | 讀取凍結的 Teacher 訓練序列並重新擬合正規化 |
| `frozen_human_source_bank.py` | 由凍結主特徵庫讀取 HumanSL CNN 的訓練資料 |
| `frozen_relation_source_bank.py` | 由凍結主特徵庫讀取關係模型的訓練棋局 |
| `frozen_game_aggregate_bank.py` | 由主索引讀取來源訓練的盤級聚合 |
| `primary_paired_source_bank.py` | 由凍結主特徵庫讀取配對 CNN 的訓練序列 |
| `relation_fast_bank.py` | 以記憶體映射讀取關係模型的棋局 |

| 目錄 | 內容 |
|---|---|
| [`bayesian/`](bayesian/README.md) | LDA、棋色 PLDA、序盤、局部棋形與幾何行為的統計算式 |
| [`selected_math/`](selected_math/README.md) | 32 項有序修正的數學模組 |
