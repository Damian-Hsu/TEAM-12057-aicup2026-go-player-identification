# 訓練與擬合

各家族的訓練、擬合與發布入口。讀取 [`models/training/`](../../models/training/README.md) 的設定、`_features/recovery/rosters/` 的名單與主索引中的特徵，輸出權重、正規化統計、係數與訓練紀錄到 `models/retrained/`；登記後即可用重訓資產推論。各項入口與原提交資產的對應見 [`models/training/catalog.json`](../../models/training/catalog.json)。

## 統一工作流與發布

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 子套件入口；`workflow.preflight()` 列出已登記資產與各項所需資料，`workflow.rebuild_models()` 依家族重建 |
| `workflow.py` | 組合各家族的重建依賴，驗收時要求整組資產齊全 |
| `contracts.py` | 列出重建所需的模型輸出，並為來源訓練預留容量 |
| `registry.py` | 以原子方式登記完成的重建 |
| `asset_registries.py` | 依推論模式找到對應的資產登記 |
| `acceptance.py` | 獨立驗證新重建的推論資產 |
| `archive_index.py` | 為既有封存建立 metadata，不複製資料 |
| `portability.py` | 解析訓練輸入，不使用絕對路徑或專案外連結 |
| `notebook_methods.py` | 訓練 Notebook 的逐項配方說明 |
| `notebook_figures.py` | 訓練 Notebook 的小型圖表 |

## 時序 CNN

| 檔案 | 內容 |
|---|---|
| `cnn.py` | 訓練來源 CNN，輸入可為原始 SGF 資料、凍結主特徵或封存對照 |
| `cnn_gpu.py` | 在 CUDA 上執行來源 CNN 配方，並記錄實際執行環境 |
| `cnn_cpu.py` | 隱藏 CUDA 後啟動來源 CNN 訓練 |
| `cnn_sequence.py` | 在單一 GPU 上依序完成並發布各標準 CNN 配方 |
| `cnn_workflow.py` | 在 CUDA 上訓練凍結特徵庫的 CNN 並發布完整執行 |
| `cnn_publication.py` | 依保留盤選點發布完成的來源 CNN |
| `cnn_source_axes.py` | 經原來源選樣器與原始 SGF 解析 CNN 的盤軸與類別軸 |
| `cnn_derived.py` | 以重建的深層時序 CNN 為父模型，訓練餘弦與微調 CNN |
| `cnn_derived_cpu.py` | 隱藏 CUDA 後啟動衍生 CNN 訓練 |
| `cnn_derived_workflow.py` | 經 CUDA 訓練與發布重建衍生 CNN |
| `cnn_derived_publication.py` | 核對父模型與來源後發布衍生 CNN 權重 |
| `deep50_dataloader.py` | 深層時序 CNN 的 FP16 記憶體映射 DataLoader，保留原盤序 |
| `deep50_fast_train.py` | 以記憶體映射 DataLoader 執行深層時序 CNN 家族的 CUDA 訓練 |
| `deep50_mmap.py` | 建立深層時序 CNN 主特徵庫的記憶體映射 |
| `raw_deep50.py` | 把深層時序 CNN 的 CUDA 訓練綁定到由原始 SGF 抽取的主索引特徵 |
| `raw_standard_cnn.py` | 由索引中的原始 SGF 特徵準備標準 CNN 的 CUDA 配方 |
| `raw_standard_intake.py` | 規劃或抽取標準平衡 CNN 及其正規化所需的 SGF 視角 |
| `raw_standard_workflow.py` | 執行原始 SGF 標準 CNN 的訓練與 CUDA 發布 |
| `raw_standard_publication.py` | 核對並發布由原始 SGF 特徵重建的標準 CNN |
| `raw_bank.py` | 由專案內原始 SGF 規劃或重建來源序列特徵 |
| `sequence.py` | 以固定特徵與重新擬合的正規化訓練來源序列分類器 |

## CNN 正規化統計

| 檔案 | 內容 |
|---|---|
| `cnn_normalizers.py` | 以原歸約方式擬合來源 CNN 的正規化 |
| `cnn_normalizer_inputs.py` | 把兩個原 CNN 正規化選樣器綁定到重建的 SGF 來源 |
| `cnn_normalizer_bank.py` | 從新的主索引分片串流有序的來源訓練棋局 |
| `cnn_normalizer_run.py` | 發布只由新索引棋局擬合的正規化並核對 |
| `normalizer_workflow.py` | 擬合前組合來源 CNN 正規化的 metadata |
| `frozen_normalizers.py` | 由凍結特徵重新擬合 CNN 正規化 |
| `frozen_normalizer_bank.py` | 從未變動的歷史特徵分片讀取正規化用棋局 |
| `normalizer_revalidation.py` | 以獨立擬合確認凍結正規化的位元組相同 |

## 配對 CNN

| 檔案 | 內容 |
|---|---|
| `paired.py` | 訓練同棋力與跨棋力配對 CNN，固定原名單、角色與 15 輪排程 |
| `paired_gpu.py` | 在 CUDA 上由重新抽取或凍結序列重建配對 CNN |
| `paired_model_publication.py` | 只發布原預算訓練完成的配對權重 |
| `paired_normalizers.py` | 以原切分的母體動差擬合配對 CNN 的平均與標準差 |
| `paired_normalizer_publication.py` | 發布由凍結特徵庫重新擬合的配對正規化 |
| `paired_raw_normalizer_run.py` | 發布由原始 SGF 擬合的配對正規化 |
| `paired_raw_source.py` | 解析由專案內原始 SGF 重建的配對 CNN 訓練特徵 |
| `paired_source_axes.py` | 把配對 CNN 的盤軸綁定到重建的列與主特徵庫 |

## 關係 Transformer

| 檔案 | 內容 |
|---|---|
| `relation.py` | 訓練主、輔關係模型 |
| `relation_inputs.py` | 檢查重建的關係模型訓練名單與索引覆蓋 |
| `relation_publication.py` | 發布依來源驗證選出的 CUDA 關係模型 EMA 權重 |
| `relation_reader_migration.py` | 讀取程式修改後重新核對凍結的關係模型輸入 |
| `relation_smoke.py` | 以合成 CPU 資料檢查關係模型訓練與續跑 |
| `frozen_relation.py` | 由凍結主特徵庫與新擬合的正規化訓練關係模型 |
| `frozen_relation_cpu.py` | 只用 CPU 啟動凍結特徵庫的關係模型訓練 |
| `frozen_relation_normalizers.py` | 由凍結主特徵庫的梯度棋局擬合關係模型正規化 |

## 條件式著手 GRU

| 檔案 | 內容 |
|---|---|
| `conditional_choice_inputs.py` | 為兩折 GRU 建立有序的前 50 盤來源棋局 |
| `conditional_choice_training.py` | 以原兩折配方訓練條件式著手 GRU |
| `conditional_choice_workflow.py` | 重建並發布兩折 GRU 權重 |

## 棋盤編碼器

| 檔案 | 內容 |
|---|---|
| `board_encoder_training.py` | 以原回放與選點訓練棋盤編碼器的三段 |
| `board_encoder_data.py` | 封裝棋盤編碼器的回放與參考軸 |
| `board_encoder_control.py` | 由來源特徵重建棋盤編碼器的內部對照 |
| `board_encoder_subspaces.py` | 由新訓練的編碼器匯出擬合盤級嵌入子空間 |

## 讀出、檢索與均值編碼

| 檔案 | 內容 |
|---|---|
| `reference_readout.py` | 由重建輸入訓練標準參考嵌入的投影 |
| `retrieval_head.py` | 由重建的盤級聚合在 CPU 上訓練獨立檢索頭 |
| `retrieval_inputs.py` | 綁定允許的 SGF 並重建獨立檢索的訓練輸入 |
| `retrieval_stream.py` | 可續跑的 SGF 到 HumanSL 檢索聚合，逐手特徵不寫入磁碟 |
| `frozen_retrieval.py` | 由盤級特徵庫在 CPU 上重建檢索投影 |
| `metric_encoder.py` | 由主特徵庫重建抽樣著手均值編碼 |
| `metric_encoder_cpu.py` | 隱藏 CUDA 後啟動均值編碼訓練 |
| `metric_encoder_data.py` | 解析均值編碼的來源輸入與無標籤 episode 模板 |
| `metric_encoder_math.py` | 只用來源棋局、依棋色條件的度量學習算式 |

## 來源統計與子空間

| 檔案 | 內容 |
|---|---|
| `statistics.py` | 分塊擬合來源正規化或互斥類別的 LDA 充分統計量 |
| `source_subspaces.py` | 用來源訓練列擬合子空間統計 |
| `frozen_source_subspaces.py` | 由凍結盤級特徵擬合新的來源子空間 |
| `source_rank_covariances.py` | 由來源棋局擬合棋色與棋力的母體先驗 |
| `source_rank_workflow.py` | 在 CUDA 上重算來源嵌入並發布擬合的先驗 |
| `geometric_behavior.py` | 在 CPU 上直接由原始 SGF 準備幾何行為向量 |
| `behavior_workflow.py` | 由版本化 metadata 與原始 SGF 建立幾何行為統計 |
| `local_shape_data.py` | 由原始訓練 SGF 擬合局部棋形詞彙與向量 |
| `local_shape_workflow.py` | 重建並登記局部棋形統計與詞彙 |
| `legacy_source_statistics.py` | 舊題型統計的重新擬合：在訓練集正規化並估計散佈矩陣 |
| `legacy_source_workflow.py` | 在有序凍結訓練資料上重新擬合舊題型統計 |
| `source_quality.py` | 擬合來源策略輪廓與查詢、參考的遮罩正規化 |
| `source_quality_workflow.py` | 由主特徵庫重建兩份策略品質正規化 |
| `source_support_corrector.py` | 以 A/B 參考盤分折重建支持集校正 |
| `source_support_inputs.py` | 綁定兩組原參考集與重建的餘弦 CNN |
| `game_bayes_control.py` | 依配方重建盤級貝氏對照 |
| `statistical_ensemble.py` | 在 400 題 × 600 候選的有標籤模擬分數上擬合 19 路統計集成與 14 路短名單係數：按答案棋手分五折（種子 20261241），LBFGS 200 次、strong-Wolfe 線搜尋、softplus 非負係數，目標為交叉熵加 0.001 倍係數平方和；最後以全部 400 題重新擬合。由 `workflow.py --statistical-scores` 呼叫，輸出 `models/retrained/statistical_ensemble/statistical.json` |

## 來源殘差頭與係數

| 檔案 | 內容 |
|---|---|
| `candidate_context_head.py` | 重建候選情境殘差頭 |
| `candidate_context_normalizers.py` | 在來源面板上擬合候選情境的兩份正規化 |
| `capacity_source_normalizers.py` | 擬合五個殘差家族共用的來源配對正規化 |
| `strong_pair_residual.py` | 在來源面板上重新擬合並訓練強配對殘差頭 |
| `weighted_pair_heads.py` | 由原來源面板重建加權貝氏配對頭 |
| `quality_skip_heads.py` | 重建三個品質輪廓與全容量殘差頭 |
| `reference_redraw_heads.py` | 以新的輔關係模型重建參考重抽殘差頭 |
| `redraw_source.py` | 為平衡與異色重抽建立來源配對特徵 |
| `source_residual_relation.py` | 以新訓練的輔關係模型建立來源殘差配對特徵 |
| `source_residual_bayes.py` | 為關係殘差頭重建來源貝氏特徵 |
| `source_linear_heads.py` | 在重建的關係模型上擬合兩個來源貝氏讀出 |
| `color_gate.py` | 由索引 metadata 重算棋色門控的上下限 |
| `augmented_color_gate.py` | 以四次來源參考抽樣擬合擴充的棋色門控 |
| `source_kc_move_bank.py` | 準備線性頭所用的白化著手比對特徵 |
| `source_move_coefficients.py` | 由來源矩陣擬合選定的著手證據讀出 |
| `source_move_shortlist.py` | 以新訓練的檢索頭產生來源著手比對短名單 |
| `source_raw_move_bank.py` | 由 3K、9D 實際落點建立來源對比特徵 |
| `source_raw_move_features.py` | 讀取原 3K、9D 實際落點區塊供來源訓練 |
