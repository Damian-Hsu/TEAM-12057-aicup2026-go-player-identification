# 推論

四池分開推論：讀取原提交或重訓資產與 `_features/` 中的特徵，在各池擬合讀出、計分並集成，最後依官方模板寫出 CSV。中間結果寫入 `_features/inference/`，CSV 寫入 `_submissions/`。流程由 [`tools/pipeline.py`](../pipeline.py) 排程。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 推論子套件入口；對外入口為 `delivery.prepare_delivery()`、`run_delivery()` |
| `delivery.py` | 選擇原提交或重訓資產，組成推論流程；`preflight()` 檢查前置，`run_delivery()` 執行並在 CSV 通過檢查後清理輸入 |
| `workspace.py` | 把推論輸出與共用特徵索引分開 |
| `artifacts.py` | 以原子方式發布完成的產生器目錄，保留中斷的工作 |
| `cleanup.py` | CSV 通過完整檢查後刪除可重建的展開輸入檔 |
| `pools.py` | 由主索引讀取各池的角色軸 |
| `legacy.py` | 舊題型計分：400 位候選、每人 100 盤參考，讀取三份統計產生三路分數並做 Log-Sinkhorn 平衡 |
| `neural.py` | 時序 CNN 前向推論後，以同池參考盤擬合讀出 |
| `neural_pool.py` | 每個官方池在獨立 CUDA 程序中推論 |
| `standard_temporal.py` | 標準 CNN 的 FP32 推論，只輸出 logits |
| `temporal_reference.py` | 在固定 Linux CPU 環境執行時序 CNN 的參考分類器 |
| `temporal_runtime.py` | 把主特徵分片接到 Linux CPU 的時序讀出；命令列 `--preflight` 核對 CPU 環境 |
| `mkl_vendor_dispatch.s` | 固定 CPU 數值路徑所用的 MKL dispatch 組合語言 |
| `paired_reference.py` | 在固定 Linux CPU 環境以批次 64 執行配對 CNN |
| `paired_runtime.py` | 把兩支配對 CNN 的 CPU 分支綁定到主特徵序列 |
| `relation_reference.py` | 以原批次執行關係模型的來源通道 |
| `relation_runtime.py` | 分開執行關係模型的 CPU 與 GPU 通道 |
| `conditional_choice.py` | 條件式著手 GRU 的推論 |
| `board_cache.py` | 讀取對應棋盤編碼器的各池棋盤特徵 |
| `retrieval.py` | 由池內資料產生 HumanSL 獨立檢索分數 |
| `reference_moves.py` | Teacher 序列投影到來源空間並比對著手 |
| `evidence.py` | 池內輸入與來源統計證據集成 |
| `evidence_moves.py` | 依自身配方讀取著手集合輸入 |
| `statistics.py` | 池內貝氏因子、來源棋力先驗與品質描述 |
| `latent_support.py` | 只用參考盤的潛在分類與支持集校正 |
| `frozen_policy9d.py` | 在同一官方池內讀取 9D 策略量測 |
| `banks.py` | 為 32 項修正建立本輪索引陣列的記憶體映射 |
| `selected.py` | 執行 32 項修正的產生器，可續跑；清單為 `JOBS` |
| `refinements.py` | 使用本輪表示的修正產生器 |
| `foundation.py` | 由各池證據組成有序基礎 |
| `ensemble.py` | 對齊各分支輸出並計算最終分數與容量限制下的前五名 |
| `submission.py` | 依官方模板寫出全部排名並檢查候選 |
| `notebook_results.py` | 為主 Notebook 讀取同一輪推論的示例 |
| `notebook_pools.py` | 從提交所用的池軸與分數讀取小型示例 |
| `notebook_figures.py` | 由同一批輸出產生 Notebook 的 SVG 圖 |
