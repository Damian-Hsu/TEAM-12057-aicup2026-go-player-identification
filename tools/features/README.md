# 特徵工程

以凍結的 KataGo 網路抽取逐手特徵，並以 `_features/index.sqlite` 管理所有特徵分片。抽取結果寫入 `_features/` 各配方目錄；匯入程式把已核對的歷史特徵轉成同一格式。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 匯出 `extract()`、`FeatureReader` 等特徵入口 |
| `extract.py` | 單機抽取已登錄棋局的特徵，並讀取索引中的 NPZ 區塊；`FeatureReader` 依棋局、棋色與配方定位陣列 |
| `dispatch.py` | 多 GPU 非同步抽取：本機 GPU 與選用的 Colab L4；盤面回放在本機 CPU 執行，每個封包只回放一次 |
| `worker.py` | GPU 工作程序，把封包轉成特徵；可在本機或遠端執行 |
| `colab.py` | 透過 Colab CLI 的 SSH 代理連到 Colab GPU 工作程序 |
| `packets.py` | 網路輸入封包：抽取中的 CPU 部分，三個抽取器共用同一份回放 |
| `katago.py` | 以凍結的 KataGo Teacher 與 HumanSL 網路作逐手特徵抽取器 |
| `recipes.py` | 抽取配方：網路、棋力條件、精度、回放與保存方式 |
| `routing.py` | 新特徵分片的存放位置與池別界線 |
| `provenance.py` | 把新計算的特徵分片綁定到原始 SGF、封包與凍結依賴 |
| `official_raw.py` | 把新回放的新題型官方池特徵登錄到主索引 |
| `index.py` | 特徵主索引 `_features/index.sqlite`：每盤棋以 SGF 的 SHA-256 登錄一次，記錄用途、池別與已抽取的特徵 |
| `register_archive.py` | 把核對過的歷史分片登錄到主索引，不搬動檔案 |
| `retire.py` | 規劃並移除主索引中的特徵列與未被引用的分片 |
| `blocks.py` | 讀取已保存的特徵區塊 |
| `shard_arrays.py` | 以記憶體映射讀取未壓縮的 NPZ 數值陣列 |
| `seekable_arrays.py` | 以有限記憶體讀取壓縮 NPZ 的列切片 |
| `ssh_array_rows.py` | 經 SSH 讀取不可變歷史 NPY 檔中核對過 SHA 的列 |
| `board_aggregates.py` | 官方池每盤棋盤嵌入，保留原 FP16 表示 |
| `game_aggregates.py` | 檢查每盤的確定性特徵區塊 |
| `standard_official_aggregates.py` | 暫存新題型官方池的標準盤級統計，保留原位元組 |
| `standard_official_archive.py` | 綁定並暫存原官方 Teacher 封包以供登錄 |
| `standard_official_jobs.py` | 由官方 CSV 還原標準統計的回放批次 |
| `human_official_aggregates.py` | 新題型官方池 HumanSL 盤級聚合的識別 |
| `human_official_jobs.py` | 由有序的合法 SGF 重建官方 HumanSL 封包界線 |
| `sampled_mean.py` | 檢查保存的抽樣均值特徵 |
| `sampled_mean_inputs.py` | 把抽樣均值封存列綁定到原始 SGF 識別 |
| `aggregate_archive_inputs.py` | 把每盤封存輸入綁定到原始來源識別與主索引成員 |
| `import_archive.py` | 規劃或匯入只有原始值的歷史特徵封存，寫成獨立 NPZ／SQLite |
| `import_teacher_archive.py` | 無損匯入核對過的原 Teacher 列，保留 FP32 與來源角色 |
| `import_humansl_archive.py` | 在 CPU 上規劃或無損標準化附核對紀錄的歷史 HumanSL 封包 |
| `import_human_raw_bank.py` | 把歷史 HumanSL 原始資料串流成有大小上限的標準分片 |
| `import_training_cutouts.py` | 無損匯入歷史 HumanSL 訓練切片及其來源角色 |
| `import_paired_training_archive.py` | 把核對過的歷史配對資料串流成標準 NPZ 分片 |
| `import_evidence_move_archive.py` | 匯入獨立抽取的 HumanSL 著手集合配方，不含策略欄位 |
| `import_game_aggregate_archive.py` | 匯入有 SHA 綁定的確定性盤級聚合，保留原精度與順序 |
| `import_official_raw_archive.py` | 核對並標準化歷史官方池 HumanSL 9D 原始封包 |
| `import_official_policy_archive.py` | 把核對過的官方池 9D 策略量測寫成獨立補充分片 |
| `import_policy_validation_archive.py` | 匯入 9D 策略量測，不重複已登錄的原始向量 |
| `import_raw_validation_archive.py` | 核對並無損標準化只有原始值的 HumanSL 驗證封存 |
| `teacher_archive_axes.py` | 把歷史 Teacher 原始列綁定到核對過的 SGF 與手數 |
| `teacher_archive_batches.py` | 依原名單與封存索引規劃 Teacher 還原批次 |
| `teacher_archive_contract.py` | 核對歷史規劃、定義與資產綁定 |
| `human_archive_axes.py` | 把歷史 HumanSL 原始資料軸綁定到重建的來源約定 |
| `paired_training_axes.py` | 依 SGF 與棋色綁定歷史配對訓練列 |
| `validation_axes.py` | 把封存的驗證鍵綁定到原始 SGF 識別，不讀向量 |
| `recover_normalized_cache.py` | 由主特徵庫核對或還原只供比較的正規化快取 |

| 目錄 | 內容 |
|---|---|
| [`third_party/`](third_party/README.md) | KataGo 上游 Python 程式及其授權 |
