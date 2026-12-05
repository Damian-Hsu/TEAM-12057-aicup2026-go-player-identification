# 訓練名單生成

從官方 v1.1 原始棋譜（`_training/`）、[`dataset/roster_inputs/`](../../../dataset/roster_inputs/README.md) 的版本化輸入與固定種子，產生各訓練家族的有序名單、覆蓋與排程，連同核對紀錄寫入 `_features/recovery/rosters/`，供 [`tools/training/`](../../training/README.md) 讀取。各家族的設定在 [`models/training/`](../../../models/training/README.md)。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 名單子套件入口 |
| `__main__.py` | 名單生成的命令列入口，呼叫 `generate.main` |
| `generate.py` | 依原始棋譜與版本化輸入重建各家族來源名單 |
| `selection.py` | 來源名單選樣，與特徵抽取及模型訓練分開 |
| `run_binding.py` | 把核對過的名單紀錄綁定到本專案的執行設定 |
| `raw_catalog.py` | 從原始訓練 CSV 重建來源棋局識別、讓子與雜湊 metadata |
| `raw_match_signatures.py` | 讀取指定 SGF，計算含棋色的 D4 對稱比對識別 |
| `raw_source_screen.py` | 綁定保護名單並篩選原始訓練棋局，不讀特徵 |
| `sgf_contract.py` | 原始 SGF 的嚴格識別與 Teacher 查詢摘要 |
| `source_sgfs.py` | 把上層或固定驗證角色綁定到核對過的原始 SGF |
| `parent_keys.py` | 由產生的來源輸入重建平衡名單的列號、類別順序與角色 |
| `clean_source_order.py` | 依固定的覆蓋 metadata 與 SGF 驗證重建乾淨的來源順序 |
| `split_roles.py` | 只用原始目錄 metadata 重建按棋力分層的棋手角色 |
| `source_roles.py` | 依原始 metadata 與官方候選輪廓重建來源棋手角色轉換 |
| `source_role_lineage.py` | 用原始目錄 metadata 重建有序的來源棋手角色鏈 |
| `exclusion_lineage.py` | 由原始識別與驗證成員重建上層帳號排除 |
| `known_player.py` | 由原始識別與版本化上層 metadata 重建已知棋手來源 |
| `known_player_selection.py` | 已知棋手訓練與互斥驗證的有序選樣 |
| `known_player_split.py` | 重建來源排序棋局的前八盤／後兩盤切分 |
| `protected_panels.py` | 依來源順序選出配對面板與訓練深度，套用 D4 比對排除 |
| `protected_sources.py` | 用原始 SGF 比對識別重建跨棋色面板與深度名單 |
| `quality_source.py` | 選出只含來源棋手、黑白平衡的品質參考與查詢盤 |
| `coverage_keys.py` | 由原始 SGF 與歷史 metadata 重算抽樣覆蓋 |
| `coverage_evidence.py` | 匯出最小的抽樣證據，不讀特徵值或權重 |
| `coverage_additions.py` | 讀取獨立產生的來源補充盤，用於覆蓋重建 |
| `source_coverage_replay.py` | 核對來源覆蓋查詢與正常階段目標 |
| `additional_roster.py` | 由原始 SGF 與覆蓋 metadata 重建來源補充名單 |
| `additional_selection.py` | 依覆蓋階段與每人容量選出來源補充盤 |
| `source_expansion.py` | 由原始 metadata 重建有上限的來源擴充與封包順序 |
| `capped_reference_contract.py` | 合併有序來源成員並套用每人盤數上限 |
| `capped_reference_inputs.py` | 產生輔關係模型的來源名單約定 |
| `extended_reference_inputs.py` | 延伸輔關係模型的來源約定，保留原角色順序 |
| `role_reference_inputs.py` | 重建主關係模型的增補來源棋局 |
| `reference_contract.py` | 建立有序參考約定，原始與邏輯識別分開保存 |
| `deep_reference_contract.py` | 由原始 SGF 產生參考訓練成員與著手識別 |
| `deep_source_inputs.py` | 由原始 SGF 與來源池重建第一段深層棋手延伸 |
| `deep_source_selection.py` | 延伸單一棋力的來源棋手，保留其原 15 盤 |
| `deep_source_extension.py` | 重建 20 至 25 盤的來源延伸 |
| `sequence_roster.py` | 重建深層時序 CNN 的訓練列與著手索引，不讀特徵 |
| `limited_reference_inputs.py` | 由原始 SGF 重建非基底的參考增補 |
| `limited_reference_selection.py` | 依每人既有盤數預算選出額外參考盤 |
| `wide_reference_inputs.py` | 由原始 SGF 與保護池重建 15 盤寬名單 |
| `wide_reference_selection.py` | 分配互不重複的棋手並固定按棋力平衡的 15 盤名單 |
| `shared_reference_inputs.py` | 重建共用參考訓練角色與棋局槽位 |
| `shared_reference_selection.py` | 固定互斥的來源角色與平衡的棋局槽位 |
| `move_source_inputs.py` | 由重建的來源角色產生逐手訓練標籤與原始 SGF 封包 |
| `metric_source_selection.py` | 先選出黑白平衡的來源 episode，再套用後續角色排除 |
| `board_encoder_sources.py` | 準備棋盤編碼器的盤軸，並對部分原始回放取指紋 |
| `residual_source_roots.py` | 由重建的來源名單產生標準殘差 CNN 的基底 |
| `residual_expansion.py` | 依帳號與來源順序選出標準殘差 CNN 的來源延伸 |
| `residual_cnn.py` | 重建標準殘差 CNN 的有序配置與同色排程 |
| `source_pools.py` | 為混合棋色的驗證池模板選出互斥的來源棋局 |
| `source_pool_inputs.py` | 由原始來源識別重建平衡的內部驗證池 |
| `research_pool_inputs.py` | 由重建的成員與封包順序重建三個研究來源池 |
| `research_pool_selection.py` | 保留研究用的候選與查詢，維持來源索引與亂數順序 |
| `stratified_pool_inputs.py` | 依原執行參數重建模擬與條件式開發池 |
