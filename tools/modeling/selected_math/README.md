# 32 項修正的數學模組

32 項有序修正的計分算式，維持原提交的原始碼位元組。[`selected_producers.py`](../selected_producers.py) 傳入當池特徵與參考軸，[`tools/inference/selected.py`](../../inference/selected.py) 取得每池 400 題 × 600 候選的分數。各項與報告表 6 的對應見根目錄 README「集成與排名」。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 子套件入口 |
| `array_lifetime.py` | 保留選定的陣列命名空間，控制記憶體使用 |
| `paired_profile_gplda.py` | 同棋力配對 logits 的高斯 PLDA |
| `paired_profile_hellinger.py` | 同棋力配對類別分布的 Hellinger 表示 |
| `paired_gplda_router.py` | 選擇配對 PLDA 訊號；執行序 1、2 的產生函式讀取此模組 |
| `bidirectional_move_matching.py` | 參考與查詢雙向的著手比對 |
| `context_move_length_calibration.py` | 依參考著手長度校正情境比對；執行序 3 至 5 的著手比對讀取此模組 |
| `cross_profile_move_control.py` | 跨棋力的著手比對；執行序 3 至 5 的著手比對讀取此模組 |
| `choice_statistics.py` | 著手統計的 PCA 與高斯 PLDA（執行序 6 至 8） |
| `corner_early_fusion.py` | 角部罕見定式 BM25 與序盤 SGF 融合（執行序 11 至 13） |
| `conditional_opening_tree.py` | 條件式序盤樹的核迴歸，含 D4 對稱 |
| `context_vlad.py` | 局面與著手 VLAD 超向量（執行序 14、15） |
| `choice_fisher.py` | 16 群著手的 Fisher 向量（執行序 16、17） |
| `nonlinear_normalization.py` | 非線性正規化與雙通道 VLAD（執行序 18、19） |
| `expert_vlad_fisher.py` | 9D 著手的 VLAD 與 Fisher 向量；與 `query_count_plda.py` 共同產生執行序 20、21、24 至 26 |
| `query_count_plda.py` | 依題目盤數調整的 PLDA，見 `expert_vlad_fisher.py` |
| `opening_choice_split.py` | 全盤布局 TF-IDF 與著手核表示（執行序 22、23） |
| `cross_color_dual_channel.py` | 跨棋色雙通道 PLDA（執行序 27、28） |
| `sgf_macro_fusion.py` | 全盤 SGF 統計按棋色標準化（執行序 29） |
| `covariance_matching.py` | 著手共變異比對；與 `multimodal_classifier.py` 共同產生執行序 30、32 |
| `expert_covariance.py` | 9D 著手的加權均值與雙共變異 PLDA（執行序 31） |
| `multimodal_classifier.py` | 多模態特徵的交叉熵分類，見 `covariance_matching.py` |
| `color_balanced_set_matching.py` | 黑白平衡的集合比對 |
| `orthogonal_shape.py` | 正交棋形特徵的比對 |
| `tuned_temporal_heads.py` | 微調時序 CNN 讀出的核迴歸 |
