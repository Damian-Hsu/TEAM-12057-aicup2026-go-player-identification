# 來源殘差頭與係數

有序基礎中的來源殘差小頭、線性讀出係數與尺度統計。`.pt` 與 `.npz` 由 GitHub Release `model-weights.zip` 安裝，係數 JSON 隨 repo 提供。

| 檔案 | 內容 |
|---|---|
| `sourcehead__<家族>__<設定>_s<步數>.pt` | 來源殘差小頭，共 28 份；檔名依序為家族、設定與選定的更新步數，例如 `matched_pair_control`、`quality_skip_heads`、`residual_width_controls` |
| `strong_pair_residual__source_normalizer.npz` | 強配對殘差頭的輸入尺度 |
| `candidate_context_midrank__source_context_normalizer.npz` | 候選情境頭的輸入尺度 |
| `later6__*_coefficients.json` | 後段棋色門控、對局貝氏與白化著手讀出的線性係數 |
| `later6__color_gate_clip__source_gate_clip_before_AB.json` | 棋色門控的上下限 |
| `move_evidence__source_coefficients.json` | 著手證據讀出的來源係數 |

讀取者：[`tools/modeling/foundation_heads.py`](../../tools/modeling/foundation_heads.py)、`middle_refinements.py`、`residual_heads.py`；產生前段 23 項、容量相關 9 項及後段 7 項更新的各池分數。異色比較與舊版參考重抽共用的權重只存一份。
