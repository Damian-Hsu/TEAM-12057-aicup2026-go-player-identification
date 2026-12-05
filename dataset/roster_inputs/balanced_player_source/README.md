# 標準平衡 CNN 名單輸入

標準平衡時序 CNN 的 2,000 人來源名單輸入。名單生成器讀取這些檔案，依 [`models/training/roster_generation.json`](../../../models/training/roster_generation.json) 產生 50,000 盤訓練與 4,000 盤保留的有序名單。

| 檔案 | 內容 |
|---|---|
| `feature_availability.json` | 各棋局視角是否已有抽取特徵 |
| `source_order.json` | 來源棋局視角的原始順序 |
| `heldout_cohort.json` | 20,000 個保留候選棋局視角 |
| `heldout_split.npz` | 黑白保留局的切分 |
| `prior_cohort_1.json`～`prior_cohort_4.json` | 先前四份名單的棋局視角，依序共 22,000、15,480、9,600 與 8,000 筆 |
| `prior_public_layout.json`、`prior_private_layout.json` | 先前 Public、Private 開發池的參考與查詢配置 |

讀取者：[`tools/preprocessing/rosters/generate.py`](../../../tools/preprocessing/rosters/generate.py)、`clean_source_order.py`、`residual_source_roots.py`，以及 [`tools/training/`](../../../tools/training/README.md) 的標準 CNN 與正規化入口。
