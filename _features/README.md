# 特徵庫

歷史特徵從 Google Drive 按需下載到此目錄，可用 `tools.preprocessing.download_features()` 自動安裝，或依根目錄 README「下載權重與特徵」手動解壓。推論、名單生成與重訓也把中間結果寫在這裡。各特徵包的檔名、大小、SHA-256 與內含目錄記在 [`models/ensemble/feature_archives.json`](../models/ensemble/feature_archives.json)。

| 路徑 | 內容 | 來源 | 讀取者 |
|---|---|---|---|
| `index.sqlite`（含 `-shm`、`-wal`） | 特徵主索引：每份分片的配方、資料集、池別、盤 ID、棋色、手序與 SHA-256 | Drive `index.sqlite` | [`tools/features/index.py`](../tools/features/index.py)、`features.FeatureReader` |
| `library_index.json` | 各配方、資料集與池別的分片清單 | Drive `library_index.json` | 供閱讀 |
| `katago_teacher/` | KataGo Teacher 網路的逐手與盤級特徵，分 `training/`、`validation/`、`official/` | Drive `katago_teacher_*.tar`、`validation.tar` | 訓練與推論 |
| `katago_humansl_3k/`、`katago_humansl_9d/` | HumanSL 3K、9D 兩個棋力條件的特徵，同樣分三個資料集 | Drive `katago_humansl_*.tar`、`validation.tar` | 訓練與推論 |
| `replay/` | 依規則、資料集與池別整理的棋譜回放 | Drive `replay.tar` | 特徵抽取與統計分支 |
| `inference/` | 每次推論的分數與中間結果，按池分為 `pub/`、`priv/`、`pub2/`、`priv2/` | [`tools/pipeline.py`](../tools/pipeline.py) 在推論時寫入 | 主 Notebook 與比對報告 |
| `recovery/` | 名單、展開的輸入檔、下載暫存、容量估算與 Linux CPU 執行環境 | 名單生成、下載與推論前置步驟；重訓前置的名單、核對紀錄與集成擬合用的模擬分數 `statistical_ensemble/calibration_scores.npz` 由 GitHub Release `training-prerequisites.zip` 安裝 | 重訓與推論 |
| `validation/` | 程式遷移與數值核對的結構化紀錄 | 核對程式 | 驗收 |
| `audits/` | 名單、來源與歷史比較的核驗證據 | 核對程式 | 驗收 |

Public 與 Private 的特徵分開存放；同一盤棋的不同抽取配方各自入庫，每個使用端讀取自己的配方。執行日誌寫在根目錄 `_logs/`。
