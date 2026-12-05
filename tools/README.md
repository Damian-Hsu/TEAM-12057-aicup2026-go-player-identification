# 程式

資料處理、特徵抽取、訓練、驗證、推論與出檔的 Python 套件。兩本 Notebook 與命令列都透過子套件呼叫這些模組。

| 路徑 | 內容 |
|---|---|
| `__init__.py` | 套件根目錄與共用路徑（專案根目錄、`_features/`、`_training/` 等） |
| `pipeline.py` | 四池推論的各階段排程；`RunConfig` 選擇原提交或重訓資產，命令列與 Notebook 共用同一組階段 |
| `progress.py` | 互動執行時的單一進度條 |
| `storage.py` | 寫入大型檔案前預留磁碟空間 |
| `delivery_branches.py` | 讀取原提交的模型設定，產生 Notebook 中 Public2、Private2 的分支對照與示例 |
| [`preprocessing/`](preprocessing/README.md) | 下載官方資料、Release 資產與特徵庫；建立四池的題目、候選與模板軸；產生訓練名單 |
| [`features/`](features/README.md) | KataGo 逐手特徵抽取、特徵索引與歷史特徵匯入 |
| [`modeling/`](modeling/README.md) | 訓練與推論共用的模型定義與計分算式 |
| [`training/`](training/README.md) | 各家族的訓練、擬合與發布入口 |
| [`inference/`](inference/README.md) | 四池推論、集成、排名與寫出 CSV |
| [`validate/`](validate/README.md) | 特徵覆蓋、資產前置、CSV 合法性與逐題比對 |

處理順序：`preprocessing` 取得資料與名單 → `features` 抽取或讀取特徵 → `training` 產生權重與統計 → `inference` 推論並寫出 CSV → `validate` 檢查與比對。
