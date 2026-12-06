# 圍棋棋手辨識專案

本專案讀取官方四池棋譜與已核對的歷史特徵，用原提交權重及配套擬合資產重新推論、聚合、集成與排名，產生 1,600 列 CSV。缺少歷史特徵時，程式列出缺少的池、分支與配方後停止。

專案提供資料處理、特徵抽取、訓練與預測程式，第三方可以除錯、重新訓練，並從原權重得到提交結果。驗收時實際跑完整流程，檢查 CSV 的欄位、題號、模板順序、各池候選，以及每題五名不重複，再按池別與 Q 和原提交 CSV 逐題比較有序 Top-5、Top-1、集合重疊與 SHA-256。

## 安裝與環境

主環境為 Python 3.12.14、PyTorch 2.14.1+cu130、NumPy 2.5.3；完整版本見 [pyproject.toml](pyproject.toml) 與 [uv.lock](uv.lock)。需要相容的 NVIDIA 驅動，參考 GPU 為 RTX 5060 Laptop 8 GB。

```powershell
uv sync --locked
```

GPU 是預設加速路徑，各分支的裝置、批次、精度與執行緒照原配方。原提交中，部分 CNN、配對 CNN 與主／輔關係分數用 Linux CPU 推論（Windows 透過 WSL），這些模型的訓練用 GPU；另一路關係 pair256 用 GPU BF16 推論。完整設定見[推論配方](models/neural/encoders.json)與[固定 CPU 數值環境](models/neural/reference_runtime.json)。

在 Linux x86-64／AVX512 環境準備 `uv`、GNU `as` 與 `ld`，切到此專案根目錄後執行：

```bash
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/_features/recovery/runtime/uv_cache"
export UV_PYTHON_INSTALL_DIR="$PWD/_features/recovery/runtime/python"
uv venv --python 3.12.14 --managed-python _features/recovery/runtime/linux_cpu
uv pip install --python _features/recovery/runtime/linux_cpu/bin/python --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r models/neural/cpu_reference_requirements.txt
```

回到主 Python 環境，核對實際 Linux 套件與數值庫的 SHA：

```powershell
.venv\Scripts\python.exe -m tools.inference.temporal_runtime --preflight
```

[CPU 套件清單](models/neural/cpu_reference_requirements.txt) 與 [MKL dispatch](tools/inference/mkl_vendor_dispatch.s) 保留原數值執行路徑。換機器後重建 venv。

### 兩種模式的硬體需求

| 模式 | GPU | 磁碟 |
|---|---|---|
| 原權重推論 | NVIDIA GPU 8 GB，實測環境為 RTX 5060 Laptop 8 GB | 空碟約 244 GB，另計 venv：歷史特徵 176.8 GB、Release 解開 1.1 GB、單輪推論增量 19.4 GiB，以及預設保留 40＋2 GiB |
| 完整重訓 | 棋盤編碼器與配對 CNN 的原訓練在 NVIDIA L4（24 GB）完成；配對 CNN 正式入口另核對 PyTorch 2.14.1+cu130 與 cuDNN 92800 | 推論所需空間之外，棋盤編碼器另需 384 MiB 存放 checkpoint |

### 運算環境

| 環境 | 硬體 | 軟體 | 用途 |
|---|---|---|---|
| GPU 筆電 | AMD Ryzen AI 9 HX 370、32 GB RAM、NVIDIA RTX 5060 Laptop 8 GB | Windows 11 25H2、Python 3.12.14、PyTorch 2.14.1+cu130、CUDA 13.0、cuDNN 9.24；WSL Linux CPU 環境為 PyTorch 2.14.1+cpu、NumPy 2.5.3 | 神經網路訓練、四池推論、卷積演算法對照；12/05 重新執行時，時序 CNN、配對 CNN 與關係模型的 CPU 分數經 WSL 計算 |
| CPU 主機 | Intel Core i5-11400、64 GB RAM | Ubuntu 24.04.5 LTS、Python 3.12.14、PyTorch 2.14.1+cpu、NumPy 2.5.3 | 原提交時深層時序 CNN、配對 CNN 與主關係模型的 CPU FP32 分數；HumanSL 棋手原型與抽樣著手均值編碼的 CPU FP32 訓練；棋譜回放與候選計分 |
| Google Colab | NVIDIA L4 | Python 3.13、PyTorch 2.11.0+cu130、CUDA 13.0 | KataGo Teacher 與 HumanSL 特徵抽取、配對 CNN 訓練 |

## 下載權重與特徵

原提交權重、官方測試資料與訓練前置檔從 GitHub Release 下載，歷史特徵從 Google Drive 下載。每個檔案下載後先以 SHA-256 核對，再解到指定位置。

### 權重、官方測試資料與訓練前置檔

GitHub Release [v1.0](https://github.com/Damian-Hsu/TEAM-12057-aicup2026-go-player-identification/releases/tag/v1.0) 有三個 ZIP。`tools.preprocessing.download_release_assets()` 依[發布檔清冊](models/ensemble/release_assets.json)下載，核對 ZIP 與各內含檔的位元組數和 SHA-256，再解到專案根目錄並回收 ZIP。本機已有相同檔案時直接沿用。權重包解到 `models/`，包含 KataGo 網路的授權全文 `models/extractors/KATAGO_NETWORK_LICENSE.txt`。測試資料包解到 `dataset/testing/`，訓練前置包解到 `_features/recovery/`。兩本 Notebook 都呼叫同一入口，也可單獨執行：

```powershell
.venv\Scripts\python.exe -c "from tools import preprocessing; preprocessing.download_release_assets()"
```

| 檔案 | 內容 | 大小 | SHA-256 |
|---|---|---:|---|
| `model-weights.zip` | 原提交權重、正規化統計、擬合資產與 KataGo 抽取網路，共 79 個檔 | 871.4 MB | `28e479f4ae0900b8a627b7059de5d27018c0502235ace88785cb67532677e56e` |
| `official-test-data.zip` | 官方四池棋譜、候選與提交模板，共 9 個檔 | 35.8 MB | `5bc4503c9802aa97f3c561992ce5fbf36ebd1c503576df2098382cb492aadfee` |
| `training-prerequisites.zip` | 來源名單、名單核對紀錄與集成擬合用的模擬分數，共 29 個檔，解開後 180.2 MB | 141.4 MB | `9e97a4ad9b32d5c6b20e2b98bdadee0d43dd70ee1fbc6dd0941dd0e4175223cc` |

#### 權重清單

正式推論載入下列權重。參數量以存檔中的模型參數元素計算；指數移動平均（EMA）只計提交使用的一份，訓練分類頭或溫度若保存在存檔中則一併計入；標準參考嵌入只計匯出的投影權重與偏差，正規化統計另列。檔名與雜湊登錄在[原提交資產清冊](models/assets.json)。

| 分支 | 權重檔 | 參數量 |
|---|---|---:|
| 標準平衡時序 CNN | `models/neural/temporal_balanced2000.pt` | 1,761,232 |
| 標準殘差時序 CNN | `models/neural/temporal_residual1000.pt` | 1,504,232 |
| 深層時序 CNN | `models/neural/temporal_deep50.pt` | 1,761,232 |
| 餘弦時序 CNN A | `models/neural/temporal_cosine_a.pt` | 1,761,232 |
| 餘弦時序 CNN B | `models/neural/temporal_cosine_b.pt` | 1,761,232 |
| 微調時序 CNN A | `models/neural/temporal_tuned_a.pt` | 1,761,232 |
| 微調時序 CNN B | `models/neural/temporal_tuned_b.pt` | 1,761,232 |
| 同棋力配對 CNN | `models/neural/paired_same_profile.pt` | 2,351,056 |
| 跨棋力配對 CNN | `models/neural/paired_cross_profile.pt` | 2,351,056 |
| 主關係 Transformer | `models/neural/relation_main.pt` | 1,291,395 |
| 輔關係 Transformer | `models/neural/relation_auxiliary.pt` | 1,291,395 |
| 條件式著手 GRU 第 1 折 | `models/neural/conditional_choice_fold_0.pt` | 118,573 |
| 條件式著手 GRU 第 2 折 | `models/neural/conditional_choice_fold_1.pt` | 118,573 |
| 標準參考嵌入 | `models/neural/reference_embedding.npz` | 590,080 |
| HumanSL 棋手原型 | `models/statistics/source_reference_embedding.pt` | 592,385 |
| 獨立 HumanSL 檢索 | `models/statistics/standalone_human_retrieval.pt` | 592,385 |
| 抽樣著手均值編碼 | `models/statistics/source_mean_encoder.pt` | 172,737 |
| 支持集修正 | `models/statistics/source_support_corrector.npz` | 321 |
| 棋盤編碼延伸 | `models/statistics/board_encoder_continuation.pt` | 3,361,536 |
| 棋盤編碼末期 | `models/statistics/board_encoder_final.pt` | 3,361,536 |

來源殘差頭的權重放在 `models/residual/`，檔名含選定的更新步數。參數量由各存檔的 `state` 張量計算，輸入尺度另外保存；異色比較與舊版參考重抽共用的權重只存一份。

#### 其他擬合資產

| 其他擬合資產 | 檔案位置 | 對應分支 |
|---|---|---|
| 三類來源散布 | `models/legacy/EL_all.npz`、`M_all.npz`、`MS.npz` | 舊題型早晚段、全盤及抽樣分布 PLDA。 |
| 通道正規化 | `models/neural/` 內的 `*_normalizer.npz` | Teacher、HumanSL、同／跨棋力配對及主／輔關係分支。 |
| 棋色／棋力共變異及品質尺度 | `models/statistics/source_color_covariance.npz`、`source_rank_covariances.npz`、`source_game_quality_normalizer.npz`、`source_pair_quality_normalizer.npz` | 棋力密度、棋局與配對品質。 |
| 來源子空間及棋形詞彙 | `models/statistics/` 的子空間檔與 `models/assets.json` 的棋形詞彙項 | Teacher、HumanSL、棋形、行為與棋盤編碼統計。 |
| 線性讀出、門控及統計係數 | `models/residual/` 的係數 JSON、`models/ensemble/statistical.json`、`models/ensemble/final.json` | 著手證據、白化與棋色修正、19 路加權及 32 項有序修正。 |

### 特徵

特徵放在 Google Drive 資料夾 [`go_player_identification_features/`](https://drive.google.com/drive/folders/1ZCSuzHpf4ors2llyoDkuYtIGA6pSgZuH)，包含 8 個不壓縮的 tar 檔，以及特徵主索引 `index.sqlite` 與特徵庫清單 `library_index.json`，合計 176.8 GB。各檔的位元組數、SHA-256 與內含目錄記錄在 [特徵包清單](models/ensemble/feature_archives.json)，下表大小以 GB（10⁹ 位元組）計。

| 檔案 | 內容 | 大小 | SHA-256 |
|---|---|---:|---|
| `replay.tar` | 與特徵配方對應的回放資料 | 0.6 GB | `5cbe4ea84f27e2ad4cdbd2b4e6083e24b29a3491e97af0060743f8bf453a7d95` |
| `validation.tar` | Teacher、HumanSL 3K、HumanSL 9D 三套特徵的 validation 子目錄（訓練資料驗證切分） | 7.5 GB | `34cd5b714fe5b0a62bc94e3bd19e5a72e0ee6b503c2ad5a382e21321e431990f` |
| `katago_teacher_training.tar` | Teacher 網路的訓練棋譜特徵 | 41.4 GB | `7ab8b4082c49b938e649fcb0124822704aa268df0e9a6abf16729627ccd2d0fe` |
| `katago_teacher_official.tar` | Teacher 網路的官方四池特徵 | 46.7 GB | `2f9c6df8194f8325dacaf55f519480845f5c4523ecd2f149bbc68a3ace06b1ca` |
| `katago_humansl_3k_training.tar` | HumanSL 3K 的訓練棋譜特徵 | 42.8 GB | `515e6ad01d943f4d78c14181a349f80fcc41c6a51a265e7727fcd10cf030212f` |
| `katago_humansl_3k_official.tar` | HumanSL 3K 的官方四池特徵 | 10.9 GB | `b5c3937fc6a7be963b6377facc0a5086288900624070bcb9d964d8d162f8b2a6` |
| `katago_humansl_9d_training.tar` | HumanSL 9D 的訓練棋譜特徵 | 17.2 GB | `1f822938aceca2d2ef8c542e0655b6aa515298a18c04f96898adc63e5d0c7cae` |
| `katago_humansl_9d_official.tar` | HumanSL 9D 的官方四池特徵 | 8.4 GB | `a280dcd77cb48e14fa89ff7a4256d5f4b8f05bd1cf9ec173eada87419da77b87` |
| `index.sqlite` | 特徵查找、覆蓋與來源的主索引 | 1.4 GB | `33930f46b72f8db0ff7a6802c2663fbea197f2048cf61fdacfc9eaedd9b35331` |
| `library_index.json` | 各配方、資料集與池別的分片清單 | 25 KB | `1b38375f03b9ca43fceac91a672f78722eeebf6d85bf865a11246a196a0ef143` |

#### 自動下載

`tools.preprocessing.download_features()` 從上述公開 Drive 資料夾逐包下載。每包先核對大小與 SHA-256，再解到 `_features/`；解完刪除 tar 並寫下完成紀錄，中斷後重跑會略過已完成的包。全部安裝約需 183 GB 可用空間，即 176.8 GB 特徵加上正在下載的單一 tar（不含系統保留空間）。全部裝好後自動執行 preflight；`_features/` 已有完整特徵庫時直接沿用。`main.ipynb` 重新計算前會先呼叫此函式，也可單獨執行：

```powershell
.venv\Scripts\python.exe -c "from tools import preprocessing; preprocessing.download_features()"
```

只想檢視部分特徵時，以 `packages` 傳入[特徵包清單](models/ensemble/feature_archives.json)的鍵名（例如 `('replay',)`），並以 `features_dir` 指定另一個資料夾。這個模式會核對所選套件的大小與 SHA-256。整庫 preflight 由完整安裝模式執行。

#### 手動下載

以 `replay.tar` 為例，先核對 SHA-256，輸出的 Hash 應與表中的值相同（不分大小寫）：

```powershell
Get-FileHash replay.tar -Algorithm SHA256
```

再解到 `_features/`：

```powershell
tar -xf replay.tar -C _features
```

其餘七個 tar 依同樣方式處理；`index.sqlite` 與 `library_index.json` 直接放在 `_features/`。全部就緒後，以下列命令核對主索引與資產：

```powershell
.venv\Scripts\python.exe -c "from tools.inference import delivery; print(delivery.preflight())"
```

## Notebook 與命令列執行

在命令列執行完整推論：

```powershell
.venv\Scripts\python.exe -c "from tools.inference import delivery; delivery.run_delivery()"
```

每次執行建立獨立推論目錄與新 CSV，預設輸出 `_submissions/submitted_<時間>_<識別碼>.csv`，同目錄保存 `.comparison.json`。也可指定新的輸出路徑與參考檔：

```powershell
.venv\Scripts\python.exe -c "from pathlib import Path; from tools.inference import delivery; delivery.run_delivery(output=Path('_submissions/review_run.csv'), reference_csv=Path('submission/S045_submission_V2.csv'))"
```

| 閱讀入口 | 可沿著一筆資料查看的內容 |
|---|---|
| [四個官方池的推論與提交](main.ipynb) | 在 [Public1](main.ipynb#public1) 與 [Private1](main.ipynb#private1) 查看每位候選 100 盤參考棋譜如何支持每題的前五名。在 [Public2](main.ipynb#public2) 與 [Private2](main.ipynb#private2) 查看每盤分數如何彙成一題、三份百人名單選到哪些棋手，以及容量分派改變哪一名。最後依模板寫檔並[逐題對照](main.ipynb#submission)。 |
| [訓練、抽樣與特徵](training_and_features.ipynb) | 從[一盤 SGF 的選樣](training_and_features.ipynb#sampling)看訓練與保留局的差別，再看棋盤平均與實際落點的數值分布。[各模型的訓練與擬合](training_and_features.ipynb#training)包含實盤更新、已完成的 GPU 訓練曲線、選點和權重用途。末段用八個開發盤組的實測效用解釋集成選擇。 |

選用本專案 kernel 後，主 Notebook **Run All** 以[原提交資產清冊](models/assets.json)和已索引的特徵庫 `_features/index.sqlite`重新計算一輪；Notebook 與命令列共用[推論入口](tools/inference/delivery.py)與[分池調度](tools/pipeline.py)。比對檔為[原提交檔](submission/README.md) `submission/S045_submission_V2.csv`，Notebook 預設讀取此檔，命令列以 `reference_csv` 參數指定，兩者都在新 CSV 寫出後讀取。

主 Notebook 的圖、分數與逐題比較來自同一輪推論；保有該輪快照時，把設定格的 `READ_COMPLETED_RUN` 設為 `True` 可重算圖表。

訓練 Notebook 預設在 12 盤訓練局上做九次梯度更新，每輪用另外六盤評量，權重只留在記憶體。設定 `RUN_TARGETS` 後執行對應家族的儲存格，即可跑完整配方（[完整訓練工作流](tools/training/workflow.py)）。

兩個入口預設 `TRAIN_FROM_SCRATCH=False`；設為 `True` 會從頭重建全部模型；缺少必要資料時，入口會說明缺少的檔案後停止。

同一輪中，相同的 3K／9D 原始特徵展開檔逐盤核對主 SQLite 後，以 hardlink 共用，不重複寫入。

互動終端與 Notebook 只顯示一條進度條；輸出重定向時只記錄階段完成與必要日誌。執行前估算展開輸入、工作輸出與系統保留空間；空間不足時保留已完成的階段並停止。

`preflight()` 與實際寫入用相同的容量規則：本資料新增約 19.4 GiB，加上預設保留量 40＋2 GiB，約需 61.4 GiB 可用空間。CSV 通過合法性檢查、最後一個讀取者完成後，[cleanup](tools/inference/cleanup.py) 逐檔刪除清單上的展開輸入檔；中途失敗時保留快取以便續跑。

## 主要模組的輸入與輸出

每個階段只讀上一階段寫進底線資料夾的檔案；缺少輸入時報錯，並說明要先跑哪一階段。

| 階段 | 主要入口 | 輸入 | 輸出 |
|---|---|---|---|
| 資料前處理 | [`preprocessing.download_training()`](tools/preprocessing/__init__.py)、`preprocessing.prepare()` | 官方 v1.1 訓練壓縮檔；`dataset/testing/` 的四池棋譜、候選與提交模板 | `_training/` 的訓練棋譜與名單；四池與訓練棋局登錄到 `_features/index.sqlite` |
| 名單 | [`preprocessing.generate_rosters()`](tools/preprocessing/rosters/__init__.py) | 原始 SGF、版本化 availability metadata、[名單設定](models/training/roster_generation.json) | 各訓練家族的有序名單 |
| 特徵抽取 | [`features.extract(extractors, dataset, pool)`](tools/features/__init__.py) | 已登錄的棋局；`models/extractors/` 的 KataGo 權重 | `_features/` 各配方的逐手與盤級特徵，登錄到主索引；讀取用 `features.FeatureReader(配方)` |
| 訓練與擬合 | [`training.workflow.preflight()`](tools/training/workflow.py)、`rebuild_models(targets=...)` | 主索引中的特徵、名單、[訓練 catalog](models/training/catalog.json) 與各家族設定檔 | `models/retrained/` 的權重、正規化統計、係數與訓練紀錄 |
| 推論、聚合與集成 | [`inference.delivery.prepare_delivery()`](tools/inference/delivery.py)、`run_delivery()`；由 [Pipeline](tools/pipeline.py) 分池調度 | 原提交權重（[資產清冊](models/assets.json)）或 `models/retrained/`；主索引中的四池特徵 | `_features/inference/` 每次推論的分數與中間結果 |
| 出檔與比對 | [submission](tools/inference/submission.py)、[validate](tools/validate/__init__.py) | 集成排名；選用的原提交 CSV | `_submissions/*.csv` 與同名 `.comparison.json` |

模型定義與計分元件放在 [modeling](tools/modeling/__init__.py)，訓練與推論共用。

## 資料與目錄

| 路徑 | 內容 |
|---|---|
| `dataset/testing/` | 官方四池棋譜、候選與提交模板，永久保留 |
| `submission/` | 競賽實際上傳的原提交檔與比對報告，見[說明](submission/README.md) |
| `models/` | 以功能命名的原提交權重、配套統計、版本化上游依賴與設定 |
| `tools/` | 正式前處理、抽取、訓練、驗證、推論、聚合與集成程式 |
| `models/retrained/` | 新重建的權重、統計及訓練紀錄 |

底線開頭的目錄由程式下載或產生，不進 git。特徵包由 `tools.preprocessing.download_features()` 從 Drive 安裝到 `_features/`，各包的檔名、大小、SHA-256 與內含目錄記在[特徵包清冊](models/ensemble/feature_archives.json)。

| 路徑 | 內容 | 來源 |
|---|---|---|
| `_features/index.sqlite`（含 `-shm`、`-wal`） | 特徵主索引：每份分片的配方、資料集、池別、盤 ID、棋色、手序與 SHA-256，由 [index](tools/features/index.py) 與 `features.FeatureReader` 讀取 | Drive `index.sqlite` |
| `_features/library_index.json` | 各配方、資料集與池別的分片清單 | Drive `library_index.json` |
| `_features/katago_teacher/` | Teacher 網路的逐手與盤級特徵，分 `training/`、`validation/`、`official/` | Drive `katago_teacher_*.tar`、`validation.tar` |
| `_features/katago_humansl_3k/`、`katago_humansl_9d/` | HumanSL 3K、9D 兩個棋力條件的特徵，同樣分三個資料集 | Drive `katago_humansl_*.tar`、`validation.tar` |
| `_features/replay/` | 依規則、資料集與池別整理的棋譜回放 | Drive `replay.tar` |
| `_features/inference/` | 每次推論的分數與中間結果，按池分為 `pub/`、`priv/`、`pub2/`、`priv2/` | [Pipeline](tools/pipeline.py) 推論時寫入 |
| `_features/recovery/` | 名單、展開的輸入檔、下載暫存與容量估算；重訓前置的名單、核對紀錄與集成擬合用的模擬分數 | 名單生成與推論前置步驟；Release `training-prerequisites.zip` |
| `_features/validation/`、`audits/` | 驗證輸出與核對紀錄 | 核對程式 |
| `_training/` | 官方 v1.1 訓練資料與名單，獨立重訓時使用 | `preprocessing.download_training()` |
| `_submissions/` | 每次推論的 1,600 題 CSV（預設 `submitted_<時間>_<識別碼>.csv`，可由 `run_delivery(output=...)` 指定）與同名 `.comparison.json`（合法性檢查；指定參考檔時另含按池與 Q 的逐題比較） | [submission](tools/inference/submission.py)、[validate](tools/validate/submission.py) |
| `_logs/` | 執行日誌 | 各入口 |

特徵依「抽取器 → 訓練／驗證／官方 → 池別」分類，Public 與 Private 分開存放。同一盤棋的不同抽取配方分別入庫，每個使用端讀自己的配方。歷史匯入保留原始來源、SHA、SGF／棋色／逐手軸與未知欄位。

已核實的名單以兩種 hash 識別棋譜：原始 v1.1 SGF 的 hash，以及移除根節點 HD 後的 hash。訓練資料的下載與處理入口為 [preprocessing](tools/preprocessing/__init__.py) 與 [dataset.py](tools/preprocessing/dataset.py)。

特徵抽取使用兩個凍結的外部網路。Teacher 使用 `kata1-b18c384nbt-s9131461376-d4087399203`，抽取器讀取 `models/extractors/katago_b18c384_teacher.ckpt`。[KataGo 官方網路清單](https://katagotraining.org/networks/) · [訓練權重下載](https://media.katagotraining.org/uploaded/networks/zips/kata1/kata1-b18c384nbt-s9131461376-d4087399203.zip)

HumanSL 的上游版本為 `b18c384nbt-humanv0`，3K 與 9D 是同一模型的兩個棋力條件。抽取器讀取隨案的精簡版 `models/extractors/katago_humansl_b18c384_v0.ckpt`，內含模型設定、原始權重與 SWA 權重。官方下載的是完整 checkpoint，直接替換隨案檔會因 SHA-256 不符而停止。[KataGo 官方模型頁](https://katagotraining.org/extra_networks/#human-trained-networks) · [PyTorch 權重下載](https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt)

兩個上游網路皆採 KataGo Neural Network License（MIT 形式，Copyright 2026 David J Wu），授權全文隨權重放在 [KATAGO_NETWORK_LICENSE.txt](models/extractors/KATAGO_NETWORK_LICENSE.txt)。抽取器讀取的檔名與 SHA-256 記在原始碼中。[權重授權](https://katagotraining.org/network_license/) · [抽取器與 SHA-256](tools/features/katago.py)

訓練 Notebook 需要 `_training/train_*.csv`，在專案環境執行下列命令取得官方 v1.1 棋譜。已有官方壓縮檔時，將其路徑傳給 `download_training(archive=...)`。

```powershell
.venv\Scripts\python.exe -c "from tools.preprocessing import download_training; print(download_training())"
```

## 四池推論與原配方

新題型的 Q 是每題查詢盤數。Public1／Private1 與 Public2／Private2 分開擬合同池讀出與計分，最後依官方模板合併排名。開發盤組 A、B 的效用用於選擇權重存檔與集成設定。

| 範圍 | 正式入口與必要來源 |
|---|---|
| Public1／Private1 | 各有 400 位候選 × 100 盤參考，以及 400 題共 5,000 盤查詢。盤級 EL／M／MS、序盤前綴比對與 Log-Sinkhorn 在池內計算。[原題型計分](tools/inference/legacy.py) |
| Public2／Private2 | 各有 600 位候選 × 10 盤參考，以及 400 題共 1,100 盤查詢。時序 CNN、配對 CNN、關係 Transformer 與條件式著手 GRU 各讀其配方。[神經推論](tools/inference/neural.py)、[分支、權重與候選分派對照](tools/delivery_branches.py) |
| 參考著手與檢索 | [reference_moves](tools/inference/reference_moves.py)、[selected](tools/inference/selected.py)，依 question ID／candidate ID 與原 shortlist 對齊 |
| 統計證據 | [evidence](tools/inference/evidence.py)，原盤級聚合、policy-centered 特徵與獨立的 [moveset 輸入](tools/inference/evidence_moves.py) 分開 |
| 有序集成 | [foundation](tools/inference/foundation.py)、[ensemble](tools/inference/ensemble.py)，[最終設定](models/ensemble/final.json) |
| CSV | [submission](tools/inference/submission.py) 保留容量限制後的 Top-5 |

TF32、BF16／FP32、批次與候選讀出執行緒照各自配方。原標準 CNN 啟用 cuDNN benchmark，自動選擇的演算法可能讓重跑的 logits 略有差異，參考盤分類器重新擬合時會放大這個差異。

### 舊題型計分

三類盤級特徵（早晚段均值 EL、全盤均值 M、抽樣局面分布 MS）各自合併來源與同池參考盤的類內、類間共變異，擬合線性判別分析（LDA），白化後保留 128 維。計分採 Ioffe（2006）的機率式線性判別分析（PLDA）：白化後，潛在棋手向量服從零均值、對角共變異的高斯分布；同一棋手的盤組均值以該向量為中心，條件共變異為單位矩陣除以盤數。模型以候選人的參考盤均值推得棋手後驗分布，再評估查詢盤組的預測對數密度。

各路分數逐題標準化後加權相加。序盤比對取前 30 手，先以棋盤對稱統一方向，再以反文件頻率（IDF）提高池內少見的相同前綴權重。合成分數經池內 Log-Sinkhorn 行列平衡後，依分數取前五名。

### 新題型模型

七支時序 CNN 沿己方手序編碼，兩支讀 Teacher 特徵，五支讀 HumanSL 3K 特徵。各支都用 256 通道、殘差上下文及三段注意力池化，先輸出已知棋手類別（2,000 或 1,000 類）的 logits，再以本池有標籤的參考盤擬合候選讀出層。以平衡 CNN 為例，2,000 類 logits 投影至 128 維，再與依棋色乘上正負 0.5 的投影串接，組成 256 維表示。每題分數為各查詢盤分數的平均。

配對 CNN 分別合併 3K／3K 與 3K／9D 特徵。主、輔關係模型以 Transformer 注意力配對整組參考盤與查詢盤：旋轉位置編碼（RoPE）標記手序，盤內編碼後以一次交叉注意力，由可學習向量讀出盤級表示。條件式著手 GRU 取每盤前 50 個己方著手，兩折模型各自標準化分數後取平均。

棋盤編碼器的延伸版與末期版共用架構。每版含 1,511,424 個訓練分類參數，正式推論擷取盤級向量的編碼器有 1,850,112 個參數。標準參考讀出的來源棋手分類頭只在訓練時使用，正式推論只讀匯出的投影。HumanSL 棋手原型與獨立檢索各有自己的投影權重；兩者都先對參考盤與查詢盤分別取平均並正規化，再以棋手原型和查詢向量的餘弦相似度計分。棋手原型的分數進入統計加權集成，獨立檢索以分數選出每題前 100 位候選。

### 集成與排名

統計集成結合序盤、局部棋形、行為、神經特徵與著手近鄰等 19 路訊號。其中 13 路盤級證據先與棋手原型組成加權短名單，其餘 5 路著手證據再與這 14 路一起進入最終統計集成；新題型兩池共用的無量綱係數在[統計集成設定](models/ensemble/statistical.json)。三路提名各選出前 100 人，供著手細比對。

新題型的集成依 Q 選分支與權重。有序基礎先按 Q 組合標準與餘弦 CNN、參考著手、統計集成、關係輔助、條件式著手 GRU 與棋力密度，再執行前段 23 項、容量相關 9 項及後段 7 項更新。小型修正頭以來源棋手的配對資料學習分數殘差，讀取關係表示、著手證據、候選情境及品質特徵；對照頭分別改變正則化、抽樣方式或是否提供品質及棋色訊號。各頭的適用 Q 與係數固定後套用到官方池。

接著依執行序在 Public2、Private2 分別套用 32 項有序修正。一般規則將前一步分數與本步訊號各自逐題標準化，再按係數相加；執行序 3 另扣除 0.07 倍的參考著手長度標準分數，執行序 9 使用與餘弦 A 的分差，執行序 14 以同題己方著手數 H 縮放係數。各項的輸入、讀出、Q 與係數在[最終設定](models/ensemble/final.json)，讀取的特徵在[交付特徵清單](models/ensemble/delivery_features.json)。

各項修正與程式的對應見下表，執行序與報告表 6 相同。執行序、Q 與係數取自[最終設定](models/ensemble/final.json)的 `rules`；各項讀取的特徵列在[交付特徵清單](models/ensemble/delivery_features.json)的 `selected_features`，執行清單為 [selected.py](tools/inference/selected.py) 的 `JOBS`。設定段指 [producer_intakes.json](models/ensemble/producer_intakes.json) 中該函式讀取的段落。每項的分數寫入各池 `selected/scores.npz`，鍵名即下表的輸出鍵。

| 執行序 | Q | 係數 | 產生函式 | 設定段 | 輸入 | 輸出鍵 |
|---:|---:|---:|---|---|---|---|
| 1 | 1 | −0.01 | [`produce_paired_profile_gplda`](tools/modeling/selected_producers.py) | — | 3K＋3K logits | `paired_logits_gplda_q1` |
| 2 | 2 | 0.1 | [`produce_paired_profile_gplda`](tools/modeling/selected_producers.py) | — | 3K＋3K logits | `paired_logits_hellinger_q2` |
| 3 | 3 | 0.2 | [`produce`](tools/modeling/move_matching.py) | — | 獨立檢索前 100、3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `context_conditioned_move_matching_q3` |
| 4 | 2 | 0.05 | [`produce`](tools/modeling/move_matching.py) | — | 獨立檢索前 100、3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `reverse_reference_game_matching_q2` |
| 5 | 3 | 0.08 | [`produce`](tools/modeling/move_matching.py) | — | 獨立檢索前 100、3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `forward_query_game_matching_q3` |
| 6 | 1 | 0.02 | [`produce_choice_statistics`](tools/modeling/selected_producers.py) | `choice_statistics` | 3K 著手 logp、3K 策略殘差 384 維 | `surprisal_stratified_choice_ce_q1` |
| 7 | 2 | −0.05 | [`produce_choice_statistics`](tools/modeling/selected_producers.py) | `choice_statistics` | 3K 策略殘差 384 維 | `phase_stratified_choice_gplda_q2` |
| 8 | 3 | 0.08 | [`produce_choice_statistics`](tools/modeling/selected_producers.py) | `choice_statistics` | 3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `choice_supervector_gplda_q3` |
| 9 | 1 | 0.5 | [`produce_tuned_temporal_readouts`](tools/modeling/selected_producers.py) | — | 微調 A logits | `temporal_cnn_residual_q1` |
| 10 | 2 | 0.06 | [`produce_tuned_temporal_readouts`](tools/modeling/selected_producers.py) | — | 微調 B logits | `temporal_cnn_additive_q2` |
| 11 | 1 | 0.02 | [`produce_corner_early_fusion`](tools/modeling/selected_producers.py) | `corner_early_fusion` | SGF 角部序列 | `rare_corner_sequence_bm25_q1` |
| 12 | 2 | 0.02 | [`produce_corner_early_fusion`](tools/modeling/selected_producers.py) | `corner_early_fusion` | 3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維、SGF 序盤序列 | `sgf_choice_early_fusion_gplda_q2` |
| 13 | 3 | −0.05 | [`produce_corner_early_fusion`](tools/modeling/selected_producers.py) | `corner_early_fusion` | 3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `choice_supervector_ce_correction_q3` |
| 14 | 1 | 0.2 × min(1, H/128) | [`produce_context_vlad`](tools/modeling/selected_producers.py) | `context_vlad` | 3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `wide_context_vlad_gplda_q1` |
| 15 | 2 | −0.02 | [`produce_context_vlad`](tools/modeling/selected_producers.py) | `context_vlad` | 3K 著手 logp、3K 逐手 768 維 | `context_occupancy_ce_correction_q2` |
| 16 | 1 | 0.02 | [`produce_choice_fisher`](tools/modeling/selected_producers.py) | `choice_fisher` | 3K 著手 logp、3K 策略殘差 384 維 | `choice_fisher_vector_gplda_q1` |
| 17 | 3 | 0.04 | [`produce_choice_fisher`](tools/modeling/selected_producers.py) | `choice_fisher` | 3K 著手 logp、3K 策略殘差 384 維 | `choice_fisher_vector_gplda_q3` |
| 18 | 2 | −0.05 | [`produce_nonlinear_normalization`](tools/modeling/selected_producers.py) | `nonlinear_normalization` | 3K＋3K logits | `cnn_reference_ce_adaptive_normalization_correction_q2` |
| 19 | 3 | −0.05 | [`produce_nonlinear_normalization`](tools/modeling/selected_producers.py) | `nonlinear_normalization` | 3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `dual_vlad_rbf_normalization_correction_q3` |
| 20 | 1 | 0.01 | [`produce_expert_vlad_fisher_query_count_plda`](tools/modeling/selected_producers.py) | `expert_vlad_fisher` | 9D 策略五項統計、9D 策略殘差 384 維、9D 逐手 768 維 | `expert_choice_vlad_gplda_q1` |
| 21 | 2 | 0.03 | [`produce_expert_vlad_fisher_query_count_plda`](tools/modeling/selected_producers.py) | `expert_vlad_fisher` | 3K 著手 logp、9D 策略五項統計 | `expert_behavior_dynamics_gplda_q2` |
| 22 | 3 | 0.02 | [`produce_opening_choice_split`](tools/modeling/selected_producers.py) | — | SGF 全盤布局 | `whole_board_opening_tfidf_gplda_q3` |
| 23 | 5 | 0.15 | [`produce_opening_choice_split`](tools/modeling/selected_producers.py) | — | 3K 著手 logp、3K 策略殘差 384 維 | `choice_kernel_gplda_q5` |
| 24 | 1 | 0.03 | [`produce_expert_vlad_fisher_query_count_plda`](tools/modeling/selected_producers.py) | `expert_vlad_fisher` | 9D 策略五項統計、9D 策略殘差 384 維、9D 逐手 768 維 | `length_weighted_choice_bayes_plda_q1` |
| 25 | 3 | 0.05 | [`produce_expert_vlad_fisher_query_count_plda`](tools/modeling/selected_producers.py) | `expert_vlad_fisher` | 9D 策略五項統計、9D 策略殘差 384 維、9D 逐手 768 維 | `choice_lda_cosine_score_mean_q3` |
| 26 | 5 | 0.05 | [`produce_expert_vlad_fisher_query_count_plda`](tools/modeling/selected_producers.py) | `expert_vlad_fisher` | 9D 策略五項統計、9D 策略殘差 384 維、9D 逐手 768 維 | `query_aware_choice_bayes_plda_q5` |
| 27 | 1 | 0.01 | [`produce_cross_color_dual_channel`](tools/modeling/selected_producers.py) | — | 3K＋9D logits、3K＋3K logits、棋色 | `paired_policy_cnn_cross_color_subspace_q1` |
| 28 | 3 | 0.08 | [`produce_cross_color_dual_channel`](tools/modeling/selected_producers.py) | — | 雙通道 VLAD、棋色 | `dual_vlad_within_color_plda_q3` |
| 29 | 1 | 0.01 | [`produce_sgf_macro_fusion`](tools/modeling/selected_producers.py) | — | SGF 全盤統計 | `sgf_macro_board_ce_q1` |
| 30 | 1 | 0.05 | [`produce_covariance_matching_multimodal_classifier`](tools/modeling/selected_producers.py) | `covariance_matching` | 3K 著手 logp、3K 策略殘差 384 維 | `choice_diagonal_covariance_bayes_plda_q1` |
| 31 | 1 | 0.03 | [`produce_expert_covariance`](tools/modeling/selected_producers.py) | — | 9D 策略五項統計、9D 策略殘差 384 維 | `expert_choice_mean_bayes_plda_q1` |
| 32 | 1 | 0.03 | [`produce_covariance_matching_multimodal_classifier`](tools/modeling/selected_producers.py) | `covariance_matching` | 3K 著手 logp、3K 策略殘差 384 維、3K 逐手 768 維 | `joint_multimodal_ce_q1` |

修正後分數減去輔關係對照分數得到 Δ，兩項都先逐題標準化；最終分數為校正後主基準加上 0.2 × Δ。Public2、Private2 分別以整池的加權前五名分數作為指派目標，每位棋手最多取得兩個第一名，第二至第五名依各題分數補齊。

## 重訓與驗證

### 集中設定與 preflight

[訓練 catalog](models/training/catalog.json) 是功能名稱、訓練／擬合入口與來源的索引。[workflow](tools/training/workflow.py) 依依賴順序安排重建。以下命令列出每項資產的訓練入口、所需資料與本機是否具備：

```powershell
.venv\Scripts\python.exe -c "from tools.inference import delivery; print(delivery.preflight(train_from_scratch=True))"
```

2026-12-05 檢查時，96 項提交資產都有訓練或擬合程式，也都已實際執行並讀回輸出：34 項登記為重訓資產，其餘 62 項在隔離環境執行並讀回，其中部分使用訓練中途的 EMA 權重。各家族的狀態如下：

| 家族 | 提交資產 | 已登記重訓資產 | 從公開材料重建時需先備妥 |
|---|---:|---:|---|
| 舊題型計分 | 3 | 3 | — |
| 時序 CNN | 7 | 7 | 深層時序名單 `_features/recovery/rosters/deep_sequence_roster/`（`roster.parquet`、`receipt.json`，5.3 MB，可由程式產生）；標準殘差 CNN 的來源名單 `standard_residual_source/`（4 個檔，12.9 MB，已在隔離環境重建） |
| 配對 CNN | 2 | 0 | 深層時序名單（同上） |
| 關係 Transformer | 2 | 0 | — |
| 條件式著手 GRU | 2 | 0 | — |
| 來源讀出 | 1 | 0 | — |
| 來源表示 | 5 | 3 | 抽樣著手均值編碼讀取訓練前置包中的 `_features/recovery/historical_sampled_mean_import/inputs/intake.json` 與下方生成的原始棋譜目錄 |
| 來源係數 | 7 | 2 | — |
| 來源統計 | 38 | 19 | — |
| 殘差小頭 | 29 | 0 | — |

從專案根目錄準備 10 份官方 v1.1 訓練檔，再生成各家族共用的原始棋譜目錄。第一次重訓前執行一次即可。輸出的 `catalog.parquet` 含 1,000,000 列，大小為 157,584,950 bytes，SHA-256 為 `bc641387666f8cc74c5b6211ed0835a26484a2f2c977efa6c4a1ce2415e08a1f`。

```powershell
.venv\Scripts\python.exe -c "from tools import preprocessing; preprocessing.download_training()"
.venv\Scripts\python.exe -m tools.preprocessing.rosters.raw_catalog --execute --output _features/recovery/rosters/raw_catalog
```

候選情境的兩份 normalizer 需要重訓後的輔關係模型（`relation_auxiliary`）EMA 權重。Smoke 測試用少量真實或合成資料檢查訓練步進與續跑。完整重訓前，另核對主庫覆蓋、種子、排程、精度、父模型與容量。

#### 擬合統計集成與候選短名單

訓練前置包提供 400 題 × 600 候選 × 19 通道的有標籤來源模擬分數。程式按答案棋手分五折評估，再用全池擬合 19 路集成與 14 路短名單各自的非負係數。訓練 Notebook 與下列命令共用同一入口，輸出寫入 `models/retrained/statistical_ensemble/statistical.json`。

```powershell
.venv\Scripts\python.exe -m tools.training.workflow --statistical-scores _features/recovery/statistical_ensemble/calibration_scores.npz
```

模擬分數封存時由 FP64 轉存為 FP32。用這份分數重新擬合，19 路和 14 路與提交係數的最大絕對差分別為 `8.52×10⁻⁸` 與 `1.30×10⁻⁶`。

主 Notebook 的 `STATISTICAL_COEFFICIENTS` 預設為 `submitted`，使用[提交設定](models/ensemble/statistical.json)。在訓練本啟用 `FIT_STATISTICAL_ENSEMBLE` 並產生配方後，可選 `retrained` 同時切換 19 路集成與 14 路短名單，執行紀錄會記下所用係數檔與 SHA-256。

訓練 Notebook 按十個家族，逐項說明全部 96 份提交資產，包括權重、正規化、子空間與係數；每項都列出來源、擬合目標、排程、選點、提交檔與下游用途。各項目前的執行狀態可由上面的 preflight 命令列出，每次發布另有訓練紀錄。棋盤編碼器的三段訓練另附原始設定、評量歷史與父權重 SHA；來源小頭與殘差係數則附各家族的原程式與紀錄 SHA-256。[逐項配方](tools/training/notebook_methods.py) · [棋盤編碼器訓練鏈](models/training/board_encoder_history.json) · [來源小頭與係數的歷史配方](models/training/source_head_methods.json)

[交付特徵清單](models/ensemble/delivery_features.json) 的 `selected_features` 列出題型 2 的 32 項有序修正各自讀取的特徵；`archive_scopes` 與 `archive_metadata` 列出特徵包涵蓋的範圍（三種 KataGo 特徵的 training／official／validation，以及 replay）和兩個索引檔。

### 七份 CNN 配方

七支都用批次 40 與原 AdamW／cosine 排程，optimizer、學習率、正規化、遮罩與選點以設定檔為準。兩支標準分支用 Teacher，其他五支用 HumanSL 3K raw768。

時序 CNN 以一盤為樣本，用來源棋手交叉熵更新參數。兩層一維卷積（核寬 3）後接 LayerNorm、ReLU 及盤尾遮罩，再以 GELU 殘差路徑擴大時序脈絡；全盤平均與三段注意力池化同時保留整局與各盤段特徵。批次依既定盤序組成，先正規化有效手序，再補齊批內棋局長度並遮罩。餘弦頭把向量與類別權重各自正規化，分數尺度為 32；對應變體在計算交叉熵前對正類套用角度間隔。四支衍生模型以深層模型的權重初始化；兩支微調模型在 32 組設定中依 A/B 效用分別為 Q=1、Q=2 選型。

| 功能名／設定 | 名單、種子 | 學習率／排程、選點 | CLI 與訓練入口 |
|---|---|---|---|
| [temporal_balanced2000](models/training/temporal_balanced2000_gpu.json) | 50,000 訓練＋4,000 保留；seed 10935 | 0.001→0.00015，排程總長 37,500 步；依保留集 Top-1 選第 15 epoch（第 18,750 步） | [cnn_gpu](tools/training/cnn_gpu.py)，`python -m tools.training.cnn_workflow --asset temporal_balanced2000 --execute` |
| [temporal_residual1000 原提交](models/training/temporal_residual1000_submitted.json)／[GPU 重訓設定](models/training/temporal_residual1000_gpu.json) | 39,761 訓練＋2,000 保留；seed 10935，固定外部排程 | 0.001→0.00015，12,500 步。原提交取最後一步（第 12,500 步）；後來的 GPU 重訓按保留盤 Top-1 選第 10,625 步 | [cnn_workflow](tools/training/cnn_workflow.py)，同上改 asset |
| [temporal_deep50](models/training/temporal_deep50_gpu.json) | 96,229 訓練＋4,000 保留；seed 20261531 | 0.001→0.00015，36,075 步；取最後一步 | [cnn_gpu](tools/training/cnn_gpu.py)，同上改 asset |
| [temporal_cosine_a](models/training/temporal_cosine_a.json) | 同深層名單；模型 seed 20261119，排程 seed 20261702 | 0.0001→0.00001，36,075 步；取最後一步 | [cnn_derived](tools/training/cnn_derived.py)，`python -m tools.training.cnn_derived_workflow --asset temporal_cosine_a --execute` |
| [temporal_cosine_b](models/training/temporal_cosine_b.json) | 同深層名單；模型 seed 20261120，排程 seed 20261703 | 同 cosine_a，36,075 步；取最後一步 | [cnn_derived_workflow](tools/training/cnn_derived_workflow.py)，同上改 asset |
| [temporal_tuned_a](models/training/temporal_tuned_a.json) | 同深層名單；seed 20261122 | 原提交採搜尋編號 9 的第 10 輪（24,050 步），供 Q=1 使用；cosine 週期 36,075 步 | 同 derived 入口改 asset |
| [temporal_tuned_b](models/training/temporal_tuned_b.json) | 同深層名單；seed 20261122 | 32 組 Optuna 搜尋的編號 14，依 A/B 選第 10 輪（24,050 步），供 Q=2 使用；cosine 週期 36,075 步 | 同 derived 入口改 asset |

原提交的四支 derived 模型從原 `temporal_deep50` 權重初始化；重訓入口以新發布的 `temporal_deep50` 為父模型，訓練批次依盤號、棋色與標籤逐批核對一致。[DataLoader](tools/training/deep50_fast_train.py) 保留原排程、盤序與 FP32 遮罩，輸入與統計由主庫建立。

### 其他來源模型與統計

| 家族 | 設定與 CLI | 資料與設定 |
|---|---|---|
| CNN normalizers | [cnn_normalizers.json](models/training/cnn_normalizers.json)、[cnn_normalizers](tools/training/cnn_normalizers.py) | Human 依 50,000 訓練盤、每塊 32,768 個局面，以 FP64 累加和與平方和計算，variance floor 1e-12；Teacher 依 16,000 盤原序，std floor 1e-4 |
| 配對 CNN／normalizers | [paired_cnn_frozen.json](models/training/paired_cnn_frozen.json)、[paired_gpu](tools/training/paired_gpu.py)、[paired_source_axes.json](models/training/paired_source_axes.json) | 同源與跨 profile 分別綁定 3K 與 3K＋9D；種子、AdamW、學習率排程與選點依設定檔 |
| 主／輔關係與 normalizers | [relation_main.json](models/training/relation_main.json)、[relation_auxiliary.json](models/training/relation_auxiliary.json)、[frozen_relation](tools/training/frozen_relation.py) | 各有固定順序的梯度集，另留 1,800 盤評量 EMA。原主模型從零初始化，在第 41,000 步依早停規則停止；之後從存檔續訓，學習率排程不變，最早可停止的步數改為第 60,000 步，最後在第 73,000 步停止。主、輔分別提交第 68,000、51,000 步的 EMA；排程上限 80,000 步。設定檔的重訓入口從零初始化，對應原主模型的第一段 |
| 條件式著手序列 | [conditional_source_pool.json](models/training/conditional_source_pool.json)、[conditional_choice_workflow](tools/training/conditional_choice_workflow.py) | 兩折名單、棋色與逐手順序依來源設定 |
| 標準／Human 來源子空間 | [frozen_source_subspaces.json](models/training/frozen_source_subspaces.json)、[frozen_source_subspaces](tools/training/frozen_source_subspaces.py) | 分別以 67,164／65,774 盤的 EL／M／MS，依棋手與原序重新擬合；盤級原值與新擬合統計分開存放 |
| 幾何行為與局部形狀 | [geometric_behavior_data.json](models/training/geometric_behavior_data.json)、[local_shape_data](tools/training/local_shape_data.py)、[source_subspaces.json](models/training/source_subspaces.json) | 65,774 盤 SGF；351 維行為、shape3/5 文件頻率與詞彙排序沿用原式 |
| 參考讀出、來源小頭與盤面 encoder | [reference_readout.json](models/training/reference_readout.json)、[reference_readout](tools/training/reference_readout.py)、[catalog](models/training/catalog.json) | 名單、normalizer、seed 與原選點各自設定；source reference head、sample-mean encoder、board encoder 等都有重訓入口 |
| 原題型來源統計 | [legacy_standard_sources.json](models/training/legacy_standard_sources.json)、[legacy_source_workflow](tools/training/legacy_source_workflow.py) | train／internal／dev 的原有序軸，normalizer 以 train 擬合；EL/M 與 sampled MS 各讀指定來源 |
| 品質、段位與候選殘差頭 | [catalog](models/training/catalog.json)、[candidate_context_normalizers](tools/training/candidate_context_normalizers.py) | 每項以功能名索引；候選情境的兩份 normalizer 讀取新訓練的 `relation_auxiliary` 權重；各項所需來源列在 catalog |

同、跨棋力配對 CNN 按原手號拼接兩路特徵，使同一手同時帶有兩種棋力條件的資訊；兩者使用相同盤序和 40 盤批次，各取第 36,075 步。

主關係的來源名單有 5,930 位梯度棋手、237,120 盤，其中 5,406 位符合 episode 門檻；輔關係有 4,485 位梯度棋手、174,154 盤。每個 episode 抽 32 位棋手，從同一棋手抽不相交的參考盤與查詢盤，最小化組別交叉熵與加權餘弦分類損失。盤內注意力先整理手序，以 16 個可學習向量壓成盤級表示，再讓參考與查詢兩組雙向比較。每 1,000 步以保留棋手計算效用與交叉熵；兩項皆連續五次未改善且已超過最早停止步數時停止，採保留棋手效用最高的 EMA 權重。

條件式著手 GRU 以棋手為單位分兩折，每折訓練 500 步；每次從梯度棋手抽 16 位，按 Q=1、2、3、5 抽樣查詢盤數。GRU 的序列餘弦與逐手條件比對共同計分，使早段的著手順序參與候選判斷。

棋盤編碼器先訓練 12,000 步，再以該階段的末期權重初始化延伸訓練。延伸版依效用選第 6,000 步；末期版從延伸訓練第 12,000 步的存檔續訓至第 36,000 步，依固定排程取最後一步。統計分支依各自的來源名單估計正規化參數、子空間與共變異。19 路集成係數在 400 題的有標籤模擬池上依答案棋手分五折驗證，最後以全池重新擬合非負係數，擬合目標為候選分類交叉熵加 L2 懲罰。

來源配對殘差頭以 250 位來源棋手的 1,000 題、每題 250 個候選訓練。基礎輸入含輔關係的 256 維配對表示、標準化著手貝氏因子、兩者交互項與題目條件，共用的 515 維讀出以兩層網路預測校正量。來源配對資料先估尺度，每批 20 題，預設 500 次更新、FP32、模型與批次種子 1843、AdamW 權重衰減 0.01，梯度範數截於 1。最後一層由零起始，之後按 A/B 效用選固定存檔和混合比例。線性比較另用固定關係基準、FP32 全批 Adam，500 步、學習率 0.01，並用相同來源題組比較。

### 訓練超參數與選點

下表列出各來源模型的訓練設定與原提交選點；實際作用於提交分數的選點與係數以 `models/ensemble/` 為準。LR 指學習率，EMA 指指數移動平均，FP64 指 64 位元浮點。

| 模型 | 訓練／保留與批次 | LR 起始→下限或固定值 | 數值精度 | 種子 | 正則化與提交點 |
|---|---|---|---|---|---|
| 標準平衡 CNN | 50,000／4,000 盤；批次 40；30 輪×1,250 步 | 0.001→0.00015 | FP32 | 10935 | 權重衰減 0.0001，dropout 0.1；保留盤 Top-1 選 18,750。 |
| 標準殘差 CNN | 39,761／2,000 盤；批次 40；20 輪×625 步 | 0.001→0.00015 | FP32 | 10935 | 權重衰減 0.0001，dropout 0.1；原提交點 12,500。 |
| 深層時序 CNN | 96,229／4,000 盤；批次 40；15 輪×2,405 步 | 0.001→0.00015 | FP32 | 模型 20261531、排程 20261702 | 權重衰減 0.0001，dropout 0.1；取 36,075。 |
| 餘弦時序 CNN A | 深層名單；批次 40；36,075 步 | 0.0001→0.00001 | FP32 | 模型 20261119、排程 20261702 | 權重衰減 0.0001，角度間隔 0.2，訓練時停用 dropout；取 36,075。 |
| 餘弦時序 CNN B | 深層名單；批次 40；36,075 步 | 0.0001→0.00001 | FP32 | 模型 20261120、排程 20261703 | 權重衰減 0.0001，角度間隔 0.2，訓練時停用 dropout；取 36,075。 |
| 微調時序 CNN A | 深層名單；批次 40；餘弦週期 36,075 步 | 4.6734631×10⁻⁴→4.6734631×10⁻⁵ | FP32 | 模型 20261122、排程 20261702 | 權重衰減 0.00087720，dropout 0.12186，角度間隔 0.17846；按 A/B 的 Q=1 選 24,050。 |
| 微調時序 CNN B | 深層名單；批次 40；餘弦週期 36,075 步 | 3.9533746×10⁻⁵→3.9533746×10⁻⁶ | FP32 | 模型 20261122、排程 20261702 | 權重衰減 0.00013382，dropout 0.07038，角度間隔 0.30583；按 A/B 的 Q=2 選 24,050。 |
| 同、跨棋力配對 CNN | 共用深層盤序；批次 40；15 輪、36,075 步 | 0.001→0.00015 | FP32 | 模型 20261531、排程 20261532 | AdamW、餘弦排程、權重衰減 0.0001、dropout 0.1；兩支都取 36,075。 |
| 主、輔關係 Transformer | 32-way episode；保留棋手各 150 位、1,800 盤 | 1,000 步暖身至 0.0003，按 80,000 步排程餘弦降至 0.00003 | GPU BF16 前向 | 模型 20261592、訓練抽樣 20261591、早停抽樣 20261593 | AdamW、權重衰減 0.05、dropout 0.1、遮罩 20%、梯度範數截於 1。主取 EMA 68,000，輔取 EMA 51,000。 |
| 條件式著手 GRU | 每折 180 位梯度棋手，各 25 盤；每次抽 16 位；500 步 | 0.0003 固定 | FP32 | 2102、2103 | AdamW、權重衰減 0.0001、dropout 0、梯度範數截於 1。兩折取各自第 500 步。 |
| 標準參考讀出 | 2,000 棋手，各 25 訓練盤與 2 保留盤；批次 256；12 輪 | 0.002 固定 | FP32 | 11008 | AdamW、權重衰減 0.01、β=(0.9, 0.999)、ε=10⁻⁸；取末輪。 |
| HumanSL 棋手原型 | 4,314 位、185,117 盤可抽梯度，保留 500 位；每次 256 位、各 10 盤參考 | 暖身 100 步至 0.001，餘弦排程範圍 12,000 步 | 原訓練與重訓都在 CPU 以 FP32、6 執行緒執行（原訓練在 CPU 主機） | 模型／保留盤 20261239，抽樣 20261240 | AdamW、權重衰減 0.01；最佳 8,800 步，停於 10,400 步。 |
| HumanSL 獨立檢索 | 3,622 位、169,373 盤可抽梯度；每次 256 位、各 10 盤參考，保留 500 位 | 暖身 100 步至 0.001，餘弦排程範圍 12,000 步 | 原訓練 CPU FP32、10 執行緒 | 模型／保留盤 20261239，抽樣 20261240 | AdamW、權重衰減 0.01；每 400 步驗證，2,400 步後四次未達 0.002 進步即早停；最佳及末步均為 5,200。 |
| 著手均值度量編碼 | 60,207 盤、1,733 位來源棋手；每次抽 128 位；400 步 | 暖身 100 步至 0.001；排程範圍 600 步 | 原訓練在 CPU 主機以 CPU FP32、4 執行緒，未啟用 autocast；重訓配方 GPU FP32 | 模型 20261123、抽樣 20261121 | AdamW、權重衰減 0.01、dropout 0.1；取 400。 |
| 棋盤編碼初訓 | 每次 128 位、各 2 盤、每盤 24 手；12,000 步 | 0.002；暖身 500 步 | BF16 前向 | 模型 20261226、抽樣 20261225 | AdamW、權重衰減 0.01；提供末步給延伸訓練。 |
| 棋盤編碼延伸／末期 | 同一盤數與取手；先跑至 12,000 步，再保留完整狀態續至 36,000 | 0.001；暖身 300 步 | BF16 前向 | 模型 20261228、抽樣 20261227 | 延伸提交點 6,000、末期提交點 36,000。 |
| 支持集校正 | A/B 參考盤十折留一，每池 480 位選型擬合、120 位保留；批次 32 | Adam 0.003 | FP64 校正擬合 | 20261121 | 交叉熵加 0.001／2 倍權重平方和，依兩池等權效用選第 8 輪，再以全候選重擬 8 輪。 |

### 名單與原始資料

[名單設定](models/training/roster_generation.json) 與 [rosters 套件](tools/preprocessing/rosters/__init__.py) 保留從原 SGF、版本化 availability metadata 到有序名單的選樣邏輯，使用 train-only 統計、固定種子與原排程／checkpoint 選點。

A/B 是開發盤組，和官方四池各自計分。A-1～A-3 各自沿用原版 A 的 7,100 個棋譜與棋色，B-1～B-3 同樣沿用原版 B。每次在同一棋手及棋色內重新分配參考與查詢。八個盤組的比較共享兩組棋局。

保留盤用來挑選分類權重，保留棋手用來評量關係模型早停。A/B 題以 Q 分組計算指數效用，用來比較微調選點與集成設定。支持集修正器另用 A/B 有標籤的參考盤逐盤留一產生訓練用偽查詢，並以保留棋手的效用選點。

局部棋形、幾何行為和 HumanSL 來源子空間使用同一份 65,774 盤名單。另三組 Teacher 來源子空間使用 67,164 盤、3,886 位棋手，其中 914 位也是 A/B 棋手。按原始棋譜 SHA-256 和棋色逐盤比對，得到以下交集。

| 擬合來源 | A 查詢盤 | A 參考盤 | B 查詢盤 | B 參考盤 |
|---|---:|---:|---:|---:|
| 局部棋形、幾何行為、HumanSL 子空間 | 702 / 1,100 | 3,989 / 6,000 | 813 / 1,100 | 5,026 / 6,000 |
| Teacher 子空間 | 383 / 1,100 | 2,266 / 6,000 | 435 / 1,100 | 2,370 / 6,000 |

第一列來源涵蓋原版 A/B 查詢盤的 1,515 / 2,200（68.9%）。這些盤參與了相關統計的擬合，所以 A/B 效用可能高估對未見棋局的表現；涉及這些統計分支的比較，也可能偏向採用它們。兩份來源名單與官方四池的棋譜及棋色沒有交集。[A 名單](tools/validate/pools/A.csv) · [B 名單](tools/validate/pools/B.csv) · [幾何行為來源](models/training/geometric_behavior_data.json) · [Teacher 與 HumanSL 來源子空間](models/training/frozen_source_subspaces.json)

[訓練 Notebook 的 A/B 實測與歷史選擇](training_and_features.ipynb#validation)

## 交付驗收

1. 在不同根目錄以 `uv sync --locked` 建立乾淨環境，重建指定的 Linux runtime，核對主庫與資產。
2. 從 `main.ipynb` Run All 或在命令列呼叫 `delivery.run_delivery()`，以原權重重新推論四池。
3. 檢查 CSV 六欄、1,600 題唯一且依模板順序、每題五名合法且不重複，保存本次軟體、硬體、精度與執行日誌。
4. 如提供原提交 CSV，在出檔後按池及題型產生 Top-1、有序 Top-5、集合重疊、不同題號與 SHA 比較。`passed` 表示合法性通過，`comparison.passed`／`exact_match` 表示精確比較。
5. 以 `delivery.preflight(train_from_scratch=True)` 列出各訓練入口的輸入狀態，逐項執行重訓。

### 重跑差異的來源

原提交的標準 CNN 推論開啟 cuDNN benchmark，由系統自動挑選卷積演算法。同一張 RTX 5060 Laptop GPU、FP32、固定原權重與輸入，取集成中一支 CNN 分支在 A、B 兩個開發池各 400 題重跑兩次：

| 設定 | A 池有序 Top-5 不同 | B 池有序 Top-5 不同 |
|---|---:|---:|
| Benchmark 開啟，未啟用確定性模式 | 12 | 72 |
| Benchmark 開啟，啟用確定性模式 | 20 | 14 |
| Benchmark 關閉 | 0 | 0 |

Benchmark 關閉時，不論是否啟用確定性模式，逐盤 logits、候選分數與有序 Top-5 都完全相同。訓練端固定種子、輸入與批次順序從頭訓練 2,000 步，未啟用 PyTorch 確定性模式時兩次的 15 個權重張量都不同，啟用後完全相同。四池推論保留原提交的 benchmark 設定，因此重跑時有少量名次差異。

KataGo 特徵抽取同樣在 GPU 上開啟 benchmark，從 SGF 重新抽取的特徵與原特徵有微小數值差異。因此用原權重產生提交結果時，推論讀取隨附的歷史特徵；從頭重抽特徵的完整流程得到的排名會與原提交略有不同。

### 已驗收快照的四池重跑（2026-12-02）

在新資料夾以鎖版新 venv、獨立 SQLite 備份與搬移後重建的 Linux runtime 執行 Notebook，從歷史特徵重新推論四池。當時版本的 50 格（其中 24 個程式格）全部完成，舊題 800 題也由歷史特徵重新計分。執行環境為 Windows 11、RTX 5060 Laptop、CUDA 13.0／cuDNN 92400。

| 池 | 題數／合法 | Top-1 與原檔相同 | 有序 Top-5 與原檔相同 |
|---|---:|---:|---:|
| Public1 | 400／400 | 400／400 | 400／400 |
| Private1 | 400／400 | 400／400 | 400／400 |
| Public2 | 400／400 | 400／400 | 398／400 |
| Private2 | 400／400 | 400／400 | 400／400 |

本輪 CSV `submitted_20261201T155815Z_2c089304.csv` 共 1,600 題合法、Top-1 全同、有序 Top-5 1,598 題相同；差異為 `pub2_q_0135`、`pub2_q_0208`，按池及 Q 的逐題統計在同名 `.comparison.json`。CSV SHA-256：`df31f695f813fe55ac5d5cd0ddd2c9a86552e60368ae83fdb5d11fca613359ad`。

### 原權重重跑（2026-12-05）

2026-12-05 以原提交權重與歷史特徵在 RTX 5060 Laptop 重新推論四池，共 82 分 24 秒。1,600 題全部合法，Top-1 相同 1,599 題，有序 Top-5 相同 1,593 題；Public1、Private1 各 400 題完全相同，不同的 7 題都在 Public2 與 Private2。本輪 CSV、比對報告、逐階段比對與差異題清單放在 `submission/`，各池、各 Q 的數字與差異來源見[說明](submission/README.md)。

現行主 Notebook 共 132 格（其中 71 個程式格），以唯讀 kernel 讀回這一輪的四池輸出，20 秒內完成，重算示例題的候選分類分數、六張排名圖和逐題差異。訓練 Notebook 依原始設定讀取真實棋局，執行小批 CUDA 訓練與保留局評量，並從完整訓練紀錄及八個驗證盤組產生圖表。

### 正式程式與維護工具

正式程式及其設定、動態匯入與子程序依賴都放在 `tools/`，包括仍有正式用途的歷史匯入與復原工具。原始 KataGo 與數學快照維持原位元組，介面說明放在外層 adapter。

## 原始抽取程式

隨附的歷史特徵由下列程式從 SGF 抽出；不下載特徵庫時，可用同一組程式從官方棋譜重新抽取。每份配方固定網路、棋力條件、前向精度、回放規則與保存欄位，配方雜湊與原始 SGF 的 SHA-256 一起登錄到 `_features/index.sqlite`。

```powershell
.venv\Scripts\python.exe -c "from tools import features; print(features.extract(['humansl_3k', 'humansl_9d'], dataset='official', pool='pub2'))"
```

[`features.extract(extractors, dataset, pool)`](tools/features/dispatch.py) 只補齊索引中缺少的棋局與棋色，已登錄的視角直接略過。盤面回放在本機 CPU 進行，每盤只回放一次，同一份網路輸入分送給列出的各個配方；加上 `use_colab=True` 可另接 Colab L4 一起計算。單一 GPU 的版本為 [`features.extract_single`](tools/features/extract.py)。

| 配方 | 網路與條件 | 前向精度 | 回放規則 | 保存內容 |
|---|---|---|---|---|
| `katago_standard`、`katago_standard_compiled`、`katago_standard_sample16` | Teacher | BF16 | 中國規則、simple ko、預設貼目 | 棋盤平均與落點各 384 維，FP32；`sample16` 以棋譜雜湊固定抽 16 手 |
| `katago_standard_hd` | Teacher | FP32 | 依 HD 放讓子，日本規則，貼目 6.5（HD 0）或 0.5 | 同上，供標準 CNN 讀取 |
| `humansl_3k`、`humansl_9d` | HumanSL，3K／9D 棋力條件 | BF16 | 中國規則、simple ko | 棋盤平均、落點與策略置中向量各 384 維（FP16），以及 5 個 FP32 純量 |
| `humansl_3k_policy_centered_fp32`、`humansl_9d_policy_centered_fp32` | HumanSL，3K／9D | BF16，策略期望以 FP32 計算 | 中國規則、simple ko | 策略置中向量 384 維（FP16） |

完整配方定義見 [recipes.py](tools/features/recipes.py)，回放規則見 [katago.py](tools/features/katago.py)。

### 舊題型的抽取環境

舊題型公、私榜使用 `katago_standard_compiled`：BF16 前向、channels-last、`torch.compile` 固定每批 2,048 局面，尾批重複最後一個有效局面補齊，只保留真實局面的 FP32 特徵。回放與每盤 16 個取樣局面沿用原規則。此路徑需要支援 CUDA、TorchInductor 和 Triton 的環境，使用獨立快取。

這條重抽驗證路徑先比對固定棋譜的逐手及盤級特徵，再計算舊公榜、私榜各 400 題的有序 Top-5。

## 生成式 AI 使用揭露

團隊訂定研究方向，設計模型架構、訓練方法與實驗細節，查閱文獻、選用資料來源、優化訓練腳本、潤飾文件，並決定如何處理實驗問題及是否繼續。例如，團隊構想用時序 CNN 衡量每盤棋與一批已知棋手的相似程度，作為棋風表示，並導入非同步供料，縮小 GPU 回放棋譜瓶頸。除此之外，團隊也建構出一套與 Agents 協作之系統，用於監管實驗。

Codex（Sol 6.1）負責大部分程式實作及實驗執行。Claude 協助方法邏輯與程式審查、專案管理、文件及報告撰寫與潤稿。團隊另在 Antigravity 使用 Gemini 3.5 Flash 監看實驗及回報錯誤，後期以 Gemini 4 Neon 與 Codex 協作，逐項調整既定方法的細節並比較分數。團隊透過共用聊天室分派實作、資料查詢、文件撰寫和實驗監看等工作，並決定採用哪些調整。

## 授權

| 內容 | 授權 | 授權檔 |
|---|---|---|
| 本專案程式 | MIT，Copyright 2026 Hung-Chi Hsu | [LICENSE](LICENSE) |
| KataGo 原始碼（`tools/features/third_party/katago`，棋盤回放與 PyTorch 模型定義） | MIT，Copyright 2025 David J Wu 等作者 | [KataGo_LICENSE](tools/features/third_party/KataGo_LICENSE) |
| KataGo PyTorch 模型程式中的 Transformer 區塊與 RoPE 計算（改寫自 KataGo_Transformer） | MIT，Copyright 2025 HZY | [LICENSE_AND_AUTHORS](tools/features/third_party/katago/train/LICENSE_AND_AUTHORS) |
| KataGo Teacher 與 HumanSL 網路權重（`models/extractors/`） | KataGo Neural Network License（MIT 形式），Copyright 2026 David J Wu | [KATAGO_NETWORK_LICENSE.txt](models/extractors/KATAGO_NETWORK_LICENSE.txt) |
| 官方訓練與測試資料 | 依 AI CUP 2026 競賽規定使用 | [資料集](https://github.com/AILAB-NDHU/aicup2026-go-dataset) |

重散布 KataGo 原始碼或網路權重時，保留上列版權聲明與授權全文。
