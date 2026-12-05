# 網路與權重載入

| 檔案 | 內容 |
|---|---|
| `model_pytorch.py` | KataGo 網路的 PyTorch 模型 |
| `modelconfigs.py` | 網路結構設定 |
| `load_model.py` | 載入 checkpoint |
| `data_processing_pytorch.py` | 張量資料處理 |
| `metrics_pytorch.py`、`metrics_logging.py` | 量測與記錄輔助 |
| `trainloop_helpers.py` | 上游訓練迴圈的輔助函式 |
| `LICENSE_AND_AUTHORS` | 上游授權與作者，含 Transformer 區塊與 RoPE 計算的來源聲明 |
| `__init__.py` | 套件入口 |

棋手辨識模型的訓練程式在 [`tools/training/`](../../../../training/README.md)。
