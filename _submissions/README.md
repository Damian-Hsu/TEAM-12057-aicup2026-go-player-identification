# 推論輸出

每次推論依官方模板在此寫出新的 CSV，並寫入同名的比較報告。此目錄的內容不進 git。

| 檔案 | 內容 | 產生者 |
|---|---|---|
| `<名稱>.csv` | 1,600 題的提交 CSV，預設名稱為 `submitted_<時間>_<識別碼>.csv`，也可由 `run_delivery(output=...)` 指定 | [`tools/inference/submission.py`](../tools/inference/submission.py) |
| `<名稱>.comparison.json` | CSV 合法性檢查結果；指定參考檔時另含按池與 Q 的逐題比較 | [`tools/inference/delivery.py`](../tools/inference/delivery.py)、[`tools/validate/submission.py`](../tools/validate/submission.py) |

逐題比對以 [`submission/`](../submission/README.md) 的原提交檔為準。
