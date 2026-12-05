# 原提交檔與重跑比對

`S045_submission_V2.csv` 是競賽實際上傳的原提交檔，檔名沿用原上傳檔名。檔案共 1,600 題，依官方模板排列，SHA-256 為 `4574860126366e957f871ba1ad947ed78f2a056b043d74c30473c868fb410005`。主 Notebook 推論寫出新 CSV 後，讀此檔逐題比對。

## 原權重重跑（2026-12-05）

以原提交權重與歷史特徵在 RTX 5060 Laptop 重新推論四池，執行時間為 2026-12-05 11:17:12 至 12:39:36（UTC+8），共 82 分 24 秒。本輪產生下列四個檔案：

| 檔案 | 內容 | SHA-256 |
|---|---|---|
| `submitted_weights_rerun.csv` | 本輪 CSV，1,600 題全部合法 | `70ada8d92ed02fb96f75e0903ca2a81fd1fb060118f71e890a8a36157e451032` |
| `submitted_weights_rerun.comparison.json` | 與原提交檔的逐題比對，按池別與 Q 分組 | `1d515e2c932300ab382cc1ae9ca9c8a0d6f5eb18215ed8774a84f1cfebf8791b` |
| `submitted_weights_rerun.regression.json` | 起訖時間、各池由本輪分數重算的排名，以及與前一輪重跑的逐階段比對 | `19c19c788a3d5c5cf581e3b39d3171d22c608117dc17ce909a90758c1c0860d2` |
| `submitted_weights_rerun.differences.csv` | 有序 Top-5 不同的 7 題，並列原提交與本輪的前五名 | `1de111482b29374c4b2adbb74a64ed4cd8e167f822794849c94e335901170a3c` |

| 池 | 題數／合法 | Top-1 與原檔相同 | 有序 Top-5 與原檔相同 |
|---|---:|---:|---:|
| Public1 | 400／400 | 400／400 | 400／400 |
| Private1 | 400／400 | 400／400 | 400／400 |
| Public2 | 400／400 | 399／400 | 397／400 |
| Private2 | 400／400 | 400／400 | 396／400 |

合計 Top-1 相同 1,599 題，有序 Top-5 相同 1,593 題。不同的 7 題都在新題型：Public2 的 Q=1、Q=2、Q=5 各 1 題，Private2 的 Q=5 有 4 題。只有 `pub2_q_0272` 的第一名不同，本輪前兩名的分差為 1.35×10⁻⁵；其餘 6 題是第二至第五名中相鄰候選互換，或第五名換成另一位候選。

## 比對報告的讀法

`comparison.json` 最外層的 `passed` 表示 CSV 合法。`comparison.groups` 以「池/Q」為鍵，例如 `pub2/Q1`，`all` 為全池；每組列出題數、`top1_equal` 與 `ordered_top5_equal`（相同題數的比例），以及 `mean_top5_overlap`（前五名集合的平均重疊人數，0 至 5）。`different_questions` 列出有序 Top-5 不同的題號；`comparison.passed` 與 `exact_match` 只在逐題完全相同時為 `true`。

`regression.json` 的 `pools` 記錄各池由本輪最終分數重算的排名，結果與本輪 CSV 一致（`all_rankings_match_this_run_scores`）。`previous_rerun_stage_comparison` 與前一輪重跑逐階段比較各分支分數；`numeric_isolation` 在記憶體中把個別輸入換回前一輪的值後重算排名，用來找出差異來源。

## 差異來源

本輪與前一輪重跑使用相同的權重檔、特徵位元組、盤序與棋色，標準時序 CNN 照原提交設定以 FP32、批次 64、開啟 cuDNN benchmark 推論。兩輪之間最先出現差異的是標準時序 CNN 的 logits（最大絕對差約 2.5×10⁻⁵），其他 CNN、關係模型與統計分支的分數逐位元相同。這個差異經集成的三個輸入（標準時序 CNN 分數、參考著手比對、修正基礎分數）傳到最終分數，使分數接近的候選互換名次。把這三項換回前一輪的值在記憶體中重算，Public2 與 Private2 各 400 題的排名都與前一輪相同；保留本輪的值，則與本輪 CSV 相同。
