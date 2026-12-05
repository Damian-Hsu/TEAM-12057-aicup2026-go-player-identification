# 統計算式

LDA 與棋色 PLDA、序盤與局部棋形、幾何行為及盤面編碼。舊題型計分、證據集成與 `tools/training/` 的來源統計使用這些模組產生盤級描述、來源統計或題目分數。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 子套件入口 |
| `lda.py` | 散佈矩陣、LDA 擬合與 PLDA 計分 |
| `color_plda.py` | 依棋色平移的 PLDA 計分 |
| `method.py` | 盤級特徵、標準化、池內排名與序盤正規化 |
| `local_shapes.py` | 局部棋形：回放、取窗格、正規化編碼與盤級詞彙 |
| `behavior.py` | 幾何行為的盤級特徵 |
| `repertoire.py` | 序盤與角部定式的比對分數 |
| `move_encoder.py` | 著手編碼與回放 |
| `teacher.py` | 使用與特徵抽取相同的 SGF 解析與盤面程式 |
