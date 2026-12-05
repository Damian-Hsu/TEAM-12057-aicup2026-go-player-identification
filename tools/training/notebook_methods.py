"""交付 Notebook 共用的來源模型配方，內容取自設定檔。"""

import json

from .. import PROJECT_ROOT


def _read(path):
    return json.loads((PROJECT_ROOT / path).read_bytes())


def _record(group, method, inputs, fit, schedule, selection, use, source):
    return dict(group=group, method=method, inputs=inputs, fit=fit, schedule=schedule,
                selection=selection, use=use, source=source)


def _cnn(item):
    config = _read(item["config"])
    train, model, roles = config["training"], config["model"], config["expected_roles"]
    seed = config["inputs"]["schedule"].get("order_seed", "固定外部盤序")
    parent = config["initialization"].get("asset")
    profile = "Teacher" if config["feature_profile"] == "standard" else "HumanSL 3K"
    head = "線性分類" if model["score_mode"] == "affine" else "餘弦分類"
    init = f"從重訓的 {parent} 微調" if parent else "固定種子初始化"
    name = item["name"]
    source = item["config"]
    selection = (f"固定第 {train['stop_step']:,} 步。" if "checkpoint_selection" in train
                 else "逐輪保留集 Top-1，並列選最早。")
    if name == "temporal_residual1000":
        source = "models/training/temporal_residual1000_submitted.json"
        history = _read(source)
        step = history["submitted_checkpoint_selection"]["step"]
        rebuilt_step = history["gpu_retraining"]["published_selected_step"]
        selection = f"原提交固定第 {step:,} 步。後來 GPU 重訓以保留盤 Top-1 選第 {rebuilt_step:,} 步。"
    if name in ("temporal_tuned_a", "temporal_tuned_b"):
        trial, depth = {"temporal_tuned_a": (9, 1), "temporal_tuned_b": (14, 2)}[name]
        selection = (f"Optuna 搜尋 32 組，每組最多 15 輪，以 A/B 等權 Top-5 指數效用比較。"
                     f"原提交最後採搜尋編號 {trial} 的第 {train['selected_epoch']} 輪（{train['stop_step']:,} 步）供 Q={depth} 使用。")
    return _record("cnn", f"{profile} 時序 CNN（{head}）",
        f"{profile} 逐手 768 維，{model['classes']:,} 位棋手，{roles['training_games']:,} 訓練盤、"
        f"{roles['holdout_games']:,} 保留盤。{init}。",
        f"用遮罩排除補齊的手數，以殘差卷積取得盤級 256 維，預測來源棋手，最小化交叉熵。"
        f"dropout={model['dropout']:g}，角度 margin={train.get('angular_margin', 0):g}。",
        f"AdamW，batch {train['batch_size']}，seed {train['seed']}，盤序 {seed}，"
        f"cosine LR {train['lr']:.8g}→{train['eta_min']:.8g}，WD {train['weight_decay']:.8g}，"
        f"週期 {train['total_steps']:,} 步。",
        selection, "新題型逐盤 logits／表徵，再由池內參考盤讀出。", source)


def _sequence(name):
    panel = "2,000 位棋手，96,229 訓練盤、4,000 保留盤，固定同盤同手順序。"
    if name.startswith("paired"):
        profile = "3K" if "3k" in name else "9D"
        if name.endswith("normalizer"):
            return _record("paired", f"配對 CNN 的 {profile} 正規化", panel + f"只擬合訓練角色的 {profile} raw768。",
                "逐維累計 FP64 一次與二次矩，寫出 FP32 mean/std。", "依原分片、每 32,768 手分塊，變異數下限 1e-12。",
                "全部指定來源手完成後存檔。", f"配對網路的 {profile} 輸入。", "tools/training/paired_normalizers.py")
        pair = "3K＋3K（重複同一視角）" if name == "paired_same_profile" else "3K＋9D（跨視角）"
        return _record("paired", f"雙視角時序 CNN，{pair}", panel + pair + " 各自正規化，串接為每手 1,536 維。",
            "卷積與三段注意力池化為 256 維，對 2,000 位來源棋手做交叉熵分類。",
            "CUDA FP32，seed 20261531，盤序 seed 20261532，batch 40，AdamW LR 0.001→0.00015，WD 0.0001。",
            "15 輪共 36,075 步的終點。", "配對 logits 的參考分類與機率分布比對。", "tools/training/paired_gpu.py")
    if name.startswith("relation"):
        model = name.removesuffix("_normalizer")
        path = f"models/training/{model}.json"
        cfg = _read(path)
        roles = cfg["expected_source"]
        inputs = (f"HumanSL 逐手特徵，{roles['gradient_players']:,} 人、{roles['gradient_games']:,} 梯度盤，"
                  "另留 150 人 × 12 盤供早停。")
        label = "主" if model == "relation_main" else "輔"
        if name.endswith("normalizer"):
            return _record("relation", f"{label}關係模型的來源正規化", inputs,
                "按梯度盤原序累計 FP64 一次及二次矩，變異數下限 1e-10，開根號後存 FP32。",
                f"使用 {roles['normalizer_positions']:,} 個位置。", "固定梯度盤全量擬合。",
                f"{label}關係 Transformer 的逐手輸入。", path)
        refs = "每類固定 10 盤參考" if label == "主" else "依查詢盤數抽 5–10 盤參考並隨機減少至最少 5 盤"
        submitted_step = 68_000 if model == "relation_main" else 51_000
        resume = (f"首段於第 41,000 步早停。之後從存檔沿原排程續訓，最早停止門檻改為第 {cfg['min_stop_step']:,} 步，於第 73,000 步早停。"
                  if model == "relation_main" else "")
        return _record("relation", f"{label}關係 Transformer", inputs + refs + "。",
            "32-way episode。用 16 個 latent 和 4 頭注意力編碼，群組交叉熵加 0.2 倍兩側均值餘弦交叉熵，遮罩 20%。",
            "從零初始化，BF16，模型／episode 種子 20261592／20261591。AdamW LR 3e-4，暖身 1,000 步後 cosine 至 3e-5，最長 80,000 步，EMA。" + resume,
            f"每 1,000 步驗證，提交第 {submitted_step:,} 步的 EMA。自 {cfg['min_stop_step']:,} 步起效用及 CE 連五次未改善即停止。",
            "題目與候選的關係分數" + ("及下游殘差頭的配對特徵。" if label == "輔" else "。"), path)
    fold = int(name.rsplit("_", 1)[1])
    return _record("choice", f"條件式著手 GRU，第 {fold} 折",
        "來源 360 位棋手 × 25 盤，按段位分成兩折。在另一折的 180 人中抽 16 人，每人 10 盤參考、1/2/3/5 盤查詢。",
        "前 50 手的局面與實著各 384 維，忽略 pass／填補，分折擬合尺度。64 維 GRU 比對著手順序，以正確棋手為交叉熵目標。",
        f"seed {2102 + fold}，AdamW LR 3e-4、WD 1e-4、clip 1。", "固定第 500 步。",
        "兩折輸出供新題型的條件式著手比對。", "tools/training/conditional_choice_training.py")


def _representation(name):
    if name == "reference_embedding":
        return _record("representation", "Teacher 分類投影", "2,000 人各 25 訓練盤及黑白各 1 保留盤。前半、後半、全盤均值拼為 2,304 維。",
            "依訓練棋手估白黑位移，標準化後投影至 256 維，以來源身份交叉熵訓練。",
            "seed 11008，AdamW LR 0.002、WD 0.01，batch 256，無 LR 排程。", "第 12 輪終點。",
            "新題型的 Teacher 盤嵌入餘弦分數及逐手參考比對。", "models/training/reference_readout.json")
    if name == "source_mean_encoder":
        return _record("representation", "取樣均值的棋手度量網路", "來源 60,207 盤、1,733 人。Teacher 取樣手的 768 維均值加黑白 one-hot。",
            "訓練盤 FP64 標準化。MLP 以 192 維 GELU、dropout 0.1 投影至 128 維，每集 128 人，以查詢對參考原型的縮放餘弦作交叉熵。",
            "模型／抽樣 seed 20261123／20261121，AdamW LR 0.001、WD 0.01，暖身 100、排程 600 步。",
            "提交與後續重訓均取第 400 步。重訓入口讀取主庫保存的固定名單及其 60,207 盤抽樣均值，已發布新權重。",
            "新題型 13 路盤級統計中的度量分數。", "models/training/source_mean_encoder.json")
    if name in ("source_reference_embedding", "standalone_human_retrieval"):
        standalone = name == "standalone_human_retrieval"
        return _record("representation", "獨立 HumanSL 檢索投影" if standalone else "統計分支的 HumanSL 檢索投影",
            ("217,595 筆來源，3,622 位訓練棋手共 169,373 盤可用於訓練集，另留 500 位開發棋手。175,354 盤擬合尺度。"
             if standalone else "217,595 筆來源，195,814 盤擬合尺度，4,314 位合資格棋手的 185,117 盤入梯度集，另留 500 位開發棋手。") +
            "HumanSL 早／晚與全盤均值拼為 2,304 維。",
            "標準化、白棋位移、線性投影至 256 維。每集 256 人、每人 10 盤參考，查詢組均值與參考原型的縮放餘弦作交叉熵。",
            "seed 20261239，抽樣 seed 20261240，AdamW LR 0.001、WD 0.01，暖身 100，cosine 上限 12,000 步。" +
            ("原執行為 CPU 10 執行緒。" if standalone else "原訓練為 CPU FP32，6 執行緒。"),
            "每 400 步以開發效用選最佳。至少 2,400 步，改善未超過 0.002 連四次早停。" +
            ("本頭在第 5,200 步達最佳並停止。" if standalone else "本頭選第 8,800 步，第 10,400 步停止。"),
            "獨立檢索 Top-100。" if standalone else "統計短名單與 19 項加權分數，也提供逐手比對的投影。",
            f"models/training/{name}.json")
    if name.startswith("board_encoder_"):
        cont = name.endswith("continuation")
        return _record("representation", "盤面殘差編碼器（" + ("續訓最佳）" if cont else "終點）"),
            "5,904 位來源棋手、366,516 訓練盤、40,861,230 個局面，每步抽 128 人 × 2 盤 × 24 手，棋手不重複、盤與手可重抽。從 SGF 重放十通道 19×19 盤面與實著點。",
            "6 個 128 通道殘差塊，串接著手點與全盤平均表徵，投影至 256 維。盤內取均值後做餘弦分類交叉熵，縮放係數 16。",
            "BF16 卷積、FP32 盤均值。初訓 AdamW LR 0.002、暖身 500 步，每 1,000 步評估。"
            "延伸段資料／模型 seed 20261227／20261228，AdamW LR 0.001、WD 0.01，暖身 300，cosine 36,000 步。",
            "從初階第 12,000 步末次快照只載入權重，重新初始化 AdamW。每 2,000 步比較內部組合效用，選第 6,000 步，在第 12,000 步早停。" if cont else "從續訓第 12,000 步的完整優化器與 RNG 狀態續跑，固定選第 36,000 步。",
            "新題型盤面 256 維向量、判別子空間" + ("。" if cont else "與原型餘弦。"),
            "models/training/board_encoder_history.json")
    return _record("representation", "支持集幾何校正器", "開發 A/B 各 600 位參考棋手，逐盤留一產生偽查詢。每池 480 人擬合、120 人選輪數。",
        "以原型／近鄰餘弦、黑白覆蓋及留一半徑等 18 維建 16 單元 tanh 殘差。對校正後 logits 作交叉熵，權重 L2 係數 0.001。",
        "seed 20261121，Adam LR 0.003、batch 32，檢查第 0/1/2/4/8/16 輪。",
        "兩池等權效用最高，並列取最低 CE 再取最早輪。原提交選第 8 輪，重訓時按同一規則選輪，再用兩池全部參考棋手擬合。",
        "新題型的餘弦分類器支持集校正。", "models/training/source_support_corrector.json")


def _statistics(name):
    by_owner = ("依序分塊做 FP64 逐欄平均、標準差加 1e-6，按棋手累計標準化特徵的類內與類間散布。"
                "保存兩個散布分子及樣本數，供池內判別投影。")
    if name.startswith("legacy"):
        block = name.removeprefix("legacy_standard_")
        kind = {"mean": "全盤均值 768 維", "early_late": "早晚段均值 1,536 維",
                "sampled_distribution": "取樣著手均值／標準差 1,536 維"}[block]
        inputs = "train 148,125 盤＋pool 96,000 盤" if block == "sampled_distribution" else "train 148,125、internal 48,000、dev 48,000 盤"
        return _record("legacy", f"舊題型 Teacher {kind}", inputs + "，共 6,978 位來源棋手。",
            "只用 train 計算中心／尺度，再依各角色的固定順序共同估類內與類間散布。",
            "依來源角色逐塊累加，全量閉式統計。", "保留完整來源統計。",
            "Public1／Private1 各以本池 400 人 × 100 盤參考作身份比對。", "tools/training/legacy_source_statistics.py")
    if name.startswith("local_shape"):
        side = int(name.removeprefix("local_shape")[0])
        return _record("subspace", f"局部棋形詞表（{side}×{side}）", "65,774 盤來源 SGF，讀目標棋色的著手。",
            "在著手周圍編碼棋形，每個代碼每盤最多計一次文件頻率。", "頻率遞減、同頻依代碼遞增。",
            "各尺寸取前 512 個代碼。", "兩個詞表拼出局部棋形子空間的 1,024 維盤級向量。", "models/training/local_shapes.json")
    if name.startswith("source_subspace"):
        block = name.removeprefix("source_subspace_")
        local = {
            "local_shapes": ("局部棋形", "65,774 盤。將兩個詞表的出現比例開根號後串接成 1,024 維。", "tools/training/local_shape_workflow.py"),
            "geometric_behavior": ("幾何行為", "65,774 盤 SGF 的 351 維棋手行為向量。", "tools/training/behavior_workflow.py"),
            "board_continuation": ("續訓盤面", "重新擬合需要從重訓的續訓編碼器匯出 85,129 盤、256 維 FP16 向量，沿用原棋局、棋手與棋色順序。", "tools/training/board_encoder_subspaces.py"),
            "board_final": ("終點盤面", "重新擬合需要從重訓的終點編碼器匯出 85,129 盤、256 維 FP16 向量，沿用原棋局、棋手與棋色順序。", "tools/training/board_encoder_subspaces.py"),
        }
        if block in local:
            kind, inputs, source = local[block]
        else:
            profile, variant = block.split("_", 1)
            kind = ("HumanSL" if profile == "human" else "Teacher") + " " + {
                "early_late": "早晚段均值", "mean": "全盤均值", "sampled_distribution": "取樣手均值／標準差"}[variant]
            inputs = ("65,774" if profile == "human" else "67,164") + " 盤有序來源聚合值及棋手身份。"
            source = "tools/training/frozen_source_subspaces.py"
        return _record("subspace", kind + "判別子空間", inputs, by_owner, "每塊 8,192 列。",
            "完整來源盤一次擬合。", "新題型統計短名單與判別比對。", source)
    if name in ("human_normalizer", "standard_normalizer"):
        human = name == "human_normalizer"
        return _record("source_stats", ("HumanSL" if human else "Teacher") + " 逐維正規化",
            "50,000 盤 HumanSL 訓練特徵，排除 4,000 盤保留集。" if human else "Teacher 2,000 人各取原十盤的前八盤，共 16,000 盤、1,775,333 手。",
            "按來源順序累計 768 維一次及二次矩，產生 mean/std。",
            "FP16 輸入，每塊 32,768 手，FP64 累加，變異數下限 1e-12。" if human else "FP32 輸入逐盤累加，標準差下限 1e-4。",
            "只取指定訓練盤。", "來源時序網路及其讀出。", "models/training/cnn_normalizers.json")
    if name in ("source_color_covariance", "source_rank_covariances"):
        color = name == "source_color_covariance"
        return _record("source_stats", "棋色隨機效應共變異數" if color else "段位分層高斯先驗",
            "深層時序 CNN 的 54,000 個 256 維盤向量。十個段位各取前 140 人擬合，另外 60 人監測。每人 25 訓練盤與黑白各 1 校準盤。",
            ("標準化後依棋手與棋色求均值。由同色殘差估類內共變異數，校準黑白均值／差值的雜訊。"
             if color else "同批資料按段位估棋手黑白均值／差值的先驗均值與共變異數，扣除有限盤數的雜訊。"),
            "共用同一次 fit，執行共變異數正定化與收縮。", "固定來源分組全量擬合。",
            "新題型棋色、段位與棋手身份的貝氏比對。", "tools/training/source_rank_covariances.py")
    game = name == "source_game_quality_normalizer"
    return _record("source_stats", "單盤 48 維品質正規化" if game else "配對 58 維品質正規化",
        "250 人各 10 盤參考＋5 盤巢狀查詢，讀逐手 logp、手數與棋色。",
        ("依棋色、對局階段，從參考盤有效觀測估 48 維 mean/std。"
         if game else "先做單盤正規化，再比較題目與同色參考。按觀測遮罩對 1,000×250 個配對逐維估 mean/std。"),
        "標準差下限 0.001。" if game else "標準差下限 1e-6。", "使用固定來源面板。",
        "帶品質特徵的配對殘差讀出。", "tools/training/source_quality.py")


_RESIDUALS = {
    "strong_pair_residual": ("配對／聯合殘差", "聯合頭串接配對表徵、貝氏分數與交互項。純配對頭將貝氏輸入設零。"),
    "residual_width_controls": ("聯合殘差寬度對照", "改變隱層寬度與 LR，比較同一聯合殘差。"),
    "matched_pair_control": ("純配對寬度對照", "保持 64 維隱層，以零取代貝氏分數。"),
    "quality_factorial": ("品質因子殘差", "保留盤數深度，將對數手數的品質欄設零。"),
    "single_query_specialist": ("單盤查詢殘差", "每批抽十個 Q=1 與十個其他題，部署只修正 Q=1。"),
    "negative_pair_residual": ("配對交叉熵對照", "提交的是單純棋手交叉熵對照分支。"),
    "regularized_pair_residual": ("懲罰式配對殘差", "交叉熵加 checkpoint 指定係數乘殘差均方。"),
    "independent_seed_pair_residual": ("獨立初始化配對殘差", "模型改用第二個種子，殘差能量係數為零，保留相同盤序。"),
    "candidate_context_midrank": ("候選排名情境殘差", "建八欄候選背景並標準化。提交的第 250 步分支只啟用兩種分數的標準分及距最大值，後四欄排名特徵歸零。"),
    "weighted_bayes_pair_heads": ("加權貝氏配對", "比較均勻逐手貝氏證據與加權證據（0.75 倍 ply80 標準分加 0.25 倍意外度平方根標準分）。"),
    "reference_redraw_heads": ("重抽參考棋局", "固定查詢盤，依原配置或黑白各五盤重抽來源棋手的 10 盤參考。一併重算配對、貝氏特徵。"),
    "opposite_color_redraw_heads": ("相反棋色參考重抽", "固定查詢盤，將兩組各 125 人的來源參考盤黑子盤數偏向互換。重算參考盤配對及貝氏證據。"),
    "quality_skip_heads": ("品質跳接殘差", "573→64 的 MLP 加三項貝氏線性跳接。完整／遮除組依快照開關啟用 58 維品質特徵。"),
    "linear_capacity_control": ("線性容量對照的完整頭", "提交 full 分支保留 MLP 加三項貝氏線性跳接，停用品質向量。"),
}


def _residual(name, settings):
    head = name.startswith("sourcehead::")
    family = name.split("::")[1 if head else 0]
    title, variation = _RESIDUALS[family]
    panel = "250 位來源棋手，R=10。Q=1/2/3/5 各 250 題。輔關係網路產生 1,000×250 對的 256 維表徵。"
    if not head:
        context = name.endswith("source_context_normalizer.npz")
        return _record("residual", title + ("的背景尺度" if context else "的共享來源尺度"), panel,
            ("對兩種分數的八個排名背景量取 mean/std。"
             if context else "共用來源配對 256 維的 FP64 一／二次矩及題目盤數、log1p(手數) 的平均與標準差。"),
            "每欄 std 下限 1e-6。", "來源面板全量擬合。各分支依配方重用相同的配對尺度。",
            title + "的輸入標準化。", ("tools/training/candidate_context_normalizers.py" if family == "candidate_context_midrank"
            else "tools/training/strong_pair_residual.py" if family in {key.split("::")[1] for key in settings}
            else "models/training/source_head_methods.json"))
    tag = name.split("::")[2]
    if name in settings:
        cp = settings[name]
        width, lr, step = cp["width"], cp["lr"], cp["step"]
        seed = cp.get("initialization_seed", 1843)
        penalty = cp.get("residual_penalty", 0)
        source = "tools/training/strong_pair_residual.py"
    else:
        width, lr, step, seed, penalty = 64, .003, int(tag.rsplit("_s", 1)[1]), 1843, .1
        source = "models/training/source_head_methods.json"
    return _record("residual", title, panel, variation + f" 對基礎分數加上所學殘差做棋手交叉熵，殘差均方係數 {penalty:g}。",
        f"隱層 {width}，seed {seed}，順序 seed 1843。AdamW LR {lr:g}，batch 20，500 次更新，clip 1。",
        f"使用原集成選定的第 {step} 步快照。", "新題型依 Q 加入配對殘差、或與基礎分數混合。", source)


def _coefficients(name):
    panel = "250 位來源棋手，R=10，Q=1/2/3/5 各 250 題，固定輔關係分數為截距。"
    schedule = "來源全批次 Adam LR 0.01，500 步，初始貝氏係數 0.741177、其餘 0，溫度乘數初值 2.64373756。"
    path = "models/training/source_head_methods.json"
    if "gate_clip" in name:
        return _record("coefficients", "棋色門控的裁切上下界", "從主庫 3,750 盤的角色和棋色重建四種參考分配，共 4,000 個來源 episode。",
            "取查詢組各盤在 10 盤參考中的最少同色參考盤數，減 5 再除 5。用來源極值裁切後續門控。",
            "依種子 2227 重抽，直接取 FP32 極值。", "重算範圍約 −0.4 至 0.4。",
            "Q=2 棋色交互項。", "tools/training/color_gate.py")
    if "color_gate_heads" in name:
        aug = "augmented" in name
        return _record("coefficients", "增廣棋色線性門控" if aug else "原面板全域線性對照",
            panel + ("來源參考盤重抽形成 4,000 組，保留原 1,000 個查詢。" if aug else "原始 1,000 組。"),
            "以均勻逐手／盤級貝氏證據做縮放交叉熵。" + ("加入兩個特徵與門控的交互項，門控係數 L2 權重 0.01。" if aug else "遮住兩個棋色交互係數。"),
            schedule, "使用第 10 步的四個係數。", "Q=2 比較棋色門控與全域線性對照。", path)
    if "game_bayes" in name:
        return _record("coefficients", "盤級貝氏讀出的六項對照", "使用原程式宣告的 FP32 初值。",
            "建立六欄係數，均勻貝氏第一欄為 0.741177，其餘五欄為零。",
            "提交使用第 0 步初始狀態，梯度更新 0 次。", "已按初始規格重建並發布。",
            "Q=2 的盤級貝氏對照項。", "tools/training/game_bayes_control.py")
    if "whitened_choice" in name:
        bf = "baseline" in name
        return _record("coefficients", "白化著手證據線性讀出" if not bf else "單項貝氏線性讀出",
            panel, ("僅開啟第一個貝氏通道，其餘係數遮零。" if bf else "六欄包含均勻貝氏分數、Top-100 遮罩與四組逐手選擇證據。") +
            "以縮放後的基礎加權和做來源棋手交叉熵。", schedule, "第 50 步的六個係數。",
            "Q=2 白化著手與貝氏對照的差分。", path)
    return _record("coefficients", "跨棋力逐手證據線性讀出", panel + "原七項加三個加權對均勻的逐手差分，分別使用 3K 40 維、9D 25 維，以及 3K 和 9D 各 15 維。每視角 384 維的著手向量用 2,500 盤來源參考白化。",
        "遮罩各分支啟用的通道，對十項加權和及固定基底做縮放交叉熵。", schedule,
        "一個檔保存多組來源快照。Q=1 用原七項與增兩路的第 10 步，Q=2 用原七項與增 9D 的第 25 步。",
        "新題型 Q=1、2 的逐手證據對照。", path)


def method_rows():
    """列出各項提交資產的訓練配方、所需資料與執行入口。"""
    from .strong_pair_residual import CHECKPOINT_SETTINGS
    from .workflow import SUPPORTED

    catalog = _read("models/training/catalog.json")
    published = _read("models/assets.json")
    uses = {}
    heads = _read("models/ensemble/foundation_preanchor_heads.json")
    for stage in _read("models/ensemble/foundation_capacity_heads.json")["stages"]:
        heads.extend(dict(family=stage["models"], name=rule["checkpoint"], q=int(q),
                          mode=rule["mode"], value=rule["value"])
                     for q, rule in stage["rules"].items() if rule)
    modes = {"mixture": "混合", "delta": "標準分差", "bounded_delta": "有界殘差"}
    for head in heads:
        name = f"sourcehead::{head['family']}::{head['name']}"
        uses.setdefault(name, []).append(f"Q={head['q']} {modes[head['mode']]} × {head['value']:g}")
    rows = []
    for item in catalog["assets"]:
        name, family = item["name"], item["family"]
        if family == "source_cnn":
            row = _cnn(item)
        elif name.startswith(("paired_", "relation_", "conditional_choice_")):
            row = _sequence(name)
        elif family in ("source_representation", "source_readout") or name == "source_support_corrector":
            row = _representation(name)
        elif family == "source_coefficients":
            row = _coefficients(name)
        elif "::" in name:
            row = _residual(name, CHECKPOINT_SETTINGS)
        else:
            row = _statistics(name)
        if name in uses:
            row["use"] = "新題型集成，" + "、".join(uses[name]) + "。"
        implemented = name in SUPPORTED
        if implemented and item.get("config") and item.get("entry", "").startswith("python -m tools.training.workflow"):
            row["source"] = item["config"]
        entry = (f"python -m tools.training.workflow --data-policy verified_frozen_feature_library "
                 f"--asset {name} --execute") if implemented else ""
        rows.append(dict(asset=name, **row, implemented=implemented, entry=entry,
                         artifact=published[name]["path"]))
    return rows
