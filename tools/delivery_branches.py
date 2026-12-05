"""Read the submitted model settings and show ID-aligned examples for the Public2 and Private2 pools."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import MODELS_DIR, PROJECT_ROOT
from .inference.statistical_coefficients import coefficients_path, read_coefficients


def _config(relative):
    return json.loads((MODELS_DIR / relative).read_bytes())


def _parameters(*names):
    assets = _config("assets.json")
    return "、".join(dict.fromkeys(assets[name]["path"] for name in names)) or "依同池參考盤計算"


def _row(name, inputs, parameters, method, output, consumer):
    return {"分支": name, "輸入": inputs, "權重或擬合參數": parameters,
            "計分方式": method, "本池輸出": output, "讀取位置": consumer}


_CNN_NAMES = {
    "temporal_balanced2000": "標準時序 CNN（2,000 類）",
    "temporal_residual1000": "標準殘差 CNN（1,000 類）",
    "temporal_deep50": "HumanSL 時序 CNN",
    "temporal_cosine_a": "餘弦時序 CNN A",
    "temporal_cosine_b": "餘弦時序 CNN B",
    "temporal_tuned_a": "微調時序 CNN A",
    "temporal_tuned_b": "微調時序 CNN B",
}


def _cnn_rows():
    for name, spec in _config("neural/encoders.json").items():
        family = spec["family"]
        target = "standard_temporal" if family == "cur" else name
        rule = {"cur": "兩支標準模型先平均原分再逐題標準化", "native": "逐題標準化（下限 1e−6）",
                "angular": "逐題以 FP64 標準化", "hpo": "逐題以 FP64 標準化（下限 1e−12）"}[family]
        recipe = {"katago_standard_hd": "標準 KataGo（historical_teacher_standard_official）",
                  "humansl_3k": "HumanSL 3K（historical_human_centered_3k 的 raw 區塊）"}[spec["extractor"]]
        yield _row(_CNN_NAMES[name], f"{recipe}，每手 768 維",
                   _parameters(spec["checkpoint"], spec["normalization"]),
                   f"每盤 {spec['model']['classes']:,} 個 logits；同池參考盤擬合 128 維投影及棋色分類頭，查詢盤取平均。{rule}",
                   f"cnn_scores.npz → {target}", "基礎集成與最終集成")


def _evidence_rows(statistical_coefficients):
    recipe, _ = read_coefficients(statistical_coefficients)
    spaces = recipe["source_subspaces"]
    teacher = [spaces["standard_" + name] for name in ("EL_all", "M_all", "MS")]
    human = [spaces["human_" + name] for name in ("EL_all", "M_all", "MS")]
    components = {
        "T": ("標準棋局統計", "標準網路的早晚段、全盤、抽樣均值與標準差", teacher, "三種來源子空間分數按 1、0.5、1 相加後標準化"),
        "Op": ("序盤序列", "SGF 與棋色", [], "比較候選參考盤與題目查詢盤的序盤曲目"),
        "G": ("棋形行為", "SGF 與棋色", [spaces["behavior"]], "將行為幾何特徵投影至來源子空間"),
        "N": ("抽樣著手均值編碼", "標準 MS 的前 768 維與棋色", ["source_mean_encoder"], "128 維度量編碼，題目與參考均值的餘弦"),
        "Sh": ("局部棋形", "SGF 的 3×3 與 5×5 棋形", ["local_shape3_vocabulary", "local_shape5_vocabulary", spaces["shape"]], "合併正規化棋形頻數並進行子空間配對"),
        "Or": ("序盤方向", "SGF 與棋色", [], "計算帶方向的序盤序列相似度"),
        "H": ("HumanSL 棋局統計", "3K 早晚段、全盤、抽樣統計", human, "三項子空間分數按 1、0.5、1 混合後逐題標準化"),
        "E": ("棋盤編碼（續訓）", "續訓編碼器的盤級 256 維向量", ["board_encoder_continuation", spaces["encoder_cont"]], "來源子空間配對"),
        "hEL": ("HumanSL 早晚段", "3K EL_all", [human[0]], "64 維子空間配對"),
        "hM": ("HumanSL 全盤均值", "3K M_all", [human[1]], "256 維子空間配對"),
        "hMS": ("HumanSL 抽樣分布", "3K MS", [human[2]], "128 維子空間配對"),
        "Ef": ("棋盤編碼（最終）", "最終編碼器的盤級 256 維向量", ["board_encoder_final", spaces["encoder_final"]], "來源子空間配對"),
        "Ec": ("棋盤餘弦", "最終編碼器的盤級 256 維向量", ["board_encoder_final"], "先正規化各盤，再比對題目與參考盤均值"),
        "head": ("HumanSL 棋手原型", "3K EL_all 與 M_all", [recipe["head_asset"]], "棋色位移與線性投影後比較棋手原型"),
        "moveset": ("著手集合近鄰", "獨立盤序的 3K 逐手 768 維、手數及棋色", [recipe["head_asset"]], "投影至 256 維，只對統計短名單做逐手最近鄰"),
        "KC": ("策略殘差近鄰", "3K policy-centered 384 維", [], "以池內所有著手均值置中，短名單內做逐手最近鄰"),
        "MC": ("策略殘差餘弦", "3K policy-centered 384 維", [], "以池內所有著手均值置中後，比較題目與候選盤均值的餘弦"),
        "BF1": ("策略殘差貝氏因子", "3K policy-centered 384 維", [], "只用參考盤擬合類內與類間共變異，κ=1"),
        "KCw": ("白化策略近鄰", "3K policy-centered 384 維", [], "依參考盤的貝氏共變異白化，於短名單內比對"),
    }
    for key, weight in recipe["weights"].items():
        label, inputs, assets, method = components[key]
        parameters = ("池內參考與查詢著手共同估計無標籤均值"
                      if key in ("KC", "MC", "BF1", "KCw") else _parameters(*assets))
        yield _row(label, inputs, parameters, method, f"evidence/components.npz → {key}",
                   f"evidence/scores.npz（係數 {weight:.8g}）")


def _fixed_rows(group, statistical_coefficients):
    if group == "paired":
        for label, name, arm in (("同棋力配對 CNN", "paired_same_profile", "3K＋3K"),
                                  ("跨棋力配對 CNN", "paired_cross_profile", "3K＋9D")):
            norms = ["paired_3k_normalizer"]
            if name == "paired_cross_profile":
                norms.append("paired_9d_normalizer")
            yield _row(label, arm + "，每通道逐手 768 維", _parameters(name, *norms),
                       "逐通道正規化後依手序串成 1,536 維，遮罩補齊，時序 CNN 輸出原類別 logits",
                       f"{name}.npz → game_logits", "選定的配對讀出與跨棋色修正")
    elif group == "relation":
        for name, role in (("relation_main", "主"), ("relation_auxiliary", "輔")):
            yield _row(f"{role}關係 Transformer", "3K 逐手 raw768、手序、棋色與參考／查詢分組",
                       _parameters(name, name + "_normalizer"),
                       "編碼每盤及兩側棋局集合，交叉注意力後以乘積、絕對差讀出題目×候選分數",
                       f"{name}/scores.npz → scores",
                       "最終基準" if role == "主" else "基礎集成與反項；native 路另產生 256 維 pair_features 供殘差頭使用")
    elif group == "gru":
        yield _row("條件式著手 GRU（兩折）", "3K 棋面及實下點各 384 維，對齊 SGF 最初 50 個己方著手與棋色",
                   _parameters("conditional_choice_fold_0", "conditional_choice_fold_1"),
                   "各折用自身正規化器，比對參考與查詢序列；查詢盤平均後，兩折逐題標準化各占一半",
                   "conditional_choice/gru_scores.npz → scores", "foundation_root.json 的 Q=2 根分數（0.05）")
    elif group == "retrieval":
        yield _row("參考嵌入與著手近鄰", "標準逐手向量及兩個標準 CNN 的原始題目分數",
                   _parameters("reference_embedding", "standard_normalizer"),
                   "正規化平均嵌入計餘弦；兩 CNN 原分平均前 100 位才做查詢著手→參考著手的最近鄰",
                   "reference_moves.npz → reference_embedding、reference_move_match、reference_move_shortlist",
                   "基礎及最終集成的輔助分數")
        coefficient_file = coefficients_path(statistical_coefficients).relative_to(PROJECT_ROOT).as_posix()
        yield _row("統計短名單", "13 路盤級比較與 source_reference_embedding 的 head 分數",
                   f"{coefficient_file} → shortlist_weights",
                   "14 路加權各取前 100 人，限制 moveset、KC、KCw 的逐手最近鄰",
                   "evidence/components.npz → 14 路可重算短名單", "統計集成的 3 路逐手近鄰")
        yield _row("獨立 HumanSL 檢索", "3K raw768、手序與棋色；早晚段及全盤均值共 2,304 維",
                   _parameters("standalone_human_retrieval"), "依來源參數標準化、白棋位移、線性投影至 256 維，比較題目與棋手原型的餘弦，逐題取前 100",
                   "standalone_human_retrieval.npz → scores、shortlist",
                   "banks/inference_inputs.npz → shortlist，selected/move_matching 讀取")
    elif group == "support":
        yield _row("棋力分布密度", "HumanSL 時序 CNN 的盤級 logits，棋色及參考盤",
                   _parameters("temporal_deep50", "source_color_covariance", "source_rank_covariances"),
                   "依棋色及來源棋力共變異估計後驗與候選分數", "rank_density.npz → scores", "按查詢盤數加權的基礎與最終集成")
        yield _row("著手 Bayes 因子", "3K policy-centered、logp 與手數", "同池參考盤（每人 10 盤）擬合",
                   "等權、exp(−ply/80)、√clip(−logp,0.05,8) 三種加權；另建錨定及盤級 Bayes 因子",
                   "bayes_factors.npz、anchored_bayes.npz、game_bayes.npz", "基礎殘差頭、著手控制與 Q=1/2/3 分數修正")
        yield _row("棋局／配對品質", "3K 著手 logp、手數、棋色及參考盤配對",
                   _parameters("source_game_quality_normalizer", "source_pair_quality_normalizer"),
                   "用來源尺度把每盤觀測彙成題目×候選的品質特徵", "quality_pairs.npz → features", "基礎集成的容量殘差頭")
        yield _row("潛在棋手表示與支持修正", "餘弦時序 A 的 2,000 維 logits、棋色及同池參考盤",
                   _parameters("temporal_cosine_a", "source_support_corrector"),
                   "逆映至 256 維，於參考盤擬合分類器；另以來源幾何修正量加到 A 的基準分後逐題標準化",
                   "latent_support/scores.npz → latent_full_width、support_corrected",
                   "Q=1/2/3 混入餘弦 B；Q=5 依 foundation_root.json 與基準做 0.06 混合")


def branch_table(group, *, statistical_coefficients='submitted'):
    """Return a display table of Public2/Private2 inputs, fitted parameters, outputs and consumers.

    Choose cnn, paired, relation, retrieval, statistics, support, gru, foundation or
    selected. Use the selected statistical recipe and the project's dependency catalogue.
    The same configuration applies independently to Public2 and Private2.
    """
    if group == "cnn":
        return pd.DataFrame(_cnn_rows())
    if group == "statistics":
        return pd.DataFrame(_evidence_rows(statistical_coefficients))
    if group == "foundation":
        return foundation_operations()
    if group == "selected":
        return _selected_rules()
    if group not in ("paired", "relation", "retrieval", "support", "gru"):
        raise KeyError(group)
    return pd.DataFrame(_fixed_rows(group, statistical_coefficients))


def _selected_rules():
    settings = _config("ensemble/final.json")
    formulas = {r["name"]: r["formula"] for r in _config("ensemble/refinement_signals.json")["ordered_signals"]}
    dependencies = _config("ensemble/delivery_features.json")["selected_features"]
    # These labels describe the producer's selected readout; final.json owns order and weight.
    methods = {
        "paired_logits_gplda": "同棋力配對 logits 的高斯 PLDA",
        "paired_logits_hellinger": "同棋力配對類別分布的 Hellinger 表示",
        "context_conditioned_move_matching": "候選短名單內比對著手，扣除相應局面背景",
        "reverse_reference_game_matching": "由參考棋局反向比對查詢集",
        "forward_query_game_matching": "由查詢棋局向候選參考集比對",
        "surprisal_stratified_choice_ce": "按著手意外度分組，以交叉熵分類",
        "phase_stratified_choice_gplda": "將四個棋局階段分開，以高斯 PLDA 配對",
        "choice_supervector_gplda": "合併各層著手統計，以高斯 PLDA 配對",
        "temporal_cnn_residual": "微調 CNN A 與餘弦 A 的差值",
        "temporal_cnn_additive": "微調 CNN B 的題目分數",
        "rare_corner_sequence_bm25": "角部罕見定式的 BM25 餘弦",
        "sgf_choice_early_fusion_gplda": "合併序盤 SGF 與 3K 著手統計，再投影與配對",
        "choice_supervector_ce_correction": "著手統計的參考盤交叉熵分類器",
        "wide_context_vlad_gplda": "32 群局面 VLAD、0.8 倍 16 群著手 VLAD 與 0.7 倍逐手加權平均，串接後做 PCA 與高斯 PLDA",
        "context_occupancy_ce_correction": "按手序和著手 logp 加權 16 個局面群的佔比，再以交叉熵分類",
        "choice_fisher_vector_gplda": "16 群著手的一、二階 Fisher 向量經 PCA 與高斯 PLDA",
        "cnn_reference_ce_adaptive_normalization_correction": "配對 CNN 的參考分類器，以 150 個非自身參照做自適應標準化",
        "dual_vlad_rbf_normalization_correction": "雙通道 VLAD 的徑向基底核迴歸與留一標準化",
        "expert_choice_vlad_gplda": "9D 著手的 32 群 VLAD 與高斯 PLDA",
        "expert_behavior_dynamics_gplda": "9D 策略統計的動態變化與高斯 PLDA",
        "whole_board_opening_tfidf_gplda": "前 24 手全盤佈局的 TF-IDF 與高斯 PLDA",
        "choice_kernel_gplda": "3K 的 384 維著手核表示與高斯 PLDA",
        "length_weighted_choice_bayes_plda": "依棋局長度加權的著手 Bayes PLDA",
        "choice_lda_cosine_score_mean": "判別投影後取著手餘弦分數的均值",
        "query_aware_choice_bayes_plda": "依題目盤數調整公式的著手 Bayes PLDA",
        "paired_policy_cnn_cross_color_subspace": "合併兩個配對 CNN，作跨棋色子空間配對",
        "dual_vlad_within_color_plda": "雙通道 VLAD 先按棋色置中，再作 PLDA",
        "sgf_macro_board_ce": "全盤 SGF 統計按棋色標準化，以交叉熵分類",
        "choice_diagonal_covariance_bayes_plda": "著手對角共變異的雙共變異 PLDA",
        "expert_choice_mean_bayes_plda": "9D 著手的加權均值與雙共變異 PLDA",
        "joint_multimodal_ce": "合併共變異與雙線性特徵，以交叉熵分類",
    }
    features_labels = {
        "standalone_human_retrieval_top100": "獨立檢索前 100",
        "paired_same_profile_game_logits": "3K＋3K logits",
        "paired_cross_profile_game_logits": "3K＋9D logits",
        "temporal_tuned_a_game_logits": "微調 A logits",
        "temporal_tuned_b_game_logits": "微調 B logits",
        "nonlinear_normalization_vlad": "雙通道 VLAD",
        "sgf_target_color": "棋色",
        "sgf_corner_move_tokens": "SGF 角部序列", "sgf_early_move_tokens": "SGF 序盤序列",
        "sgf_board_opening_tokens": "SGF 全盤佈局", "sgf_macro_board_features": "SGF 全盤統計",
        "humansl_9d_archived_logp_entropy_maxp_win_score": "9D 策略五項統計",
    }
    for profile in ("3k", "9d"):
        for key, label in (("raw768", "逐手 768 維"), ("policy_centered384", "策略殘差 384 維"), ("logp", "著手 logp")):
            features_labels[f"humansl_{profile}_archived_{key}"] = f"{profile.upper()} {label}"
    rows = []
    for name, method, depth, _, coefficient, _ in settings["rules"]:
        if name in settings["active32"]:
            features = [features_labels[feature] for feature in dependencies[name]]
            rows.append({"順序": len(rows) + 1, "讀出方法": methods[method], "selected/scores.npz 欄位": name, "查詢盤數": depth,
                         "分支輸入": "、".join(features), "係數": coefficient, "更新本題分數": formulas[name]})
    return pd.DataFrame(rows)


def foundation_operations():
    """List the ordered foundation updates, their depth, coefficients and parameter files."""
    heads = _config("ensemble/foundation_preanchor_heads.json")
    first = [(r["family"], r["name"], r["mode"], r["value"]) for r in heads]
    second = [(stage["models"], r["checkpoint"], r["mode"], r["value"])
              for stage in _config("ensemble/foundation_capacity_heads.json")["stages"]
              for r in stage["rules"].values() if r is not None]
    later_assets = {
        "conditional_choice_pooling": [],
        "whitened_choice_contrast": ["later6::whitened_choice_linear_readouts::" + key + "_coefficients"
                                      for key in ("KC_evidence_s50", "BF_baseline_s50")],
        "game_bayes_control": ["later6::game_bayes_linear_heads::KC_control6_s0_coefficients"],
        "color_gate_contrast": ["later6::color_gate_heads::" + key + "_coefficients"
                                for key in ("augmented_gate_s10", "original_global_s10")]
                               + ["later6::color_gate_clip::source_gate_clip_before_AB"],
        "cross_profile_rawmove_contrast": ["move_evidence::source_coefficients"],
        "shared_paired_projection": ["paired_same_profile"],
    }
    later_terms = {
        "conditional_choice_pooling": "0.2 × 五盤條件式著手配對分",
        "whitened_choice_contrast": "0.5 ×（白化著手線性讀出 Z − Bayes 對照 Z）",
        "game_bayes_control": "0.05 × 盤級 Bayes 控制頭 Z",
        "color_gate_contrast": "有棋色門控模型 Z − 原全域模型 Z",
        "cross_profile_rawmove_contrast": "跨棋力逐手線性頭 Z − 對照頭 Z",
        "shared_paired_projection": "−0.05 × 同棋力配對共同投影 Z",
    }
    rows = []
    for phase, spec in (("preanchor", first), ("capacity", second), ("later", [])):
        for i, op in enumerate(_config(f"ensemble/foundation_{phase}_operations.json")):
            if i < len(spec):
                family, checkpoint, mode, weight = spec[i]
                assets = [f"sourcehead::{family}::{checkpoint}", f"{family}::source_normalizer.npz"]
                if family == "candidate_context_midrank":
                    assets.append(f"{family}::source_context_normalizer.npz")
                definition = {"delta": "Z(讀出) − Z(輔關係分)", "bounded_delta": "讀出 − Z(輔關係分)",
                              "mixture": "Z(讀出)"}[mode]
                term = f"{weight:g} ×（{definition}）"
            elif phase == "preanchor":
                assets, term = ["relation_auxiliary"], "0.5 ×（FP32 仿射讀出 Z − 原關係 Z）"
            else:
                assets = later_assets[op["stage"]]
                term = later_terms[op["stage"]]
                if op["stage"] == "cross_profile_rawmove_contrast":
                    weight = {1: "−0.5", 2: "−1"}[op["q"]]
                    term = f"{weight} ×（{term}）"
            rows.append({"順序": len(rows) + 1, "階段": phase, "名稱": op["stage"], "查詢盤數": op["q"],
                         "父分數": ("Z(前一步)" if op["kind"] == "normalized" else "前一步")
                                  + f" × {op['coefficient']:g}", "加上的修正": term,
                         "擬合資產": _parameters(*assets) if assets else "同池著手比對的 Q5 分數"})
    return pd.DataFrame(rows)


def assignment_example(pool_dir, question_id=None, *, statistical_coefficients='submitted'):
    """Show the three shortlists for one question from the current pool's scores.

    Pass the pool output directory after selected-producer inference. Use the first
    question by default. Return the first five and the 100th candidate in each
    shortlist, including candidate IDs and scores. Match question/candidate axes
    explicitly and check the shortlist passed to move matching. Read no gold CSV.
    """
    root = Path(pool_dir)
    with np.load(root / "banks/inference_inputs.npz", allow_pickle=False) as bank:
        candidates = bank["candidates"]
        question_ids = bank["question_ids"]
        qid = str(question_ids[0] if question_id is None else question_id)
        i = question_ids.tolist().index(qid)
        query_rows = bank["question_game_rows"][i]
        keys = "、".join(bank["game_keys"][query_rows[query_rows >= 0]])
        official_shortlist = bank["shortlist"][i]

    def read_row(filename, name):
        with np.load(root / filename, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["candidates"], candidates)
            j = data["question_ids"].tolist().index(qid)
            return data[name][j]

    cnn = (read_row("temporal_balanced2000_scores.npz", "raw_scores")
           + read_row("temporal_residual1000_scores.npz", "raw_scores")) / 2
    cnn_short = read_row("reference_moves.npz", "reference_move_shortlist")
    np.testing.assert_array_equal(cnn_short, np.argsort(-cnn, kind="stable")[:100])
    recipe, _ = read_coefficients(statistical_coefficients)
    weights = recipe["shortlist_weights"]
    with np.load(root / "evidence/components.npz", allow_pickle=False) as components:
        np.testing.assert_array_equal(components["candidates"], candidates)
        j = components["question_ids"].tolist().index(qid)
        evidence = sum(w * components[k][j] for k, w in weights.items())
    independent = read_row("standalone_human_retrieval.npz", "scores")
    np.testing.assert_array_equal(official_shortlist, read_row("standalone_human_retrieval.npz", "shortlist"))
    np.testing.assert_array_equal(official_shortlist, np.argsort(-independent)[:100])
    rows = []
    for label, values, indices in (("標準 CNN → 參考著手近鄰", cnn, cnn_short),
                                   ("14 路統計 → 統計著手近鄰", evidence, np.argsort(-evidence)[:100]),
                                   ("獨立檢索 → 著手比對", independent, official_shortlist)):
        for rank in (1, 2, 3, 4, 5, 100):
            col = int(indices[rank - 1])
            rows.append({"題目": qid, "查詢盤鍵": keys, "分派依據與用途": label, "分派名次": rank,
                         "候選欄（從 0 起）": col, "候選棋手": candidates[col], "分派分數": values[col]})
    return pd.DataFrame(rows)


def ranking_example(pool_dir, question_id=None):
    """Trace one question's five submitted candidates through the current pool's scores.

    Look up every component by question and candidate ID. Return component scores,
    ranks before and after the pool's capacity constraint, and candidate IDs. With
    no question specified, use the first where Cap2 changed first place, or the first
    question when it changed none. Read only completed per-pool inference outputs.
    """
    root = Path(pool_dir)
    with np.load(root / "final_scores.npz", allow_pickle=False) as final:
        qids, candidates = final["question_ids"], final["candidates"]
        scores, top5 = final["scores"], final["top5"]
        if question_id is None:
            changed = np.flatnonzero(scores.argmax(1) != top5[:, 0])
            i = int(changed[0]) if changed.size else 0
        else:
            i = qids.tolist().index(str(question_id))
        qid, cols = str(qids[i]), top5[i]
        ranks = np.argsort(np.argsort(-scores[i], kind="stable"))
        output = {"題目": qid, "查詢盤數": int(final["num_games"][i]), "候選棋手": candidates[cols]}
    for label, filename, key in (
        ("標準 CNN", "cnn_scores.npz", "standard_temporal"),
        ("19 路統計", "evidence/scores.npz", "scores"),
        ("主關係網路", "relation_main/scores.npz", "scores"),
        ("根分數", "foundation/scores.npz", "conditional_choice_root"),
        ("基礎修正後", "foundation/scores.npz", "refinement_foundation"),
    ):
        with np.load(root / filename, allow_pickle=False) as part:
            j = part["question_ids"].tolist().index(qid)
            candidate_index = {candidate: n for n, candidate in enumerate(part["candidates"].tolist())}
            output[label] = part[key][j, [candidate_index[name] for name in candidates[cols]]]
    output.update({"集成分數": scores[i, cols], "原始名次": ranks[cols] + 1, "容量分派後名次": np.arange(1, 6)})
    return pd.DataFrame(output)
