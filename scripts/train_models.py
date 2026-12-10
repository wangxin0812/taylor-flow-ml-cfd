"""Run the original grouped model-training workflow and export normalized outputs."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from taylor_flow_ml.artifacts import repository_root

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=repository_root()/'data/raw/simulation_measurements.xlsx')
    parser.add_argument('--output-dir',type=Path,default=repository_root()/'runs/training')
    args=parser.parse_args()
    # Install the pinned dependencies listed in requirements.txt before running.

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except Exception:
        StratifiedGroupKFold = None  # fallback for older scikit-learn

    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        r2_score, mean_absolute_error, mean_squared_error,
        roc_auc_score, average_precision_score,
        f1_score, balanced_accuracy_score, confusion_matrix,
        RocCurveDisplay, PrecisionRecallDisplay
    )

    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.ensemble import (
        RandomForestRegressor, RandomForestClassifier,
        GradientBoostingRegressor, GradientBoostingClassifier
    )
    from sklearn.svm import SVR, SVC
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.inspection import permutation_importance, PartialDependenceDisplay
    from sklearn.model_selection import learning_curve
    from sklearn.calibration import CalibrationDisplay

    import joblib

    # ========= 你只改这里 =========
    DATA_PATH = str(args.input.resolve())
    OUT_DIR = str(args.output_dir.resolve() / "working_outputs")
    RANDOM_STATE = 0

    # 二维设定：另一维高度固定 1 mm
    H_FIXED_M = 1e-3

    # 若你没密度列 rho，就先近似常数（论文里说明假设）
    RHO_L = 1000.0  # kg/m^3

    # 特征开关
    USE_WE  = False  # 不建议与 Re、Ca 同时用（We = Re*Ca），默认 False
    USE_CHI = True   # chi=Ug/Ul（与phi/lam相关，但有时有用），默认 True

    # 输出图片格式
    FIG_FORMATS = ["png", "pdf", "svg"]

    EPS = 1e-12

    def ensure_dir(p):
        os.makedirs(p, exist_ok=True)
        return p

    DIR_DATASET = ensure_dir(os.path.join(OUT_DIR, "01_dataset"))
    DIR_CORR    = ensure_dir(os.path.join(OUT_DIR, "02_corr"))
    DIR_SPLIT   = ensure_dir(os.path.join(OUT_DIR, "03_split"))
    DIR_MODELS  = ensure_dir(os.path.join(OUT_DIR, "04_models"))
    DIR_SHAP    = ensure_dir(os.path.join(OUT_DIR, "05_shap"))
    DIR_EXTRA   = ensure_dir(os.path.join(OUT_DIR, "06_extra_figs"))

    def save_fig(prefix):
        for ext in FIG_FORMATS:
            plt.savefig(f"{prefix}.{ext}", dpi=300)


    df_raw = pd.read_excel(DATA_PATH)
    print("Rows:", len(df_raw))
    print("Columns:", df_raw.columns.tolist())

    # 检查关键列缺失
    check_cols = ["LL(m)", "LG(m)", "V(pa·s)", "ST(N/m)", "QL(ml/min)", "QG(ml/min)", "LL(um)", "LG(um)", "type"]
    miss = df_raw[check_cols].isna().sum()
    print("\nMissing counts:\n", miss)

    # 看看 type 的分布
    print("\nType value counts:\n", df_raw["type"].astype(str).str.upper().str.strip().value_counts(dropna=False))

    def build_dimensionless_dataset(df: pd.DataFrame) -> pd.DataFrame:
        wl = df["LL(m)"].astype(float).to_numpy()      # 主通道宽度 (m)
        wg = df["LG(m)"].astype(float).to_numpy()      # 支道宽度 (m)
        mu = df["V(pa·s)"].astype(float).to_numpy()    # 粘度 (Pa*s)
        sigma = df["ST(N/m)"].astype(float).to_numpy() # 表面张力 (N/m)

        Ql_mlmin = df["QL(ml/min)"].astype(float).to_numpy()
        Qg_mlmin = df["QG(ml/min)"].astype(float).to_numpy()

        Ll_um = df["LL(um)"].astype(float).to_numpy()
        Lg_um = df["LG(um)"].astype(float).to_numpy()

        # 单位换算
        Ql = Ql_mlmin * 1e-6 / 60.0  # m^3/s
        Qg = Qg_mlmin * 1e-6 / 60.0  # m^3/s
        Ll = Ll_um * 1e-6            # m
        Lg = Lg_um * 1e-6            # m

        # 表观速度（二维设定：高度 = 1mm）
        A_l = wl * H_FIXED_M
        A_g = wg * H_FIXED_M
        Ul = Ql / (A_l + EPS)
        Ug = Qg / (A_g + EPS)

        # 无量纲数（特征长度用 wl）
        Re = RHO_L * Ul * wl / (mu + EPS)
        Ca = (mu * Ul) / (sigma + EPS)
        We = RHO_L * (Ul**2) * wl / (sigma + EPS)  # = Re*Ca

        # 几何比/流量比/速度比
        lam = wg / (wl + EPS)         # λ = wg/wl
        phi = Qg / (Ql + EPS)         # φ = Qg/Ql
        chi = Ug / (Ul + EPS)         # χ = Ug/Ul = φ/λ

        # 无量纲目标
        Ll_star = Ll / (wl + EPS)
        Lg_star = Lg / (wl + EPS)

        # 分类标签
        y_cls = (df["type"].astype(str).str.upper().str.strip() == "YES").astype(int).to_numpy()

        out = df.copy()

        # 特征（原值 + log）
        out["Re"] = Re
        out["Ca"] = Ca
        out["We"] = We
        out["lam_wg_over_wl"] = lam
        out["phi_Qg_over_Ql"] = phi
        out["chi_Ug_over_Ul"] = chi

        out["logRe"] = np.log10(Re + EPS)
        out["logCa"] = np.log10(Ca + EPS)
        out["logLam"] = np.log10(lam + EPS)
        out["logPhi"] = np.log10(phi + EPS)
        out["logChi"] = np.log10(chi + EPS)
        out["logWe"] = np.log10(We + EPS)

        # 目标（含 log）
        out["Ll_star"] = Ll_star
        out["Lg_star"] = Lg_star
        out["Lsum_star"] = Ll_star + Lg_star
        out["logLl_star"] = np.log(Ll_star + EPS)
        out["logLg_star"] = np.log(Lg_star + EPS)
        out["logLsum_star"] = np.log(out["Lsum_star"] + EPS)

        out["y_circulation"] = y_cls

        # 分组ID：几何+物性（防止泄漏）
        out["group_id"] = (
            pd.Series(np.round(wl, 12), index=df.index).astype(str) + "_" +
            pd.Series(np.round(wg, 12), index=df.index).astype(str) + "_" +
            pd.Series(np.round(mu, 12), index=df.index).astype(str) + "_" +
            pd.Series(np.round(sigma, 12), index=df.index).astype(str)
        )
        return out

    df_dim = build_dimensionless_dataset(df_raw)

    # 导出无量纲数据集
    dim_path = os.path.join(DIR_DATASET, "dimensionless_dataset.xlsx")
    df_dim.to_excel(dim_path, index=False)
    print("[OK] Exported:", dim_path)

    df_dim.head()


    def plot_corr_heatmap(df: pd.DataFrame, cols, method: str, title: str, out_prefix: str):
        data = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
        corr = data.corr(method=method)

        plt.figure(figsize=(10, 8))
        im = plt.imshow(corr.to_numpy(), aspect="auto")
        plt.colorbar(im)
        plt.xticks(range(len(cols)), cols, rotation=90)
        plt.yticks(range(len(cols)), cols)
        plt.title(title)

        # 标注数值（可注释掉以提速）
        for i in range(len(cols)):
            for j in range(len(cols)):
                plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)

        plt.tight_layout()
        save_fig(os.path.join(DIR_CORR, f"{out_prefix}_{method}"))
        plt.close()

    # 你用于 ML 的特征列（默认避免冗余：不把 logWe 与 logRe+logCa 同时强制）
    feature_cols = ["logRe", "logCa", "logLam", "logPhi"]
    if USE_CHI:
        feature_cols += ["logChi"]
    if USE_WE:
        feature_cols += ["logWe"]  # 若启用 We，建议你考虑删掉 logRe 或 logCa

    corr_cols = feature_cols + ["Ll_star", "Lg_star", "Lsum_star", "y_circulation"]

    plot_corr_heatmap(df_dim, corr_cols, "pearson", "Correlation (Pearson)", "corr_heatmap")
    plot_corr_heatmap(df_dim, corr_cols, "spearman", "Correlation (Spearman)", "corr_heatmap")
    print("[OK] Correlation heatmaps saved to:", DIR_CORR)


    def group_train_test_split(df: pd.DataFrame, test_size=0.2):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
        idx = np.arange(len(df))
        groups = df["group_id"].to_numpy()
        tr, te = next(gss.split(idx, groups=groups))
        df_tr = df.iloc[tr].copy()
        df_te = df.iloc[te].copy()
        return df_tr, df_te

    df_tr, df_te = group_train_test_split(df_dim, test_size=0.2)

    train_path = os.path.join(DIR_SPLIT, "train_split.xlsx")
    test_path  = os.path.join(DIR_SPLIT, "test_split.xlsx")
    df_tr.to_excel(train_path, index=False)
    df_te.to_excel(test_path, index=False)

    print("[OK] Train:", len(df_tr), "Test:", len(df_te))
    print("Saved:", train_path, test_path)


    def try_import_xgb():
        try:
            import xgboost as xgb
            return xgb
        except Exception as e:
            print("[WARN] xgboost not available -> skip XGB. Error:", e)
            return None

    def make_reg_models():
        models = {
            "DT":  DecisionTreeRegressor(random_state=RANDOM_STATE),
            "RF":  RandomForestRegressor(n_estimators=800, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
            "GBR": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
            "SVR_RBF": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", SVR(C=10.0, gamma="scale", epsilon=0.05))
            ])
        }
        xgb = try_import_xgb()
        if xgb is not None:
            models["XGB"] = xgb.XGBRegressor(
                n_estimators=1500, max_depth=5, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1
            )
        return models

    def make_cls_models():
        models = {
            "Logit": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE))
            ]),
            "DT": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            "RF": RandomForestClassifier(n_estimators=1200, min_samples_leaf=2, n_jobs=-1,
                                         random_state=RANDOM_STATE, class_weight="balanced_subsample"),
            "GBR": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "SVC_RBF": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", SVC(C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=RANDOM_STATE))
            ])
        }
        xgb = try_import_xgb()
        if xgb is not None:
            # scale_pos_weight 可按 (neg/pos) 粗设；这里先 1.0，你也可改成更合理的比值
            models["XGB"] = xgb.XGBClassifier(
                n_estimators=1500, max_depth=5, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1,
                scale_pos_weight=1.0
            )
        return models

    reg_models = make_reg_models()
    cls_models = make_cls_models()

    print("Regression models:", list(reg_models.keys()))
    print("Classification models:", list(cls_models.keys()))


    # =========================
    # 超参数调参工具（回归 + 分类）
    # - 回归：以 “原始空间 L* = exp(logL*) 的 R2” 为调参目标（与你最终评估一致）
    # - 分类：以 PR-AUC(average_precision) 为调参目标（与 metrics_cls 的排序一致）
    # - 交叉验证：严格 group-aware；分类采用 StratifiedGroupKFold 保持类别比例
    # =========================

    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.metrics import make_scorer
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except Exception:
        StratifiedGroupKFold = None

    import re
    import pandas as pd

    # 可选：使用 scipy.stats 的分布做 log-uniform / randint 采样（更适合超参搜索）
    try:
        from scipy.stats import loguniform, randint, uniform
    except Exception:
        loguniform = randint = uniform = None

    def r2_on_exp_space(y_true_log, y_pred_log):
        """回归调参用：在原始空间 L*=exp(logL*) 上计算 R2。
        为避免极端参数导致 exp 溢出，这里做轻量 clip（不影响正常数值区间）。
        """
        y_true_log = np.asarray(y_true_log, dtype=float)
        y_pred_log = np.asarray(y_pred_log, dtype=float)
        y_true = np.exp(np.clip(y_true_log, -50, 50))
        y_pred = np.exp(np.clip(y_pred_log, -50, 50))
        return r2_score(y_true, y_pred)

    R2_EXP_SCORER = make_scorer(r2_on_exp_space, greater_is_better=True)

    def _safe_n_splits(groups, desired=5):
        ng = len(np.unique(groups))
        return max(2, min(desired, ng))

    def _safe_n_splits_stratified_group(y, groups, desired=5):
        """StratifiedGroupKFold 可用的安全折数：每个类别至少要有 n_splits 个不同 group。"""
        y = np.asarray(y)
        groups = np.asarray(groups)
        ng = len(np.unique(groups))
        cls = np.unique(y)
        per_cls = []
        for c in cls:
            per_cls.append(len(np.unique(groups[y == c])))
        min_g = int(np.min(per_cls)) if len(per_cls) else 0
        return max(2, min(int(desired), int(ng), int(min_g)))


    def _wrap_reg_model_for_search(mname, model):
        """
        统一变成 Pipeline，便于用 'm__' 前缀写参数空间：
        - Ridge：必须加 StandardScaler，否则 alpha 会被特征尺度污染
        - 其他非 Pipeline：统一加 SimpleImputer
        """
        if isinstance(model, Pipeline):
            return model

        if mname == "Ridge":
            return Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", model),
            ])

        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", model),
        ])

    def _wrap_cls_model_for_search(cname, clf):
        """
        分类模型：非 Pipeline 的树模型统一加 SimpleImputer；
        Logit/SVC 本来就是 imp+sc+model，不做额外包裹。
        """
        if isinstance(clf, Pipeline):
            return clf
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", clf),
        ])

    def get_param_space_for_reg(mname):
        """
        回归参数空间（RandomizedSearchCV）
        - 优先使用 scipy.stats 的分布（loguniform/randint/uniform）做更“连续”的采样；
          若 scipy 不可用，则退回离散列表。
        - 目标：在小样本下增强泛化（更强正则/更合理范围），同时给足探索宽度。
        """
        use_dist = (loguniform is not None) and (randint is not None) and (uniform is not None)

        if mname == "DT":
            if use_dist:
                return {
                    "m__max_depth": [None] + list(range(2, 17)),
                    "m__min_samples_split": randint(2, 31),
                    "m__min_samples_leaf": randint(1, 21),
                    "m__max_features": [None, "sqrt", "log2", 0.5, 0.8],
                    "m__ccp_alpha": loguniform(1e-8, 5e-2),
                    "m__min_impurity_decrease": loguniform(1e-9, 1e-2),
                }
            return {
                "m__max_depth": [None, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16],
                "m__min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
                "m__min_samples_leaf": [1, 2, 3, 4, 6, 8, 10, 15, 20],
                "m__max_features": [None, "sqrt", "log2", 0.5, 0.8],
                "m__ccp_alpha": [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2],
                "m__min_impurity_decrease": [0.0, 1e-9, 1e-7, 1e-5, 1e-3],
            }

        if mname == "RF":
            if use_dist:
                return {
                    "m__n_estimators": randint(400, 2201),
                    "m__max_depth": [None] + list(range(3, 21)),
                    "m__min_samples_split": randint(2, 31),
                    "m__min_samples_leaf": randint(1, 21),
                    "m__max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.8, 1.0],
                    "m__bootstrap": [True, False],
                }
            return {
                "m__n_estimators": [400, 800, 1200, 1600, 2000],
                "m__max_depth": [None, 4, 6, 8, 10, 12, 14, 18, 20],
                "m__min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
                "m__min_samples_leaf": [1, 2, 3, 4, 6, 8, 10, 15, 20],
                "m__max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.8, 1.0],
                "m__bootstrap": [True, False],
            }

        if mname == "GBR":
            if use_dist:
                return {
                    "m__n_estimators": randint(200, 4001),
                    "m__learning_rate": loguniform(5e-3, 3e-1),
                    "m__max_depth": randint(2, 8),
                    "m__subsample": uniform(0.55, 0.45),  # 0.55~1.0
                    "m__min_samples_split": randint(2, 31),
                    "m__min_samples_leaf": randint(1, 21),
                    "m__max_features": [None, "sqrt", "log2", 0.4, 0.6, 0.8, 1.0],
                    "m__loss": ["squared_error", "absolute_error", "huber"],
                }
            return {
                "m__n_estimators": [200, 400, 800, 1200, 2000, 3000, 4000],
                "m__learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1, 0.2],
                "m__max_depth": [2, 3, 4, 5, 6, 7],
                "m__subsample": [0.6, 0.8, 1.0],
                "m__min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
                "m__min_samples_leaf": [1, 2, 4, 6, 8, 10, 15, 20],
                "m__max_features": [None, "sqrt", "log2", 0.4, 0.6, 0.8, 1.0],
                "m__loss": ["squared_error", "absolute_error", "huber"],
            }

        if mname == "Ridge":
            if use_dist:
                return {"m__alpha": loguniform(1e-6, 1e6)}
            return {"m__alpha": np.logspace(-6, 6, 25).tolist()}

        if mname == "SVR_RBF":
            # 已 StandardScaler：gamma 采用数值 log-uniform 更直接；epsilon 也用 log-uniform 更合适
            if use_dist:
                return {
                    "m__C": loguniform(1e-2, 3e3),
                    "m__gamma": loguniform(1e-4, 30.0),
                    "m__epsilon": loguniform(1e-4, 3e-1),
                }
            return {
                "m__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000],
                "m__gamma": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
                "m__epsilon": [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
            }

        if mname == "XGB":
            # XGB 对小数据很容易过拟合：扩大正则/采样/深度范围，并让 lr 与 n_estimators 有足够组合
            if use_dist:
                return {
                    "m__n_estimators": randint(300, 4501),
                    "m__max_depth": randint(2, 11),
                    "m__learning_rate": loguniform(5e-3, 3e-1),
                    "m__subsample": uniform(0.55, 0.45),        # 0.55~1.0
                    "m__colsample_bytree": uniform(0.55, 0.45),
                    "m__colsample_bynode": uniform(0.55, 0.45),
                    "m__min_child_weight": loguniform(0.5, 30.0),
                    "m__reg_alpha": loguniform(1e-8, 5.0),
                    "m__reg_lambda": loguniform(1e-2, 80.0),
                    "m__gamma": loguniform(1e-8, 5.0),
                }
            return {
                "m__n_estimators": [300, 500, 800, 1200, 1600, 2200, 3000, 4000],
                "m__max_depth": [2, 3, 4, 5, 6, 8, 10],
                "m__learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1, 0.2],
                "m__subsample": [0.6, 0.8, 1.0],
                "m__colsample_bytree": [0.6, 0.8, 1.0],
                "m__colsample_bynode": [0.6, 0.8, 1.0],
                "m__min_child_weight": [0.5, 1, 2, 3, 5, 7, 10, 20, 30],
                "m__reg_alpha": [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 5.0],
                "m__reg_lambda": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 80.0],
                "m__gamma": [0.0, 1e-8, 1e-4, 1e-3, 0.01, 0.1, 0.3, 1.0, 3.0, 5.0],
            }

        return None

    def get_param_space_for_cls(cname):
        """
        分类参数空间（RandomizedSearchCV）
        - 目标：提升 PR-AUC（average_precision），同时避免小样本下过拟合。
        - 优先使用 scipy.stats 分布；无 scipy 则退回离散列表。
        """
        use_dist = (loguniform is not None) and (randint is not None) and (uniform is not None)

        if cname == "Logit":
            # 已 StandardScaler；C 用 log-uniform 更合适
            if use_dist:
                return {
                    "m__C": loguniform(1e-3, 1e3),
                    "m__penalty": ["l2"],
                    "m__solver": ["lbfgs"],
                }
            return {
                "m__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000],
                "m__penalty": ["l2"],
                "m__solver": ["lbfgs"],
            }

        if cname == "DT":
            # class_weight 已在模型里设置 balanced
            if use_dist:
                return {
                    "m__max_depth": [None] + list(range(2, 17)),
                    "m__min_samples_split": randint(2, 31),
                    "m__min_samples_leaf": randint(1, 21),
                    "m__max_features": [None, "sqrt", "log2", 0.5, 0.8],
                    "m__ccp_alpha": loguniform(1e-8, 5e-2),
                    "m__min_impurity_decrease": loguniform(1e-9, 1e-2),
                }
            return {
                "m__max_depth": [None, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16],
                "m__min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
                "m__min_samples_leaf": [1, 2, 3, 4, 6, 8, 10, 15, 20],
                "m__max_features": [None, "sqrt", "log2", 0.5, 0.8],
                "m__ccp_alpha": [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2],
                "m__min_impurity_decrease": [0.0, 1e-9, 1e-7, 1e-5, 1e-3],
            }

        if cname == "RF":
            # balanced_subsample 已在模型里
            if use_dist:
                return {
                    "m__n_estimators": randint(400, 2401),
                    "m__max_depth": [None] + list(range(3, 21)),
                    "m__min_samples_split": randint(2, 31),
                    "m__min_samples_leaf": randint(1, 21),
                    "m__max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.8, 1.0],
                    "m__bootstrap": [True, False],
                }
            return {
                "m__n_estimators": [400, 800, 1200, 1600, 2000, 2400],
                "m__max_depth": [None, 4, 6, 8, 10, 12, 14, 18, 20],
                "m__min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
                "m__min_samples_leaf": [1, 2, 3, 4, 6, 8, 10, 15, 20],
                "m__max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.8, 1.0],
                "m__bootstrap": [True, False],
            }

        if cname == "GBR":
            # GradientBoostingClassifier：适当扩大 n_estimators 与正则相关参数
            if use_dist:
                return {
                    "m__n_estimators": randint(200, 4001),
                    "m__learning_rate": loguniform(5e-3, 3e-1),
                    "m__max_depth": randint(2, 6),
                    "m__subsample": uniform(0.55, 0.45),
                    "m__min_samples_split": randint(2, 31),
                    "m__min_samples_leaf": randint(1, 21),
                    "m__max_features": [None, "sqrt", "log2", 0.4, 0.6, 0.8, 1.0],
                }
            return {
                "m__n_estimators": [200, 400, 800, 1200, 2000, 3000, 4000],
                "m__learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1, 0.2],
                "m__max_depth": [2, 3, 4, 5],
                "m__subsample": [0.6, 0.8, 1.0],
                "m__min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
                "m__min_samples_leaf": [1, 2, 4, 6, 8, 10, 15, 20],
                "m__max_features": [None, "sqrt", "log2", 0.4, 0.6, 0.8, 1.0],
            }

        if cname == "SVC_RBF":
            # 已 StandardScaler；C/gamma 用 log-uniform；probability=True 会更慢，但你需要概率输出
            if use_dist:
                return {
                    "m__C": loguniform(1e-2, 3e3),
                    "m__gamma": loguniform(1e-4, 30.0),
                }
            return {
                "m__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000],
                "m__gamma": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
            }

        if cname == "XGB":
            # XGBClassifier：增加正则与采样参数；也可以在模型构建时设置更合理的 scale_pos_weight
            if use_dist:
                return {
                    "m__n_estimators": randint(300, 4501),
                    "m__max_depth": randint(2, 11),
                    "m__learning_rate": loguniform(5e-3, 3e-1),
                    "m__subsample": uniform(0.55, 0.45),
                    "m__colsample_bytree": uniform(0.55, 0.45),
                    "m__colsample_bynode": uniform(0.55, 0.45),
                    "m__min_child_weight": loguniform(0.5, 30.0),
                    "m__reg_alpha": loguniform(1e-8, 5.0),
                    "m__reg_lambda": loguniform(1e-2, 80.0),
                    "m__gamma": loguniform(1e-8, 5.0),
                    "m__scale_pos_weight": [1.0, 1.5, 2.0, 3.0, 5.0],
                }
            return {
                "m__n_estimators": [300, 500, 800, 1200, 1600, 2200, 3000, 4000],
                "m__max_depth": [2, 3, 4, 5, 6, 8, 10],
                "m__learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1, 0.2],
                "m__subsample": [0.6, 0.8, 1.0],
                "m__colsample_bytree": [0.6, 0.8, 1.0],
                "m__colsample_bynode": [0.6, 0.8, 1.0],
                "m__min_child_weight": [0.5, 1, 2, 3, 5, 7, 10, 20, 30],
                "m__reg_alpha": [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 5.0],
                "m__reg_lambda": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 80.0],
                "m__gamma": [0.0, 1e-8, 1e-4, 1e-3, 0.01, 0.1, 0.3, 1.0, 3.0, 5.0],
                "m__scale_pos_weight": [1.0, 1.5, 2.0, 3.0, 5.0],
            }

        return None

    def export_cv_results(search, out_path, top_n=50):
        """导出 RandomizedSearchCV 的 CV 分数分布（mean±std + 各折 split 分数）"""
        try:
            cvres = pd.DataFrame(search.cv_results_)
            if "params" in cvres.columns:
                cvres["params"] = cvres["params"].apply(lambda d: str(d))
            split_cols = sorted([c for c in cvres.columns if re.match(r"split\d+_test_score", c)])
            keep = [c for c in [
                "rank_test_score", "mean_test_score", "std_test_score",
                "mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time",
                "params"
            ] if c in cvres.columns] + split_cols
            cvres = cvres[keep].sort_values("rank_test_score", ascending=True).head(int(top_n))
            ensure_dir(os.path.dirname(out_path))
            cvres.to_excel(out_path, index=False)
        except Exception as e:
            print(f"[WARN] export_cv_results failed for {out_path}: {e}")


    def tune_one_reg_model(mname, base_model, Xtr, ytr_log, groups_tr,
                           n_splits=5, n_iter=180, verbose=0,
                           cv_results_path=None, top_n=50):
        wrapped = _wrap_reg_model_for_search(mname, base_model)
        space = get_param_space_for_reg(mname)
        if space is None:
            wrapped.fit(Xtr, ytr_log)
            return wrapped, {"model": mname, "tuned": False}

        n_splits = _safe_n_splits(groups_tr, desired=n_splits)
        cv = GroupKFold(n_splits=n_splits)

        search = RandomizedSearchCV(
            estimator=wrapped,
            param_distributions=space,
            n_iter=n_iter,
            scoring=R2_EXP_SCORER,
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
            verbose=verbose,
            error_score=np.nan,
        )
        search.fit(Xtr, ytr_log, groups=groups_tr)

        # 导出 cv 分数分布
        if cv_results_path is not None:
            export_cv_results(search, cv_results_path, top_n=top_n)

        best_i = int(search.best_index_)
        cvres = search.cv_results_
        best_std = float(cvres["std_test_score"][best_i]) if "std_test_score" in cvres else np.nan
        split_scores = []
        for k in range(n_splits):
            key = f"split{k}_test_score"
            if key in cvres:
                split_scores.append(float(cvres[key][best_i]))

        rec = {
            "model": mname,
            "tuned": True,
            "best_cv_R2_exp_mean": float(search.best_score_),
            "best_cv_R2_exp_std": best_std,
            "best_cv_split_scores": str(split_scores),
            "best_params": search.best_params_,
            "cv_splits": n_splits,
            "n_iter": n_iter,
        }
        return search.best_estimator_, rec

    def tune_one_cls_model(cname, base_clf, Xtr, ytr, groups_tr, cv,
                           n_iter=180, verbose=0,
                           cv_results_path=None, top_n=50):
        wrapped = _wrap_cls_model_for_search(cname, base_clf)
        space = get_param_space_for_cls(cname)
        if space is None:
            wrapped.fit(Xtr, ytr)
            return wrapped, {"model": cname, "tuned": False}

        search = RandomizedSearchCV(
            estimator=wrapped,
            param_distributions=space,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
            verbose=verbose,
            error_score=np.nan,
        )
        search.fit(Xtr, ytr, groups=groups_tr)

        if cv_results_path is not None:
            export_cv_results(search, cv_results_path, top_n=top_n)

        best_i = int(search.best_index_)
        cvres = search.cv_results_
        best_std = float(cvres["std_test_score"][best_i]) if "std_test_score" in cvres else np.nan
        n_splits = cv.get_n_splits()
        split_scores = []
        for k in range(n_splits):
            key = f"split{k}_test_score"
            if key in cvres:
                split_scores.append(float(cvres[key][best_i]))

        rec = {
            "model": cname,
            "tuned": True,
            "best_cv_PR_AUC_mean": float(search.best_score_),
            "best_cv_PR_AUC_std": best_std,
            "best_cv_split_scores": str(split_scores),
            "best_params": search.best_params_,
            "cv_splits": n_splits,
            "n_iter": n_iter,
        }
        return search.best_estimator_, rec

    def oof_pred_reg_on_train_with_cv(Xtr, ytr_log, groups_tr, reg_model, cv, y_for_split=None):
        """
        用给定 cv（必须 group-aware）在训练集上做 OOF 预测：
        - 每个验证折的预测只由对应训练折的模型产生（严格无泄漏）
        - 若 cv 是 StratifiedGroupKFold，必须提供 y_for_split（分类标签）以保证分层
        """
        ytr_log = np.asarray(ytr_log, dtype=float)
        oof = np.full(len(ytr_log), np.nan)

        y_split = y_for_split if y_for_split is not None else np.zeros(len(Xtr), dtype=int)

        for tr_idx, va_idx in cv.split(Xtr, y_split, groups=groups_tr):
            m = clone(reg_model)
            m.fit(Xtr.iloc[tr_idx], ytr_log[tr_idx])
            oof[va_idx] = m.predict(Xtr.iloc[va_idx])

        # 全量模型（用于 test 预测）
        m_full = clone(reg_model)
        m_full.fit(Xtr, ytr_log)
        return oof, m_full



    # ============================
    # Plot style settings (可直接改这里)
    # 这一版增加了：
    # 1) 与你给的示意图接近的“青绿色 -> 米黄色”渐变配色
    # 2) 真实值-预测值图：点颜色、点大小、线宽、字体大小、图例位置、文本框位置等都可调
    # 3) SHAP 图：summary / bar / dependence 的颜色、坐标轴字体、线宽、标题位置等都可调
    # ============================
    from matplotlib.colors import LinearSegmentedColormap

    # ===== 参考你上传图片提取的渐变色（上端青绿色，下端米黄色）=====
    MINT_BEIGE_HEX = [
        "#1FA99C",  # deeper mint / teal
        "#5CB3A5",
        "#9BC0B0",
        "#D2D4BE",
        "#FFEBD4"   # warm beige
    ]
    MINT_BEIGE_CMAP = LinearSegmentedColormap.from_list("mint_beige", MINT_BEIGE_HEX, N=256)

    # ============================
    # A. 真实值 vs 预测值（Parity plot）风格参数
    # ============================
    PARITY_TRAIN_COLOR = "#1FA99C"   # 训练集点颜色
    PARITY_TEST_COLOR  = "#D9BE9B"   # 测试集点颜色
    PARITY_LINE_COLOR  = "#6A7B76"   # 1:1 参考线颜色

    PARITY_MARKER_SIZE = 42
    PARITY_MARKER_ALPHA = 0.88
    PARITY_MARKER_EDGE_COLOR = "white"
    PARITY_MARKER_EDGE_WIDTH = 0.6

    PARITY_LINE_WIDTH = 1.8
    PARITY_LINE_STYLE = "--"

    PARITY_SPINE_WIDTH = 1.2
    PARITY_TICK_WIDTH = 1.0
    PARITY_TICK_LENGTH = 4

    PARITY_TITLE_FONTSIZE = 14
    PARITY_LABEL_FONTSIZE = 13
    PARITY_TICK_FONTSIZE = 11
    PARITY_LEGEND_FONTSIZE = 11
    PARITY_TEXT_FONTSIZE = 11

    PARITY_TITLE_PAD = 10
    PARITY_XLABEL_PAD = 8
    PARITY_YLABEL_PAD = 8

    # 若想手动调标题/坐标标签位置，可修改下面这些值
    PARITY_XLABEL_COORDS = (0.50, -0.10)   # (x, y) in axes fraction
    PARITY_YLABEL_COORDS = (-0.10, 0.50)   # (x, y) in axes fraction

    PARITY_LEGEND_LOC = "best"
    PARITY_LEGEND_FRAMEON = True

    # R² 文本框位置（轴坐标）
    PARITY_TEXT_X = 0.05
    PARITY_TEXT_Y = 0.95
    PARITY_TEXT_HA = "left"
    PARITY_TEXT_VA = "top"

    # 文本框风格
    PARITY_TEXT_BOX_FACE = "white"
    PARITY_TEXT_BOX_ALPHA = 0.82
    PARITY_TEXT_BOX_EDGE = "#B8B8B8"

    # ============================
    # B. SHAP 风格参数
    # ============================
    # summary / beeswarm 的颜色映射
    SHAP_SUMMARY_CMAP = MINT_BEIGE_CMAP

    # SHAP bar 图颜色
    SHAP_BAR_COLOR = "#6FB8AE"

    # dependence 图散点颜色（固定色；若你想也做渐变，可改成数组变量再进阶）
    SHAP_DEPENDENCE_COLOR = "#1FA99C"

    SHAP_SUMMARY_PLOT_SIZE = (8, 5.5)
    SHAP_BAR_PLOT_SIZE = (8, 5.5)
    SHAP_DEP_PLOT_SIZE = (7.2, 5.2)

    SHAP_TITLE_FONTSIZE = 14
    SHAP_LABEL_FONTSIZE = 12
    SHAP_TICK_FONTSIZE = 11
    SHAP_CBAR_FONTSIZE = 11

    SHAP_TITLE_PAD = 10
    SHAP_XLABEL_PAD = 8
    SHAP_YLABEL_PAD = 8

    # 若想手动调 SHAP 标题/标签位置，可改这里
    SHAP_XLABEL_COORDS = None   # 例如 (0.50, -0.10)
    SHAP_YLABEL_COORDS = None   # 例如 (-0.10, 0.50)

    SHAP_SPINE_WIDTH = 1.1
    SHAP_TICK_WIDTH = 1.0
    SHAP_TICK_LENGTH = 4

    SHAP_BAR_EDGE_COLOR = "white"
    SHAP_BAR_EDGE_WIDTH = 0.6

    def _style_basic_axes(ax,
                          title=None,
                          title_fontsize=14,
                          label_fontsize=12,
                          tick_fontsize=11,
                          title_pad=10,
                          xlabel_pad=8,
                          ylabel_pad=8,
                          spine_width=1.1,
                          tick_width=1.0,
                          tick_length=4,
                          xlabel_coords=None,
                          ylabel_coords=None):
        """统一设置普通 matplotlib 坐标轴风格。"""
        if title is not None:
            ax.set_title(title, fontsize=title_fontsize, pad=title_pad)

        ax.xaxis.label.set_size(label_fontsize)
        ax.yaxis.label.set_size(label_fontsize)
        ax.xaxis.labelpad = xlabel_pad
        ax.yaxis.labelpad = ylabel_pad

        if xlabel_coords is not None:
            ax.xaxis.set_label_coords(*xlabel_coords)
        if ylabel_coords is not None:
            ax.yaxis.set_label_coords(*ylabel_coords)

        ax.tick_params(axis="both",
                       which="both",
                       labelsize=tick_fontsize,
                       width=tick_width,
                       length=tick_length)

        for spine in ax.spines.values():
            spine.set_linewidth(spine_width)

    def _style_parity_axes(ax):
        _style_basic_axes(
            ax,
            title=ax.get_title(),
            title_fontsize=PARITY_TITLE_FONTSIZE,
            label_fontsize=PARITY_LABEL_FONTSIZE,
            tick_fontsize=PARITY_TICK_FONTSIZE,
            title_pad=PARITY_TITLE_PAD,
            xlabel_pad=PARITY_XLABEL_PAD,
            ylabel_pad=PARITY_YLABEL_PAD,
            spine_width=PARITY_SPINE_WIDTH,
            tick_width=PARITY_TICK_WIDTH,
            tick_length=PARITY_TICK_LENGTH,
            xlabel_coords=PARITY_XLABEL_COORDS,
            ylabel_coords=PARITY_YLABEL_COORDS
        )

        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_fontsize(PARITY_LEGEND_FONTSIZE)
            if PARITY_LEGEND_FRAMEON:
                frame = leg.get_frame()
                frame.set_alpha(0.90)
                frame.set_linewidth(0.8)

    def _style_shap_figure(fig=None, kind="summary"):
        """
        在 shap.summary_plot / shap.dependence_plot 之后调用，
        统一设置主坐标轴与 colorbar 的字体、线宽、位置等。
        """
        if fig is None:
            fig = plt.gcf()

        axes = fig.axes
        if len(axes) == 0:
            return

        ax = axes[0]
        _style_basic_axes(
            ax,
            title=ax.get_title(),
            title_fontsize=SHAP_TITLE_FONTSIZE,
            label_fontsize=SHAP_LABEL_FONTSIZE,
            tick_fontsize=SHAP_TICK_FONTSIZE,
            title_pad=SHAP_TITLE_PAD,
            xlabel_pad=SHAP_XLABEL_PAD,
            ylabel_pad=SHAP_YLABEL_PAD,
            spine_width=SHAP_SPINE_WIDTH,
            tick_width=SHAP_TICK_WIDTH,
            tick_length=SHAP_TICK_LENGTH,
            xlabel_coords=SHAP_XLABEL_COORDS,
            ylabel_coords=SHAP_YLABEL_COORDS
        )

        # bar 图：给条形边线
        if kind == "bar":
            for p in ax.patches:
                p.set_edgecolor(SHAP_BAR_EDGE_COLOR)
                p.set_linewidth(SHAP_BAR_EDGE_WIDTH)

        # summary 图通常会带 colorbar（第二个 axes）
        if len(axes) > 1:
            cax = axes[-1]
            cax.tick_params(axis="both", which="both",
                            labelsize=SHAP_CBAR_FONTSIZE,
                            width=SHAP_TICK_WIDTH,
                            length=SHAP_TICK_LENGTH)
            cax.yaxis.label.set_size(SHAP_CBAR_FONTSIZE)
            for spine in cax.spines.values():
                spine.set_linewidth(SHAP_SPINE_WIDTH)

    def parity_plot_train_test(y_true_tr, y_pred_tr, y_true_te, y_pred_te,
                              title, out_prefix, r2_train=None, r2_test=None,
                              train_color=PARITY_TRAIN_COLOR,
                              test_color=PARITY_TEST_COLOR,
                              line_color=PARITY_LINE_COLOR,
                              marker_size=PARITY_MARKER_SIZE,
                              marker_alpha=PARITY_MARKER_ALPHA,
                              marker_edge_color=PARITY_MARKER_EDGE_COLOR,
                              marker_edge_width=PARITY_MARKER_EDGE_WIDTH,
                              line_width=PARITY_LINE_WIDTH,
                              line_style=PARITY_LINE_STYLE):
        """Parity plot with train+test overlaid.
        可调：
        - 训练集/测试集颜色
        - 点大小、透明度、边线
        - 1:1 线的颜色、粗细、线型
        - 字体大小、图例位置、R² 文本框位置（通过上方全局参数）
        """
        fig, ax = plt.subplots(figsize=(6.2, 5.6))

        ax.scatter(y_true_tr, y_pred_tr,
                   s=marker_size, color=train_color, alpha=marker_alpha,
                   edgecolors=marker_edge_color, linewidths=marker_edge_width,
                   label="Train")
        ax.scatter(y_true_te, y_pred_te,
                   s=marker_size, color=test_color, alpha=marker_alpha,
                   edgecolors=marker_edge_color, linewidths=marker_edge_width,
                   label="Test")

        # 1:1 line
        vmin = np.nanmin([np.nanmin(y_true_tr), np.nanmin(y_pred_tr), np.nanmin(y_true_te), np.nanmin(y_pred_te)])
        vmax = np.nanmax([np.nanmax(y_true_tr), np.nanmax(y_pred_tr), np.nanmax(y_true_te), np.nanmax(y_pred_te)])
        ax.plot([vmin, vmax], [vmin, vmax],
                color=line_color, linewidth=line_width, linestyle=line_style)

        ax.set_xlabel("True")
        ax.set_ylabel("Pred")
        ax.set_title(title)
        ax.legend(loc=PARITY_LEGEND_LOC, frameon=PARITY_LEGEND_FRAMEON)

        if (r2_train is not None) and (r2_test is not None):
            txt = f"Train R$^2$ = {r2_train:.3f}\\nTest R$^2$ = {r2_test:.3f}"
            ax.text(PARITY_TEXT_X, PARITY_TEXT_Y, txt, transform=ax.transAxes,
                    va=PARITY_TEXT_VA, ha=PARITY_TEXT_HA,
                    fontsize=PARITY_TEXT_FONTSIZE,
                    bbox=dict(boxstyle="round",
                              facecolor=PARITY_TEXT_BOX_FACE,
                              alpha=PARITY_TEXT_BOX_ALPHA,
                              edgecolor=PARITY_TEXT_BOX_EDGE))

        _style_parity_axes(ax)
        fig.tight_layout()
        save_fig(out_prefix)
        plt.close(fig)


    def residual_plot(x, res, title, xlabel, out_prefix):
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        ax.scatter(x, res, s=28, color=PARITY_TRAIN_COLOR, alpha=0.85,
                   edgecolors="white", linewidths=0.5)
        ax.axhline(0.0, color=PARITY_LINE_COLOR, linewidth=1.4, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Residual (Pred-True)")
        ax.set_title(title)
        _style_parity_axes(ax)
        fig.tight_layout()
        save_fig(out_prefix)
        plt.close(fig)

    def eval_reg(y_true, y_pred):
        """Compute regression metrics with sklearn-version-safe RMSE."""
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        try:
            # sklearn >= 1.4
            from sklearn.metrics import root_mean_squared_error
            rmse = float(root_mean_squared_error(y_true, y_pred))
        except Exception:
            # sklearn < 1.4 fallback
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        return {
            "R2": float(r2_score(y_true, y_pred)),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": rmse
        }

    def fit_predict_regression(df_tr, df_te, feature_cols, target_log_col, target_name,
                               do_tune=True,
                               n_splits=5,
                               n_iter_default=180,
                               n_iter_svr=300,
                               verbose=0):
        def get_xy(df):
            X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
            ylog = df[target_log_col].to_numpy().astype(float)
            valid = np.isfinite(ylog)
            gv = df.iloc[valid]["group_id"].to_numpy()
            return X.iloc[valid], ylog[valid], gv, df.iloc[valid].copy()

        Xtr, ytr_log, gtr, dftr_v = get_xy(df_tr)
        Xte, yte_log, gte, dfte_v = get_xy(df_te)

        results = []
        pred_rows = []
        tune_rows = []

        for mname, base_model in reg_models.items():
            # ---------- 调参（Group-aware CV；回归用 exp-space R2） ----------
            if do_tune:
                n_iter = n_iter_svr if mname == "SVR_RBF" else n_iter_default
                cv_path = os.path.join(DIR_MODELS, f"cv_results_reg_{target_name}_{mname}.xlsx")
                model, tune_rec = tune_one_reg_model(
                    mname, base_model,
                    Xtr, ytr_log, gtr,
                    n_splits=n_splits,
                    n_iter=n_iter,
                    verbose=verbose,
                    cv_results_path=cv_path,
                    top_n=50
                )
                tune_rows.append(tune_rec)
            else:
                # 非 pipeline 的模型统一包 imputer
                model = base_model
                if not isinstance(model, Pipeline):
                    model = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", model)])
                model.fit(Xtr, ytr_log)

            # ---------- 预测（log -> exp） ----------
            ptr_log = model.predict(Xtr)
            pte_log = model.predict(Xte)

            ytr = np.exp(ytr_log)
            yte = np.exp(yte_log)
            ptr = np.exp(ptr_log)
            pte = np.exp(pte_log)

            met_tr = eval_reg(ytr, ptr)
            met_te = eval_reg(yte, pte)

            results.append({
                "target": target_name,
                "model": mname,
                "train_R2": met_tr["R2"], "train_MAE": met_tr["MAE"], "train_RMSE": met_tr["RMSE"],
                "test_R2":  met_te["R2"], "test_MAE":  met_te["MAE"], "test_RMSE":  met_te["RMSE"],
                "n_train": len(ytr), "n_test": len(yte),
            })

            # parity：train+test in one plot
            parity_plot_train_test(
                ytr, ptr, yte, pte,
                f"{target_name} Parity (Train+Test) ({mname})",
                os.path.join(DIR_MODELS, f"parity_{target_name}_{mname}_train_test_tuned"),
                r2_train=met_tr["R2"],
                r2_test=met_te["R2"],
            )
            # residual vs logCa/logPhi（测试集）
            res_te = pte - yte
            residual_plot(dfte_v["logCa"].to_numpy(), res_te, f"{target_name} Residual vs logCa ({mname})", "logCa",
                          os.path.join(DIR_MODELS, f"res_{target_name}_{mname}_logCa_test_tuned"))
            residual_plot(dfte_v["logPhi"].to_numpy(), res_te, f"{target_name} Residual vs logPhi ({mname})", "logPhi",
                          os.path.join(DIR_MODELS, f"res_{target_name}_{mname}_logPhi_test_tuned"))

            # 导出预测表
            dtr = dftr_v[["group_id"] + feature_cols].copy()
            dtr["split"] = "train"
            dtr["target"] = target_name
            dtr["model"] = mname
            dtr["y_true"] = ytr
            dtr["y_pred"] = ptr

            dte = dfte_v[["group_id"] + feature_cols].copy()
            dte["split"] = "test"
            dte["target"] = target_name
            dte["model"] = mname
            dte["y_true"] = yte
            dte["y_pred"] = pte

            pred_rows += [dtr, dte]

            # 保存模型
            joblib.dump(model, os.path.join(DIR_MODELS, f"model_reg_{target_name}_{mname}_tuned.joblib"))

        df_metrics = pd.DataFrame(results).sort_values("test_R2", ascending=False)
        df_preds   = pd.concat(pred_rows, ignore_index=True)

        df_metrics.to_excel(os.path.join(DIR_MODELS, f"metrics_reg_{target_name}_tuned.xlsx"), index=False)
        df_preds.to_excel(os.path.join(DIR_MODELS, f"preds_reg_{target_name}_tuned.xlsx"), index=False)

        if do_tune:
            tune_out = []
            for r in tune_rows:
                rr = r.copy()
                if "best_params" in rr:
                    rr["best_params"] = str(rr["best_params"])
                tune_out.append(rr)
            pd.DataFrame(tune_out).to_excel(os.path.join(DIR_MODELS, f"tuning_reg_{target_name}_bestparams.xlsx"), index=False)

        print(f"[OK] Regression {target_name}: tuned metrics/preds exported.")
        return df_metrics, df_preds

    # 训练三个回归任务（全模型调参）：Ll_star, Lg_star, Lsum_star
    metrics_ll, preds_ll = fit_predict_regression(df_tr, df_te, feature_cols, "logLl_star", "Ll_star", do_tune=True)
    metrics_lg, preds_lg = fit_predict_regression(df_tr, df_te, feature_cols, "logLg_star", "Lg_star", do_tune=True)
    metrics_sum, preds_sum = fit_predict_regression(df_tr, df_te, feature_cols, "logLsum_star", "Lsum_star", do_tune=True)


    metrics_ll.head(10), metrics_lg.head(10), metrics_sum.head(10)

    def oof_pred_reg_on_train(Xtr, ytr_log, groups_tr, reg_model, n_splits=5):
        """
        （保留旧函数，后面调参版会用更严格的 cv 版本）
        在训练集上做 OOF 预测（对无标签行用全有效样本模型预测补齐），用于生成 OOF 预测（备用功能）。
        """
        ytr_log = np.asarray(ytr_log, dtype=float)
        valid = np.isfinite(ytr_log)
        idx = np.where(valid)[0]

        Xv = Xtr.iloc[idx]
        yv = ytr_log[idx]
        gv = groups_tr[idx]

        n_groups = len(np.unique(gv))
        n_splits = max(2, min(n_splits, len(idx), n_groups))

        gkf = GroupKFold(n_splits=n_splits)
        oof = np.full(len(ytr_log), np.nan)

        for tr, va in gkf.split(Xv, yv, groups=gv):
            m = clone(reg_model)
            m.fit(Xv.iloc[tr], yv[tr])
            oof[idx[va]] = m.predict(Xv.iloc[va])

        # 用全有效样本模型给缺口补齐
        m_full = clone(reg_model)
        m_full.fit(Xv, yv)
        miss = ~np.isfinite(oof)
        if miss.any():
            oof[miss] = m_full.predict(Xtr.iloc[miss])

        return oof, m_full

    def plot_confusion(cm, title, out_prefix):
        plt.figure()
        plt.imshow(cm, aspect="auto")
        plt.colorbar()
        plt.xticks([0, 1], ["NO", "YES"])
        plt.yticks([0, 1], ["NO", "YES"])
        plt.xlabel("Pred")
        plt.ylabel("True")
        plt.title(title)
        for i in range(2):
            for j in range(2):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center")
        plt.tight_layout()
        save_fig(out_prefix)
        plt.close()

    def train_classification_tuned(df_tr, df_te, feature_cols,
                                   do_tune=True,
                                   n_splits=5,
                                   n_iter_default=180,
                                   n_iter_svc=300,
                                   verbose=0):
        """
        分类（不做 stacking）全模型调参版：
        - 仅使用 feature_cols 作为特征输入
        - 用 StratifiedGroupKFold 既分层又按 group 划分（避免泄漏）
        - 对每个分类器 RandomizedSearchCV（目标：CV PR-AUC）
        """
        # train/test base features
        Xtr = df_tr[feature_cols].replace([np.inf, -np.inf], np.nan)
        Xte = df_te[feature_cols].replace([np.inf, -np.inf], np.nan)
        ytr = df_tr["y_circulation"].astype(int).to_numpy()
        yte = df_te["y_circulation"].astype(int).to_numpy()
        groups_tr = df_tr["group_id"].to_numpy()

        # stratified group cv（用于：分类器调参）
        n_splits_eff = _safe_n_splits_stratified_group(ytr, groups_tr, desired=n_splits)
        if StratifiedGroupKFold is None:
            print('[WARN] StratifiedGroupKFold not available; fallback to GroupKFold (group-aware but not stratified).')
            cv = GroupKFold(n_splits=n_splits_eff)
        else:
            cv = StratifiedGroupKFold(n_splits=n_splits_eff, shuffle=True, random_state=RANDOM_STATE)

        # ============ 分类器：逐个调参 + 训练评估 ============
        results = []
        pred_rows = []
        tune_rows = []

        for cname, base_clf in cls_models.items():
            if do_tune:
                n_iter = n_iter_svc if cname == "SVC_RBF" else n_iter_default
                cv_path_cls = os.path.join(DIR_MODELS, f"cv_results_cls_{cname}.xlsx")
                clf, tune_rec = tune_one_cls_model(
                    cname, base_clf, Xtr, ytr, groups_tr,
                    cv=cv, n_iter=n_iter, verbose=verbose,
                    cv_results_path=cv_path_cls, top_n=50
                )
                tune_rows.append(tune_rec)
            else:
                clf = _wrap_cls_model_for_search(cname, base_clf)
                clf.fit(Xtr, ytr)

            proba_tr = clf.predict_proba(Xtr)[:, 1]
            proba_te = clf.predict_proba(Xte)[:, 1]
            pred_tr = (proba_tr >= 0.5).astype(int)
            pred_te = (proba_te >= 0.5).astype(int)

            out = {
                "model": cname,
                "train_ROC_AUC": float(roc_auc_score(ytr, proba_tr)),
                "train_PR_AUC": float(average_precision_score(ytr, proba_tr)),
                "train_F1": float(f1_score(ytr, pred_tr)),
                "train_BalAcc": float(balanced_accuracy_score(ytr, pred_tr)),
                "test_ROC_AUC": float(roc_auc_score(yte, proba_te)),
                "test_PR_AUC": float(average_precision_score(yte, proba_te)),
                "test_F1": float(f1_score(yte, pred_te)),
                "test_BalAcc": float(balanced_accuracy_score(yte, pred_te)),
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
            }
            results.append(out)

            # ROC/PR（测试集）
            RocCurveDisplay.from_predictions(yte, proba_te)
            plt.title(f"ROC (test) - {cname} (tuned)")
            plt.tight_layout()
            save_fig(os.path.join(DIR_MODELS, f"roc_cls_{cname}_test_tuned"))
            plt.close()

            PrecisionRecallDisplay.from_predictions(yte, proba_te)
            plt.title(f"PR (test) - {cname} (tuned)")
            plt.tight_layout()
            save_fig(os.path.join(DIR_MODELS, f"pr_cls_{cname}_test_tuned"))
            plt.close()

            # 混淆矩阵
            cm = confusion_matrix(yte, pred_te)
            plot_confusion(
                cm,
                f"Confusion (test) - {cname} (tuned)",
                os.path.join(DIR_MODELS, f"cm_cls_{cname}_test_tuned")
            )

            # regime map：logCa-logPhi 上色概率（测试集）
            plt.figure()
            plt.scatter(df_te["logCa"], df_te["logPhi"], c=proba_te, s=35)
            plt.xlabel("logCa")
            plt.ylabel("logPhi")
            plt.title(f"Regime map (test) P(YES) - {cname} (tuned)")
            plt.colorbar(label="Pred prob")
            plt.tight_layout()
            save_fig(os.path.join(DIR_MODELS, f"regime_map_cls_{cname}_test_tuned"))
            plt.close()

            # 保存预测表
            dtr = df_tr[["group_id"] + feature_cols].copy()
            dtr["split"] = "train"
            dtr["model"] = cname
            dtr["y_true"] = ytr
            dtr["y_pred"] = pred_tr
            dtr["y_proba"] = proba_tr

            dte = df_te[["group_id"] + feature_cols].copy()
            dte["split"] = "test"
            dte["model"] = cname
            dte["y_true"] = yte
            dte["y_pred"] = pred_te
            dte["y_proba"] = proba_te

            pred_rows += [dtr, dte]

            # 保存分类器
            joblib.dump(clf, os.path.join(DIR_MODELS, f"model_cls_{cname}_tuned.joblib"))

        df_metrics = pd.DataFrame(results).sort_values("test_PR_AUC", ascending=False)
        df_preds = pd.concat(pred_rows, ignore_index=True)

        df_metrics.to_excel(os.path.join(DIR_MODELS, "metrics_cls_tuned.xlsx"), index=False)
        df_preds.to_excel(os.path.join(DIR_MODELS, "preds_cls_tuned.xlsx"), index=False)

        if do_tune:
            tune_out = []
            for r in tune_rows:
                rr = r.copy()
                if "best_params" in rr:
                    rr["best_params"] = str(rr["best_params"])
                tune_out.append(rr)
            pd.DataFrame(tune_out).to_excel(os.path.join(DIR_MODELS, "tuning_cls_bestparams.xlsx"), index=False)

        print("[OK] Classification tuned done (no stacking).")
        return df_metrics, df_preds

    metrics_cls, preds_cls = train_classification_tuned(df_tr, df_te, feature_cols, do_tune=True)
    metrics_cls.head(10)


    from taylor_flow_ml.export_outputs import export_training_outputs
    exported_files = export_training_outputs(
        Path(OUT_DIR), Path(OUT_DIR).parent
    )
    print(f"Exported {len(exported_files)} files to {Path(OUT_DIR).parent}")

if __name__=='__main__':main()
