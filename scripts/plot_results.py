"""Redraw saved model results using the supplied publication plotting workflow."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from taylor_flow_ml.artifacts import repository_root
_parser=argparse.ArgumentParser(description=__doc__)
_parser.add_argument('--artifact-root',type=Path,default=repository_root())
_parser.add_argument('--output-dir',type=Path,default=repository_root()/'runs/figures')
_parser.add_argument('--formats',default='png,pdf,svg')
_parser.add_argument('--with-shap',action='store_true')
_args=_parser.parse_args()
REPOSITORY_ROOT=repository_root()
ARTIFACT_ROOT=_args.artifact_root.resolve()
SAVE_DIR=_args.output_dir.resolve()
FIG_FORMATS=[x.strip() for x in _args.formats.split(',') if x.strip()]
ENABLE_SHAP=_args.with_shap
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from dataclasses import dataclass, field
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, r2_score
import joblib

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except Exception as e:
    SHAP_AVAILABLE = False
    print(f"[WARN] shap not available. Error: {e}")
if not globals().get("ENABLE_SHAP", False):
    SHAP_AVAILABLE = False


# Repository data to read, and directory for newly generated figures.
from taylor_flow_ml.artifacts import target_directory, model_path
ARTIFACT_ROOT = globals().get("ARTIFACT_ROOT", REPOSITORY_ROOT)
SAVE_DIR = globals().get("SAVE_DIR", REPOSITORY_ROOT / "runs/figures")
FIG_FORMATS = globals().get("FIG_FORMATS", ["png", "pdf", "svg"])
REG_MODELS = {"Ll_star": None, "Lg_star": None, "Lsum_star": None}
CLS_MODEL = None
ARTIFACT_ROOT = Path(ARTIFACT_ROOT)
SAVE_DIR = Path(SAVE_DIR)
MODELS_DIR = ARTIFACT_ROOT / "models"
RESULTS_DIR = ARTIFACT_ROOT / "results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
print("Artifact root:", ARTIFACT_ROOT.resolve())
print("Figure output:", SAVE_DIR.resolve())


# =========================
# Publication-style settings
# =========================
from matplotlib.colors import LinearSegmentedColormap

# Non-SHAP figures: use the new teal-orange palette
def make_teal_orange_cmap():
    colors = [
        "#019E93",  # teal
        "#5BCBC2",
        "#D6EEEA",
        "#FBE6D1",
        "#FE8E2C"   # orange
    ]
    return LinearSegmentedColormap.from_list("teal_orange_pub", colors, N=256)

# SHAP figures: keep the previous teal-brown palette
def make_teal_brown_cmap():
    colors = [
        "#01756D",  # deep teal
        "#4E9E97",
        "#CFE1DE",
        "#E6D5C7",
        "#9C4900"   # brown-orange
    ]
    return LinearSegmentedColormap.from_list("teal_brown_pub", colors, N=256)

PUB_CMAP = make_teal_orange_cmap()
SHAP_CMAP = make_teal_brown_cmap()

# ============================================================
# >>> TWO MOST IMPORTANT GLOBAL CONTROLS <<<
# 1) Modify SHAP figure width/height here:
SHAP_FIGSIZE = (10, 8)   # e.g. (12, 8), (9, 7), (8, 10)
#
# 2) Modify ALL font sizes here:
FONT_SCALE = 1.0         # e.g. 1.15, 1.25, 1.4
# ============================================================

# Base font definitions before scaling
BASE_FONT = 13
TITLE_FONT = 18
LABEL_FONT = 16
TICK_FONT = 14
LEGEND_FONT = 14
ANNOT_FONT = 16
TOP_TEXT_FONT = 14

def sync_font_settings():
    from matplotlib import font_manager
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = "Arial" if "Arial" in installed_fonts else "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["font.size"] = BASE_FONT * FONT_SCALE
    plt.rcParams["axes.titlesize"] = TITLE_FONT * FONT_SCALE
    plt.rcParams["axes.labelsize"] = LABEL_FONT * FONT_SCALE
    plt.rcParams["xtick.labelsize"] = TICK_FONT * FONT_SCALE
    plt.rcParams["ytick.labelsize"] = TICK_FONT * FONT_SCALE
    plt.rcParams["legend.fontsize"] = LEGEND_FONT * FONT_SCALE
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["xtick.major.width"] = 1.0
    plt.rcParams["ytick.major.width"] = 1.0
    plt.rcParams["xtick.major.size"] = 4
    plt.rcParams["ytick.major.size"] = 4
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 600
    plt.rcParams["savefig.bbox"] = "tight"

def current_font_sizes():
    return {
        "base": BASE_FONT * FONT_SCALE,
        "title": TITLE_FONT * FONT_SCALE,
        "label": LABEL_FONT * FONT_SCALE,
        "tick": TICK_FONT * FONT_SCALE,
        "legend": LEGEND_FONT * FONT_SCALE,
        "annot": ANNOT_FONT * FONT_SCALE,
        "top": TOP_TEXT_FONT * FONT_SCALE,
    }

def apply_fontsizes_to_figure(fig):
    fs = current_font_sizes()
    for ax in fig.get_axes():
        ax.title.set_fontsize(fs["title"])
        ax.xaxis.label.set_fontsize(fs["label"])
        ax.yaxis.label.set_fontsize(fs["label"])
        ax.tick_params(axis="both", labelsize=fs["tick"])
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontsize(fs["tick"])
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_fontsize(fs["legend"])

sync_font_settings()

SHOW_TOP_TITLES = False

def apply_top_title(ax, title):
    if SHOW_TOP_TITLES and title:
        ax.set_title(title)

def pretty_target_name(target):
    mapping = {
        "Ll_star": r"$L_l^*$",
        "Lg_star": r"$L_g^*$",
        "Lsum_star": r"$L_{\mathrm{sum}}^*$",
    }
    return mapping.get(target, target)

def pretty_feature_name(name):
    mapping = {
        "logRe": r"$\log \, \mathrm{Re}$",
        "logCa": r"$\log \, \mathrm{Ca}$",
        "logLam": r"$\log \, \lambda$",
        "logPhi": r"$\log \, \phi$",
        "logChi": r"$\log \, \chi$",
        "Re": r"$\mathrm{Re}$",
        "Ca": r"$\mathrm{Ca}$",
        "Lam": r"$\lambda$",
        "Phi": r"$\phi$",
        "Chi": r"$\chi$",
        "Ll_star": r"$L_l^*$",
        "Lg_star": r"$L_g^*$",
        "Lsum_star": r"$L_{\mathrm{sum}}^*$",
    }
    return mapping.get(name, name)

def pretty_feature_names(names):
    return [pretty_feature_name(n) for n in names]

def normalize_model_name(name):
    if name is None:
        return name
    name = str(name).strip()

    mapping = {
        "SVR_RBF": "SVR",
        "SVR-rbf": "SVR",
        "SVR_Rbf": "SVR",
        "SVR": "SVR",
        "SVC_RBF": "SVC",
        "SVC-rbf": "SVC",
        "SVC_Rbf": "SVC",
        "SVC": "SVC",
        "RF": "RF",
        "RFC": "RF",
        "RFR": "RFR",
        "GBR": "GBR",
        "GBC": "GBC",
        "GPR": "GPR",
        "KNR": "KNR",
        "KNC": "KNC",
        "XGB": "XGB",
        "XGBC": "XGB",
        "DT": "DT",
        "DTC": "DT",
        "RR": "Ridge",
        "Ridge": "Ridge",
        "LR": "LR",
        "LogisticRegression": "LR",
    }
    return mapping.get(name, name)

def candidate_model_names(name):
    name = normalize_model_name(name)

    if name == "SVR":
        return ["SVR", "SVR_RBF", "SVR-rbf", "SVR_Rbf"]
    if name == "SVC":
        return ["SVC", "SVC_RBF", "SVC-rbf", "SVC_Rbf"]
    if name == "Ridge":
        return ["Ridge", "RR"]
    if name == "LR":
        return ["LR", "LogisticRegression"]
    if name == "RF":
        return ["RF", "RFC"]
    if name == "DT":
        return ["DT", "DTC"]
    if name == "XGB":
        return ["XGB", "XGBC"]
    return [name]

@dataclass
class ParityStyle:
    figsize: tuple = (6.6, 5.8)
    train_color: str = "#019E93"
    test_color: str = "#FE8E2C"
    line_color: str = "#7A7A7A"
    marker_size: float = 62
    marker_alpha: float = 0.92
    marker_edge_color: str = "white"
    marker_edge_width: float = 0.75
    line_width: float = 1.8
    line_style: str = "--"
    title_pad: float = 10
    legend_bbox: tuple = (0.32, 0.96)
    legend_ncol: int = 1
    legend_frameon: bool = False

@dataclass
class ConfStyle:
    figsize: tuple = (6.0, 5.5)
    cmap: object = field(default_factory=make_teal_orange_cmap)
    annot_fontsize: int = int(ANNOT_FONT * FONT_SCALE)
    text_color_low: str = "black"
    text_color_high: str = "white"
    cbar_label: str = "Count"

@dataclass
class ShapStyle:
    summary_cmap: object = field(default_factory=make_teal_brown_cmap)
    bar_color: str = "#01756D"
    dependence_color: str = "#01756D"
    summary_figsize: tuple = SHAP_FIGSIZE
    bar_figsize: tuple = SHAP_FIGSIZE
    max_display: int = 12

@dataclass
class CompareStyle:
    figsize: tuple = (8.6, 6.0)
    train_color: str = "#019E93"
    test_color: str = "#FE8E2C"
    bar_width: float = 0.18
    alpha: float = 0.95
    title_pad: float = 14
    sep_line_color: str = "black"
    sep_line_width: float = 1.0
    inner_line_color: str = "gray"
    inner_line_style: str = "--"
    inner_line_width: float = 0.8
    top_text_fontsize: int = int(TOP_TEXT_FONT * FONT_SCALE)
    top_text_weight: str = "bold"

@dataclass
class ClsCompareStyle:
    figsize: tuple = (8.6, 6.0)
    roc_color: str = "#019E93"
    pr_color: str = "#FE8E2C"
    bar_width: float = 0.20
    alpha: float = 0.95
    sep_line_color: str = "black"
    sep_line_width: float = 1.0
    inner_line_color: str = "gray"
    inner_line_style: str = "--"
    inner_line_width: float = 0.8
    top_text_fontsize: int = int(TOP_TEXT_FONT * FONT_SCALE)
    top_text_weight: str = "bold"

PARITY_STYLE = ParityStyle()
CONF_STYLE = ConfStyle()
SHAP_STYLE = ShapStyle()
COMPARE_STYLE = CompareStyle()
CLS_COMPARE_STYLE = ClsCompareStyle()

def set_shap_figsize(width, height):
    """Change SHAP figure size everywhere at once."""
    global SHAP_FIGSIZE
    SHAP_FIGSIZE = (width, height)
    SHAP_STYLE.summary_figsize = SHAP_FIGSIZE
    SHAP_STYLE.bar_figsize = SHAP_FIGSIZE
    print(f"SHAP_FIGSIZE set to {SHAP_FIGSIZE}")
    print("Re-run the SHAP plotting cells to regenerate figures with the new ratio.")

def set_font_scale(scale):
    """Change font size everywhere at once. Re-run plotting cells after calling."""
    global FONT_SCALE
    FONT_SCALE = scale

    sync_font_settings()
    CONF_STYLE.annot_fontsize = int(ANNOT_FONT * FONT_SCALE)
    COMPARE_STYLE.top_text_fontsize = int(TOP_TEXT_FONT * FONT_SCALE)
    CLS_COMPARE_STYLE.top_text_fontsize = int(TOP_TEXT_FONT * FONT_SCALE)

    print(f"FONT_SCALE set to {FONT_SCALE}")
    print("Re-run the plotting cells to regenerate figures with the new font size.")

print("Style settings loaded.")
print(f"Current SHAP_FIGSIZE = {SHAP_FIGSIZE}")
print(f"Current FONT_SCALE = {FONT_SCALE}")


# =========================
# Helper functions
# =========================
def save_multi(fig, stem, subdir=None, formats=None):
    out_dir = SAVE_DIR if subdir is None else SAVE_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = FIG_FORMATS if formats is None else formats
    saved = []
    for ext in formats:
        path = out_dir / f"{str(stem).lower()}.{ext}"
        fig.savefig(path, dpi=plt.rcParams["savefig.dpi"], bbox_inches="tight")
        saved.append(str(path))
    return saved

def _find_col(df, candidates):
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    for c in df.columns:
        c_low = str(c).strip().lower()
        for name in candidates:
            if name.lower() in c_low:
                return c
    return None

def load_metrics_reg(target):
    path = RESULTS_DIR / "metrics" / (target_directory(target) + ".csv")
    return pd.read_csv(path)


def load_preds_reg(target):
    path = RESULTS_DIR / "predictions" / (target_directory(target) + ".csv")
    return pd.read_csv(path)


def load_metrics_cls():
    path = RESULTS_DIR / "metrics" / ("internal_circulation" + ".csv")
    return pd.read_csv(path)


def load_preds_cls():
    path = RESULTS_DIR / "predictions" / ("internal_circulation" + ".csv")
    return pd.read_csv(path)


def choose_best_reg_model(target):
    df = load_metrics_reg(target).copy()
    model_col = _find_col(df, ["model", "model_name", "estimator"])
    score_col = _find_col(df, ["test_r2", "r2_test", "test r2", "r2"])
    if model_col is None:
        raise ValueError(f"Could not find model column in metrics_reg_{target}_tuned.xlsx")
    df[model_col] = df[model_col].astype(str).map(normalize_model_name)
    if score_col is None:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if not numeric_cols:
            raise ValueError(f"No numeric score column found in metrics_reg_{target}_tuned.xlsx")
        score_col = numeric_cols[0]
    row = df.sort_values(score_col, ascending=False).iloc[0]
    return str(row[model_col])

def choose_best_cls_model():
    df = load_metrics_cls().copy()
    model_col = _find_col(df, ["model", "model_name", "estimator"])
    score_col = _find_col(
        df,
        ["pr_auc_test", "test_pr_auc", "ap_test", "average_precision",
         "roc_auc_test", "balanced_accuracy_test", "f1_test"]
    )
    if model_col is None:
        raise ValueError("Could not find model column in metrics_cls_tuned.xlsx")
    df[model_col] = df[model_col].astype(str).map(normalize_model_name)
    if score_col is None:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if not numeric_cols:
            raise ValueError("No numeric score column found in metrics_cls_tuned.xlsx")
        score_col = numeric_cols[0]
    row = df.sort_values(score_col, ascending=False).iloc[0]
    return str(row[model_col])

def get_reg_metrics_for_model(target, model_name):
    df = load_metrics_reg(target).copy()
    model_col = _find_col(df, ["model", "model_name", "estimator"])
    if model_col is None:
        return {}
    df["_norm_model_"] = df[model_col].astype(str).map(normalize_model_name)
    sub = df[df["_norm_model_"] == normalize_model_name(model_name)].copy()
    if sub.empty:
        return {}
    row = sub.iloc[0]
    out = {}
    for k in ["train_r2", "r2_train", "test_r2", "r2_test",
              "train_mae", "test_mae", "train_rmse", "test_rmse"]:
        col = _find_col(sub, [k])
        if col is not None:
            out[k] = row[col]
    return out

def load_metrics_reg_tidy(target):
    df = load_metrics_reg(target).copy()
    model_col = _find_col(df, ["model", "model_name", "estimator"])
    if model_col is None:
        raise ValueError(f"Could not find model column in metrics_reg_{target}_tuned.xlsx")
    df[model_col] = df[model_col].astype(str).map(normalize_model_name)
    return df, model_col

def load_metrics_cls_tidy():
    df = load_metrics_cls().copy()
    model_col = _find_col(df, ["model", "model_name", "estimator"])
    if model_col is None:
        raise ValueError("Could not find model column in metrics_cls_tuned.xlsx")
    df[model_col] = df[model_col].astype(str).map(normalize_model_name)
    return df, model_col

def _subset_preds_by_model(df, model_name):
    model_col = _find_col(df, ["model", "model_name", "estimator"])
    if model_col is None:
        return df.copy()

    aliases = candidate_model_names(model_name)
    sub = df[df[model_col].astype(str).isin(aliases)].copy()

    if sub.empty:
        tmp = df.copy()
        tmp["_norm_model_"] = tmp[model_col].astype(str).map(normalize_model_name)
        sub = tmp[tmp["_norm_model_"] == normalize_model_name(model_name)].copy()
        sub = sub.drop(columns=["_norm_model_"], errors="ignore")

    if sub.empty:
        raise ValueError(f"No rows found for model '{model_name}' in predictions file.")
    return sub

def split_reg_predictions(df, model_name):
    sub = _subset_preds_by_model(df, model_name)
    split_col = _find_col(sub, ["split", "set", "subset", "data_split"])
    ytrue_col = _find_col(sub, ["y_true", "true", "actual", "obs"])
    ypred_col = _find_col(sub, ["y_pred", "pred", "prediction", "predicted"])

    if ytrue_col is None or ypred_col is None:
        raise ValueError("Could not find y_true / y_pred columns in regression predictions file.")

    if split_col is not None:
        split_series = sub[split_col].astype(str).str.lower()
        tr = sub[split_series.str.contains("train")].copy()
        te = sub[split_series.str.contains("test")].copy()
    else:
        is_test_col = _find_col(sub, ["is_test"])
        if is_test_col is not None:
            tr = sub[sub[is_test_col] == 0].copy()
            te = sub[sub[is_test_col] == 1].copy()
        else:
            raise ValueError("Could not find split column in regression predictions file.")

    return (
        tr[ytrue_col].to_numpy(), tr[ypred_col].to_numpy(),
        te[ytrue_col].to_numpy(), te[ypred_col].to_numpy()
    )

def split_cls_predictions(df, model_name):
    sub = _subset_preds_by_model(df, model_name)
    split_col = _find_col(sub, ["split", "set", "subset", "data_split"])
    ytrue_col = _find_col(sub, ["y_true", "true", "actual", "obs"])
    ypred_col = _find_col(sub, ["y_pred", "pred", "prediction", "predicted"])
    yprob_col = _find_col(sub, ["y_prob", "prob", "proba", "probability", "score"])

    if ytrue_col is None or ypred_col is None:
        raise ValueError("Could not find y_true / y_pred columns in classification predictions file.")

    if split_col is not None:
        split_series = sub[split_col].astype(str).str.lower()
        te = sub[split_series.str.contains("test")].copy()
    else:
        is_test_col = _find_col(sub, ["is_test"])
        if is_test_col is not None:
            te = sub[sub[is_test_col] == 1].copy()
        else:
            te = sub.copy()

    y_true = te[ytrue_col].to_numpy()
    y_pred = te[ypred_col].to_numpy()
    y_prob = te[yprob_col].to_numpy() if yprob_col is not None else None
    return y_true, y_pred, y_prob

def locate_reg_model_path(target, model_name):
    path = model_path(ARTIFACT_ROOT, "regression", model_name, target)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def locate_cls_model_path(model_name):
    path = model_path(ARTIFACT_ROOT, "classification", model_name)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_model(path):
    return joblib.load(path)

def get_model_expected_feature_names(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "named_steps"):
        if hasattr(model, "feature_names_in_"):
            return list(model.feature_names_in_)
        for _, step in model.named_steps.items():
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
    return None

def extract_feature_frame_from_preds(df):
    reserved = {
        "model", "model_name", "estimator",
        "split", "set", "subset", "data_split",
        "y_true", "true", "actual", "obs",
        "y_pred", "pred", "prediction", "predicted",
        "y_prob", "prob", "proba", "probability", "score",
        "is_test", "target", "group_id"
    }
    feat_cols = [c for c in df.columns if str(c).strip().lower() not in reserved]
    X = df[feat_cols].copy()

    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    for c in X.columns:
        if X[c].isna().all():
            X[c] = 0.0

    return X

def align_X_to_model(X, model):
    expected = get_model_expected_feature_names(model)
    if expected is None:
        return X.copy()

    keep = [c for c in expected if c in X.columns]
    if len(keep) == 0:
        return X.copy()

    X2 = X[keep].copy()
    for c in X2.columns:
        X2[c] = pd.to_numeric(X2[c], errors="coerce")
        if X2[c].isna().all():
            X2[c] = 0.0
    return X2

def get_X_for_shap_reg(target, model_name, model=None):
    df = load_preds_reg(target)
    sub = _subset_preds_by_model(df, model_name)

    split_col = _find_col(sub, ["split", "set", "subset", "data_split"])
    if split_col is not None:
        split_series = sub[split_col].astype(str).str.lower()
        use = sub[split_series.str.contains("train")].copy()
        if use.empty:
            use = sub.copy()
    else:
        use = sub.copy()

    X = extract_feature_frame_from_preds(use)
    if model is not None:
        X = align_X_to_model(X, model)
    return X

def get_X_for_shap_cls(model_name, model=None):
    df = load_preds_cls()
    sub = _subset_preds_by_model(df, model_name)

    split_col = _find_col(sub, ["split", "set", "subset", "data_split"])
    if split_col is not None:
        split_series = sub[split_col].astype(str).str.lower()
        use = sub[split_series.str.contains("train")].copy()
        if use.empty:
            use = sub.copy()
    else:
        use = sub.copy()

    X = extract_feature_frame_from_preds(use)
    if model is not None:
        X = align_X_to_model(X, model)
    return X

# =========================
# Plot functions
# =========================
def plot_parity(
    y_true_tr, y_pred_tr,
    y_true_te, y_pred_te,
    out_stem,
    title="Parity plot",
    train_r2=None,
    test_r2=None,
    style=None,
    subdir="parity"
):
    style = PARITY_STYLE if style is None else style
    fig, ax = plt.subplots(figsize=style.figsize)

    if train_r2 is None:
        train_r2 = r2_score(y_true_tr, y_pred_tr)
    if test_r2 is None:
        test_r2 = r2_score(y_true_te, y_pred_te)

    train_label = f"Train (R$^2$ = {train_r2:.3f})"
    test_label = f"Test (R$^2$ = {test_r2:.3f})"

    ax.scatter(
        y_true_tr, y_pred_tr,
        s=style.marker_size,
        c=style.train_color,
        alpha=style.marker_alpha,
        edgecolors=style.marker_edge_color,
        linewidths=style.marker_edge_width,
        label=train_label,
        zorder=3
    )
    ax.scatter(
        y_true_te, y_pred_te,
        s=style.marker_size,
        c=style.test_color,
        alpha=style.marker_alpha,
        edgecolors=style.marker_edge_color,
        linewidths=style.marker_edge_width,
        label=test_label,
        zorder=3
    )

    all_vals = np.concatenate([
        np.asarray(y_true_tr).ravel(), np.asarray(y_pred_tr).ravel(),
        np.asarray(y_true_te).ravel(), np.asarray(y_pred_te).ravel()
    ])
    vmin = np.nanmin(all_vals)
    vmax = np.nanmax(all_vals)
    pad = 0.03 * (vmax - vmin) if vmax > vmin else 0.1
    xmin, xmax = vmin - pad, vmax + pad

    ax.plot(
        [xmin, xmax], [xmin, xmax],
        linestyle=style.line_style,
        linewidth=style.line_width,
        color=style.line_color,
        zorder=2
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(xmin, xmax)

    apply_top_title(ax, title)
    ax.set_xlabel("True value")
    ax.set_ylabel("Predicted value")
    ax.tick_params(axis="both", which="major", length=5, width=1.1)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=style.legend_bbox,
        ncol=style.legend_ncol,
        frameon=style.legend_frameon,
        handlelength=1.4,
        columnspacing=1.6,
        handletextpad=0.6,
        borderaxespad=0.2
    )

    apply_fontsizes_to_figure(fig)
    saved = save_multi(fig, out_stem, subdir=subdir)
    plt.show()
    plt.close(fig)
    return saved


def plot_confusion(
    cm,
    out_stem,
    title="Confusion matrix",
    labels=("NO", "YES"),
    style=None,
    subdir="confusion"
):
    style = CONF_STYLE if style is None else style

    fig, ax = plt.subplots(figsize=style.figsize)
    im = ax.imshow(cm, cmap=style.cmap, aspect="equal")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(style.cbar_label)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    apply_top_title(ax, title)

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = style.text_color_high if cm[i, j] > threshold else style.text_color_low
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    fontsize=style.annot_fontsize, color=color)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    apply_fontsizes_to_figure(fig)
    saved = save_multi(fig, out_stem, subdir=subdir)
    plt.show()
    plt.close(fig)
    return saved


def is_tree_estimator(estimator):
    name = estimator.__class__.__name__.lower()
    tree_keywords = [
        "xgb", "xgboost", "randomforest", "extratrees",
        "gradientboosting", "decisiontree", "histgradientboosting",
        "lgbm", "catboost"
    ]
    return any(k in name for k in tree_keywords)


def split_pipeline(model):
    if hasattr(model, "named_steps"):
        step_names = list(model.named_steps.keys())
        final_name = step_names[-1]
        estimator = model.named_steps[final_name]
        preprocessors = [(n, model.named_steps[n]) for n in step_names[:-1]]
        return preprocessors, estimator, final_name
    return [], model, None


def transform_X_for_estimator(model, X):
    preprocessors, estimator, _ = split_pipeline(model)
    Xt = X.copy()

    for _, step in preprocessors:
        Xt_new = step.transform(Xt)
        if isinstance(Xt_new, pd.DataFrame):
            Xt = Xt_new.copy()
        else:
            cols = list(Xt.columns) if hasattr(Xt, "columns") else [f"x{i}" for i in range(Xt_new.shape[1])]
            Xt = pd.DataFrame(Xt_new, columns=cols, index=getattr(Xt, "index", None))

    return estimator, Xt


def make_predict_fn(model, feature_names):
    def fn(data):
        if isinstance(data, pd.DataFrame):
            Xdf = data.copy()
        else:
            Xdf = pd.DataFrame(data, columns=feature_names)
        Xdf = Xdf[feature_names]

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(Xdf)
            if getattr(prob, "ndim", 1) == 2 and prob.shape[1] >= 2:
                return prob[:, 1]
            return np.asarray(prob).ravel()
        return model.predict(Xdf)
    return fn


def _reduce_shap_values(shap_values):
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            return shap_values[1]
        return shap_values[0]
    if hasattr(shap_values, "values"):
        return shap_values.values
    return shap_values


def plot_shap_summary(model, X, out_stem, title="SHAP summary plot", style=None, subdir="shap"):
    if not SHAP_AVAILABLE:
        print("[SKIP] SHAP is disabled or unavailable.")
        return []
    style = SHAP_STYLE if style is None else style
    X = align_X_to_model(X, model)

    try:
        _, estimator, _ = split_pipeline(model)
        feature_names = list(X.columns)

        if is_tree_estimator(estimator):
            est, Xt = transform_X_for_estimator(model, X)
            Xt = Xt.copy()
            Xt.columns = feature_names

            explainer = shap.TreeExplainer(est)
            shap_values = _reduce_shap_values(explainer.shap_values(Xt))

            X_disp = Xt.copy()
            X_disp.columns = pretty_feature_names(list(X_disp.columns))

            plt.figure(figsize=style.summary_figsize)
            shap.summary_plot(
                shap_values,
                X_disp,
                plot_type="dot",
                show=False,
                max_display=style.max_display,
                cmap=style.summary_cmap,
                plot_size=None
            )
            fig = plt.gcf()
            fig.set_size_inches(*style.summary_figsize, forward=True)
            if SHOW_TOP_TITLES and title:
                plt.title(title)
            fig.tight_layout()
            saved = save_multi(fig, f"{out_stem}_summary", subdir=subdir)
            plt.show()
            plt.close(fig)
            return saved

        background = X.sample(min(len(X), 100), random_state=0) if isinstance(X, pd.DataFrame) else X[:100]
        use_X = X.sample(min(len(X), 200), random_state=0) if isinstance(X, pd.DataFrame) else X[:200]
        predict_fn = make_predict_fn(model, list(X.columns))
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = _reduce_shap_values(explainer.shap_values(use_X, nsamples=100))

        use_X_disp = use_X.copy()
        if isinstance(use_X_disp, pd.DataFrame):
            use_X_disp.columns = pretty_feature_names(list(use_X_disp.columns))

        plt.figure(figsize=style.summary_figsize)
        shap.summary_plot(
            shap_values,
            use_X_disp,
            plot_type="dot",
            show=False,
            max_display=style.max_display,
            cmap=style.summary_cmap,
            plot_size=None
        )
        fig = plt.gcf()
        fig.set_size_inches(*style.summary_figsize, forward=True)
        if SHOW_TOP_TITLES and title:
            plt.title(title)
        fig.tight_layout()
        saved = save_multi(fig, f"{out_stem}_summary", subdir=subdir)
        plt.show()
        plt.close(fig)
        return saved

    except Exception as e:
        print(f"[FAIL] SHAP summary plot failed: {e}")
        return []


def plot_shap_bar(model, X, out_stem, title="SHAP feature importance", style=None, subdir="shap"):
    if not SHAP_AVAILABLE:
        print("[SKIP] SHAP is disabled or unavailable.")
        return []
    style = SHAP_STYLE if style is None else style
    X = align_X_to_model(X, model)

    try:
        _, estimator, _ = split_pipeline(model)
        feature_names = list(X.columns)

        if is_tree_estimator(estimator):
            est, Xt = transform_X_for_estimator(model, X)
            Xt = Xt.copy()
            Xt.columns = feature_names

            explainer = shap.TreeExplainer(est)
            shap_values = _reduce_shap_values(explainer.shap_values(Xt))

            X_disp = Xt.copy()
            X_disp.columns = pretty_feature_names(list(X_disp.columns))

            plt.figure(figsize=style.bar_figsize)
            shap.summary_plot(
                shap_values,
                X_disp,
                plot_type="bar",
                show=False,
                max_display=style.max_display,
                color=style.bar_color,
                plot_size=None
            )
            fig = plt.gcf()
            fig.set_size_inches(*style.bar_figsize, forward=True)
            if SHOW_TOP_TITLES and title:
                plt.title(title)
            fig.tight_layout()
            saved = save_multi(fig, f"{out_stem}_bar", subdir=subdir)
            plt.show()
            plt.close(fig)
            return saved

        background = X.sample(min(len(X), 100), random_state=0) if isinstance(X, pd.DataFrame) else X[:100]
        use_X = X.sample(min(len(X), 200), random_state=0) if isinstance(X, pd.DataFrame) else X[:200]
        predict_fn = make_predict_fn(model, list(X.columns))
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = _reduce_shap_values(explainer.shap_values(use_X, nsamples=100))

        use_X_disp = use_X.copy()
        if isinstance(use_X_disp, pd.DataFrame):
            use_X_disp.columns = pretty_feature_names(list(use_X_disp.columns))

        plt.figure(figsize=style.bar_figsize)
        shap.summary_plot(
            shap_values,
            use_X_disp,
            plot_type="bar",
            show=False,
            max_display=style.max_display,
            color=style.bar_color,
            plot_size=None
        )
        fig = plt.gcf()
        fig.set_size_inches(*style.bar_figsize, forward=True)
        if SHOW_TOP_TITLES and title:
            plt.title(title)
        fig.tight_layout()
        saved = save_multi(fig, f"{out_stem}_bar", subdir=subdir)
        plt.show()
        plt.close(fig)
        return saved

    except Exception as e:
        print(f"[FAIL] SHAP bar plot failed: {e}")
        return []


def plot_regression_model_comparison(target, out_stem=None, style=None, subdir="comparison"):
    style = COMPARE_STYLE if style is None else style

    df, model_col = load_metrics_reg_tidy(target)
    train_r2_col = _find_col(df, ["train_r2", "r2_train"])
    test_r2_col = _find_col(df, ["test_r2", "r2_test"])

    if any(c is None for c in [train_r2_col, test_r2_col]):
        raise ValueError(f"Missing R² columns in metrics_reg_{target}_tuned.xlsx")

    preferred_order = ["GBR", "RFR", "SVR", "GPR", "KNR", "XGB", "DT", "Ridge", "LR"]
    present_models = df[model_col].astype(str).tolist()
    ordered_models = [m for m in preferred_order if m in present_models]
    ordered_models += [m for m in present_models if m not in ordered_models]

    df["_order_"] = pd.Categorical(df[model_col], categories=ordered_models, ordered=True)
    df = df.sort_values("_order_").reset_index(drop=True)

    models = df[model_col].astype(str).tolist()
    n = len(models)
    x = np.arange(n)
    w = style.bar_width

    fig, ax = plt.subplots(figsize=style.figsize)

    ax.bar(x - w/2, df[train_r2_col], width=w, color=style.train_color, alpha=style.alpha, label="Train")
    ax.bar(x + w/2, df[test_r2_col], width=w, color=style.test_color, alpha=style.alpha, label="Test")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel(r"$R^2$")
    ax.set_ylim(0, 1.05)
    apply_top_title(ax, f"Model comparison for {pretty_target_name(target)}")

    for i in range(n - 1):
        ax.axvline(i + 0.5, color=style.sep_line_color, linewidth=style.sep_line_width)

    for i in range(n):
        ax.axvline(i, color=style.inner_line_color,
                   linestyle=style.inner_line_style,
                   linewidth=style.inner_line_width,
                   alpha=0.9)

    ax.text(
        0.46, 0.97, "Train",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=style.top_text_fontsize,
        fontweight=style.top_text_weight,
        color=style.train_color
    )
    ax.text(
        0.54, 0.97, "Test",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=style.top_text_fontsize,
        fontweight=style.top_text_weight,
        color=style.test_color
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    apply_fontsizes_to_figure(fig)

    if out_stem is None:
        out_stem = f"{target}_model_comparison"

    saved = save_multi(fig, out_stem, subdir=subdir)
    plt.show()
    plt.close(fig)
    return saved


def plot_classification_model_comparison(out_stem="classification_model_comparison",
                                         style=None,
                                         subdir="comparison_cls"):
    style = CLS_COMPARE_STYLE if style is None else style

    df, model_col = load_metrics_cls_tidy()

    roc_col = _find_col(df, ["roc_auc_test", "test_roc_auc", "roc_auc"])
    pr_col = _find_col(df, ["pr_auc_test", "test_pr_auc", "average_precision", "ap_test"])

    if roc_col is None or pr_col is None:
        raise ValueError("Could not find ROC-AUC / PR-AUC columns in metrics_cls_tuned.xlsx")

    preferred_order = ["LR", "DT", "RF", "GBR", "SVC", "XGB", "KNC"]
    present_models = df[model_col].astype(str).tolist()
    ordered_models = [m for m in preferred_order if m in present_models]
    ordered_models += [m for m in present_models if m not in ordered_models]

    df["_order_"] = pd.Categorical(df[model_col], categories=ordered_models, ordered=True)
    df = df.sort_values("_order_").reset_index(drop=True)

    models = df[model_col].astype(str).tolist()
    n = len(models)
    x = np.arange(n)
    w = style.bar_width

    fig, ax = plt.subplots(figsize=style.figsize)

    ax.bar(x - w/2, df[roc_col], width=w, color=style.roc_color, alpha=style.alpha, label="ROC-AUC")
    ax.bar(x + w/2, df[pr_col], width=w, color=style.pr_color, alpha=style.alpha, label="PR-AUC")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    apply_top_title(ax, "Classification model comparison")

    for i in range(n - 1):
        ax.axvline(i + 0.5, color=style.sep_line_color, linewidth=style.sep_line_width)

    for i in range(n):
        ax.axvline(i, color=style.inner_line_color,
                   linestyle=style.inner_line_style,
                   linewidth=style.inner_line_width,
                   alpha=0.9)

    ax.text(
        0.46, 0.97, "ROC-AUC",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=style.top_text_fontsize,
        fontweight=style.top_text_weight,
        color=style.roc_color
    )
    ax.text(
        0.54, 0.97, "PR-AUC",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=style.top_text_fontsize,
        fontweight=style.top_text_weight,
        color=style.pr_color
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    apply_fontsizes_to_figure(fig)
    saved = save_multi(fig, out_stem, subdir=subdir)
    plt.show()
    plt.close(fig)
    return saved

# =========================
# Classification SHAP + Batch redraw
# =========================
def redraw_classification_shap(model_name=None):
    if not SHAP_AVAILABLE:
        print("[SKIP] SHAP is disabled or unavailable.")
        return []

    model_name = model_name or CLS_MODEL or choose_best_cls_model()
    model_path = locate_cls_model_path(model_name)
    model = load_model(model_path)

    X = get_X_for_shap_cls(model_name, model=model)
    print(f"[SHAP-CLS] model = {normalize_model_name(model_name)}")
    print(f"Features used for SHAP ({len(X.columns)}): {list(X.columns)}")

    out1 = plot_shap_summary(
        model,
        X,
        out_stem=f"{normalize_model_name(model_name)}_cls",
        title="SHAP summary plot for internal circulation classification"
    )

    out2 = plot_shap_bar(
        model,
        X,
        out_stem=f"{normalize_model_name(model_name)}_cls",
        title="SHAP feature importance for internal circulation classification"
    )

    return out1 + out2


def batch_redraw_all():
    # -------- Regression parity --------
    for target in ["Ll_star", "Lg_star", "Lsum_star"]:
        try:
            model_name = REG_MODELS.get(target) or choose_best_reg_model(target)
            print(f"[REG] {target} -> model = {normalize_model_name(model_name)}")
            preds = load_preds_reg(target)
            y_true_tr, y_pred_tr, y_true_te, y_pred_te = split_reg_predictions(preds, model_name)
            m = get_reg_metrics_for_model(target, model_name)
            train_r2 = m.get("train_r2", m.get("r2_train", None))
            test_r2 = m.get("test_r2", m.get("r2_test", None))

            plot_parity(
                y_true_tr, y_pred_tr, y_true_te, y_pred_te,
                out_stem=f"{target}_{normalize_model_name(model_name)}_parity",
                title=f"Parity plot for {pretty_target_name(target)} predicted by {normalize_model_name(model_name)}",
                train_r2=train_r2, test_r2=test_r2
            )
        except Exception as e:
            print(f"[WARN] Failed to redraw parity for {target}: {e}")

    # -------- Classification confusion --------
    try:
        cls_model_name = CLS_MODEL or choose_best_cls_model()
        print(f"[CLS] model = {normalize_model_name(cls_model_name)}")
        y_true, y_pred, _ = split_cls_predictions(load_preds_cls(), cls_model_name)
        cm = confusion_matrix(y_true, y_pred)
        plot_confusion(
            cm,
            out_stem=f"{normalize_model_name(cls_model_name)}_confusion",
            title=f"Confusion matrix of the {normalize_model_name(cls_model_name)} classifier"
        )
    except Exception as e:
        print(f"[WARN] Failed to redraw confusion matrix: {e}")

    # -------- Regression SHAP --------
    for target in ["Ll_star", "Lg_star", "Lsum_star"]:
        try:
            model_name = REG_MODELS.get(target) or choose_best_reg_model(target)
            model_path = locate_reg_model_path(target, model_name)
            model = load_model(model_path)
            X = get_X_for_shap_reg(target, model_name, model=model)
            print(f"[SHAP-REG] {target} -> model = {normalize_model_name(model_name)}")
            print(f"Features used for SHAP ({len(X.columns)}): {list(X.columns)}")

            plot_shap_summary(
                model, X,
                out_stem=f"{target}_{normalize_model_name(model_name)}",
                title=f"SHAP summary plot for {normalize_model_name(model_name)} ({pretty_target_name(target)})"
            )
            plot_shap_bar(
                model, X,
                out_stem=f"{target}_{normalize_model_name(model_name)}",
                title=f"SHAP feature importance for {normalize_model_name(model_name)} ({pretty_target_name(target)})"
            )
        except Exception as e:
            print(f"[WARN] Failed to redraw SHAP for {target}: {e}")

    # -------- Regression comparison --------
    for target in ["Ll_star", "Lg_star", "Lsum_star"]:
        try:
            print(f"[COMPARE-REG] {target}")
            plot_regression_model_comparison(target)
        except Exception as e:
            print(f"[WARN] Failed to draw comparison plot for {target}: {e}")

    # -------- Classification SHAP --------
    try:
        redraw_classification_shap()
    except Exception as e:
        print(f"[WARN] Failed to redraw classification SHAP: {e}")

    # -------- Classification comparison --------
    try:
        print("[COMPARE-CLS]")
        plot_classification_model_comparison()
    except Exception as e:
        print(f"[WARN] Failed to draw classification comparison plot: {e}")

# =========================
# Single redraw functions
# =========================
def redraw_one_parity(target="Lg_star", model_name=None):
    model_name = model_name or REG_MODELS.get(target) or choose_best_reg_model(target)
    preds = load_preds_reg(target)
    y_true_tr, y_pred_tr, y_true_te, y_pred_te = split_reg_predictions(preds, model_name)
    m = get_reg_metrics_for_model(target, model_name)
    train_r2 = m.get("train_r2", m.get("r2_train", None))
    test_r2 = m.get("test_r2", m.get("r2_test", None))
    return plot_parity(
        y_true_tr, y_pred_tr, y_true_te, y_pred_te,
        out_stem=f"{target}_{normalize_model_name(model_name)}_parity_single",
        title=f"Parity plot for {pretty_target_name(target)} predicted by {normalize_model_name(model_name)}",
        train_r2=train_r2, test_r2=test_r2
    )

def redraw_one_confusion(model_name=None):
    model_name = model_name or CLS_MODEL or choose_best_cls_model()
    y_true, y_pred, _ = split_cls_predictions(load_preds_cls(), model_name)
    cm = confusion_matrix(y_true, y_pred)
    return plot_confusion(
        cm,
        out_stem=f"{normalize_model_name(model_name)}_confusion_single",
        title=f"Confusion matrix of the {normalize_model_name(model_name)} classifier"
    )

def redraw_one_shap(target="Lg_star", model_name=None):
    model_name = model_name or REG_MODELS.get(target) or choose_best_reg_model(target)
    model_path = locate_reg_model_path(target, model_name)
    model = load_model(model_path)
    X = get_X_for_shap_reg(target, model_name, model=model)
    print(f"Features used for SHAP ({len(X.columns)}): {list(X.columns)}")
    out1 = plot_shap_summary(
        model, X,
        out_stem=f"{target}_{normalize_model_name(model_name)}_single",
        title=f"SHAP summary plot for {normalize_model_name(model_name)} ({pretty_target_name(target)})"
    )
    out2 = plot_shap_bar(
        model, X,
        out_stem=f"{target}_{normalize_model_name(model_name)}_single",
        title=f"SHAP feature importance for {normalize_model_name(model_name)} ({pretty_target_name(target)})"
    )
    return out1 + out2

def redraw_one_comparison(target="Lg_star"):
    return plot_regression_model_comparison(target)

def redraw_one_classification_shap(model_name=None):
    return redraw_classification_shap(model_name=model_name)

def redraw_one_classification_comparison():
    return plot_classification_model_comparison()

# Optional: change global visual settings here before drawing
# ---------------------------------------------------------
# 1) Modify SHAP ratio:
set_shap_figsize(6, 4)
# set_shap_figsize(9, 7)
#
# 2) Modify all font sizes:
set_font_scale(1.15)
# set_font_scale(1.30)
pass

batch_redraw_all()
