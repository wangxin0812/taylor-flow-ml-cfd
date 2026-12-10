"""Feature transformation copied from the supplied training notebook."""
import numpy as np
import pandas as pd
EPS = 1e-12
H_FIXED_M = 1e-3
RHO_L = 1000.0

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
