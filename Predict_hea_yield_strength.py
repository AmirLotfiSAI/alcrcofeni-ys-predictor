import os
import re
import joblib
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MASTER_PATH = os.path.join(DATA_DIR, "Consolidated_Master_14k_Alloys.csv")
NEW_XLSX_PATH = os.path.join(DATA_DIR, "AlCoCrNiFe.xlsx")

TARGET_COL = "PROPERTY: YS (MPa)"
TEMP_COL = r"PROPERTY: Test temperature ($^\circ$C)"
GS_COL = r"PROPERTY: grain size ($\mu$m)"
DENS_COL = "PROPERTY: Calculated Density (g/cm$^3$)"
YOUNGS_COL = "PROPERTY: Calculated Young modulus (GPa)"
REQUIRED_ELEMENTS = ["Al", "Cr", "Co", "Ni", "Fe"]

ELEM_FULL_PROPS = {
    "Ag": (1.445, 11, 1.93, 1234.9, 30.0, 107.87, 10.49, 83.0, 2.95, 1.11),
    "Al": (1.432, 3, 1.61, 933.5, 26.0, 26.98, 2.70, 70.0, 3.39, 0.67),
    "As": (1.245, 5, 2.18, 1090.0, 8.0, 74.92, 5.78, 8.0, 2.96, 1.10),
    "Au": (1.442, 11, 2.54, 1337.3, 27.0, 196.97, 19.30, 78.0, 3.81, 0.93),
    "B": (0.820, 3, 2.04, 2349.0, 200.0, 10.81, 2.34, 400.0, 5.81, 2.20),
    "Ba": (2.174, 2, 0.89, 1000.0, 4.9, 137.33, 3.51, 13.0, 1.90, 0.70),
    "Be": (1.128, 2, 1.57, 1560.0, 132.0, 9.01, 1.85, 287.0, 3.32, 1.15),
    "Bi": (1.545, 5, 2.02, 544.7, 12.0, 208.98, 9.78, 32.0, 2.18, 0.55),
    "C": (0.773, 4, 2.55, 3800.0, 200.0, 12.01, 2.26, 450.0, 7.37, 2.80),
    "Ca": (1.974, 2, 1.00, 1115.0, 7.4, 40.08, 1.55, 20.0, 1.84, 0.80),
    "Cd": (1.489, 12, 1.69, 594.2, 19.0, 112.41, 8.65, 50.0, 1.16, 0.42),
    "Ce": (1.825, 3, 1.12, 1068.0, 14.0, 140.12, 6.77, 34.0, 4.32, 1.15),
    "Co": (1.251, 9, 1.88, 1768.0, 75.0, 58.93, 8.90, 209.0, 4.39, 1.34),
    "Cr": (1.249, 6, 1.66, 2180.0, 115.0, 52.00, 7.19, 279.0, 4.10, 2.00),
    "Cs": (2.655, 1, 0.79, 301.6, 1.7, 132.91, 1.93, 1.7, 0.80, 0.28),
    "Cu": (1.278, 11, 1.90, 1357.8, 48.0, 63.55, 8.96, 130.0, 3.49, 1.28),
    "Dy": (1.773, 3, 1.22, 1680.0, 25.0, 162.50, 8.55, 61.0, 3.04, 1.20),
    "Er": (1.757, 3, 1.24, 1802.0, 28.0, 167.26, 9.07, 70.0, 3.29, 1.25),
    "Eu": (1.984, 2, 1.20, 1099.0, 7.9, 151.96, 5.24, 18.0, 1.86, 0.85),
    "Fe": (1.241, 8, 1.83, 1811.0, 82.0, 55.85, 7.87, 211.0, 4.28, 1.60),
    "Ga": (1.392, 3, 1.81, 302.9, 37.0, 69.72, 5.91, 9.8, 2.81, 0.52),
    "Gd": (1.801, 3, 1.20, 1585.0, 22.0, 157.25, 7.90, 55.0, 4.14, 1.20),
    "Ge": (1.240, 4, 2.01, 1211.4, 56.0, 72.63, 5.32, 103.0, 3.85, 1.80),
    "Hf": (1.578, 4, 1.30, 2506.0, 30.0, 178.49, 13.31, 78.0, 6.44, 2.15),
    "Ho": (1.766, 3, 1.23, 1734.0, 26.0, 164.93, 8.80, 65.0, 3.14, 1.22),
    "In": (1.663, 3, 1.78, 429.8, 3.8, 114.82, 7.31, 11.0, 2.52, 0.55),
    "Ir": (1.357, 9, 2.20, 2719.0, 210.0, 192.22, 22.56, 528.0, 6.94, 1.97),
    "K": (2.272, 1, 0.82, 336.5, 1.3, 39.10, 0.86, 3.5, 0.93, 0.34),
    "La": (1.879, 3, 1.10, 1193.0, 14.0, 138.91, 6.15, 37.0, 4.47, 1.10),
    "Li": (1.519, 1, 0.98, 453.7, 4.2, 6.94, 0.53, 4.9, 1.63, 0.48),
    "Lu": (1.735, 3, 1.27, 1925.0, 27.0, 174.97, 9.84, 69.0, 4.43, 1.35),
    "Mg": (1.601, 2, 1.31, 923.0, 17.0, 24.31, 1.74, 45.0, 1.51, 0.79),
    "Mn": (1.350, 7, 1.55, 1519.0, 80.0, 54.94, 7.44, 198.0, 2.92, 1.15),
    "Mo": (1.363, 6, 2.16, 2896.0, 126.0, 95.95, 10.28, 329.0, 6.82, 2.90),
    "N": (0.750, 5, 3.04, 63.2, 0.0, 14.01, 1.25, 0.0, 4.92, 1.50),
    "Na": (1.858, 1, 0.93, 370.9, 3.3, 22.99, 0.97, 10.0, 1.11, 0.36),
    "Nb": (1.429, 5, 1.60, 2750.0, 38.0, 92.91, 8.57, 105.0, 7.57, 2.65),
    "Nd": (1.821, 3, 1.14, 1297.0, 16.0, 144.24, 7.01, 41.0, 3.40, 1.12),
    "Ni": (1.246, 10, 1.91, 1728.0, 76.0, 58.69, 8.91, 200.0, 4.44, 1.79),
    "Os": (1.352, 8, 2.20, 3306.0, 222.0, 190.23, 22.59, 550.0, 8.17, 2.40),
    "P": (1.060, 5, 2.19, 317.3, 3.0, 30.97, 1.82, 11.0, 3.43, 1.00),
    "Pa": (1.606, 5, 1.50, 1841.0, 40.0, 231.04, 15.37, 100.0, 6.28, 1.60),
    "Pb": (1.750, 4, 2.33, 600.6, 5.6, 207.20, 11.34, 16.0, 2.03, 0.58),
    "Pd": (1.375, 10, 2.20, 1828.1, 44.0, 106.42, 12.02, 121.0, 3.89, 1.70),
    "Pm": (1.811, 3, 1.13, 1315.0, 18.0, 145.00, 7.26, 46.0, 3.40, 1.12),
    "Pr": (1.828, 3, 1.13, 1208.0, 15.0, 140.91, 6.77, 37.0, 3.70, 1.12),
    "Pt": (1.387, 10, 2.28, 2041.4, 61.0, 195.08, 21.45, 168.0, 5.84, 1.35),
    "Pu": (1.592, 8, 1.28, 912.5, 43.0, 244.00, 19.84, 96.0, 3.57, 1.20),
    "Rb": (2.475, 1, 0.82, 312.5, 1.1, 85.47, 1.53, 2.4, 0.85, 0.30),
    "Re": (1.375, 7, 1.90, 3459.0, 178.0, 186.21, 21.02, 463.0, 8.03, 2.50),
    "Rh": (1.345, 9, 2.28, 2237.0, 150.0, 102.91, 12.41, 275.0, 5.75, 1.71),
    "Ru": (1.338, 8, 2.20, 2607.0, 173.0, 101.07, 12.37, 447.0, 6.74, 2.05),
    "Sb": (1.450, 5, 2.05, 903.8, 20.0, 121.76, 6.68, 55.0, 2.75, 0.80),
    "Sc": (1.641, 3, 1.36, 1814.0, 29.0, 44.96, 2.99, 74.0, 3.90, 1.20),
    "Se": (1.160, 6, 2.55, 494.0, 3.7, 78.97, 4.81, 10.0, 2.46, 0.70),
    "Si": (1.153, 4, 1.90, 1687.0, 60.0, 28.09, 2.33, 150.0, 4.63, 2.10),
    "Sm": (1.802, 3, 1.17, 1345.0, 13.0, 150.36, 7.52, 50.0, 2.14, 1.05),
    "Sn": (1.620, 4, 1.96, 505.1, 18.0, 118.71, 7.31, 50.0, 3.14, 0.51),
    "Sr": (2.151, 2, 0.95, 1050.0, 6.1, 87.62, 2.64, 15.7, 1.72, 0.75),
    "Ta": (1.430, 5, 1.50, 3290.0, 69.0, 180.95, 16.65, 186.0, 8.10, 2.95),
    "Tb": (1.782, 3, 1.20, 1629.0, 23.0, 158.93, 8.23, 56.0, 4.05, 1.20),
    "Tc": (1.358, 7, 1.90, 2430.0, 123.0, 98.00, 11.50, 322.0, 6.85, 2.10),
    "Te": (1.432, 6, 2.10, 722.7, 16.0, 127.60, 6.24, 43.0, 2.19, 0.65),
    "Th": (1.798, 4, 1.30, 2023.0, 31.0, 232.04, 11.72, 79.0, 6.20, 1.28),
    "Ti": (1.462, 4, 1.54, 1941.0, 44.0, 47.87, 4.51, 116.0, 4.85, 1.55),
    "Tl": (1.700, 3, 1.62, 577.0, 2.8, 204.38, 11.85, 8.0, 1.88, 0.46),
    "Tm": (1.746, 3, 1.25, 1818.0, 29.0, 168.93, 9.32, 74.0, 2.42, 1.15),
    "U": (1.542, 6, 1.38, 1405.3, 74.0, 238.03, 19.05, 208.0, 5.55, 1.30),
    "V": (1.316, 5, 1.63, 2183.0, 47.0, 50.94, 6.11, 128.0, 5.31, 2.10),
    "W": (1.367, 6, 2.36, 3695.0, 161.0, 183.84, 19.25, 411.0, 8.90, 3.60),
    "Y": (1.801, 3, 1.22, 1799.0, 26.0, 88.91, 4.47, 64.0, 4.37, 1.40),
    "Yb": (1.940, 2, 1.10, 1097.0, 9.9, 173.05, 6.90, 24.0, 1.60, 0.80),
    "Zn": (1.332, 12, 1.65, 692.7, 43.0, 65.38, 7.14, 108.0, 1.35, 0.54),
    "Zr": (1.603, 4, 1.33, 2128.0, 33.0, 91.22, 6.52, 68.0, 6.25, 1.75),
}

DH_PAIRS = {
    ("Al", "C"): -36, ("Al", "Co"): -19, ("Al", "Cr"): -10, ("Al", "Cu"): -1,
    ("Al", "Fe"): -11, ("Al", "Mg"): -2, ("Al", "Mn"): -19, ("Al", "Mo"): -5,
    ("Al", "Nb"): -18, ("Al", "Ni"): -22, ("Al", "Si"): -19, ("Al", "Ti"): -30,
    ("Al", "V"): -16, ("Al", "Zn"): 1,
    ("C", "Co"): -42, ("C", "Cr"): -61, ("C", "Cu"): 33, ("C", "Fe"): -50,
    ("C", "Mn"): -66, ("C", "Mo"): -67, ("C", "Nb"): -102, ("C", "Ni"): -39,
    ("C", "Si"): -39, ("C", "Ti"): -109, ("C", "V"): -82,
    ("Co", "Cr"): -4, ("Co", "Cu"): 6, ("Co", "Fe"): -1, ("Co", "Mg"): 3,
    ("Co", "Mn"): -5, ("Co", "Mo"): -5, ("Co", "Nb"): -25, ("Co", "Ni"): 0,
    ("Co", "Si"): -38, ("Co", "Ti"): -28, ("Co", "V"): -14, ("Co", "Zn"): -5,
    ("Cr", "Cu"): 12, ("Cr", "Fe"): -1, ("Cr", "Mg"): 24, ("Cr", "Mn"): 2,
    ("Cr", "Mo"): 0, ("Cr", "Nb"): -7, ("Cr", "Ni"): -7, ("Cr", "Si"): -37,
    ("Cr", "Ti"): -7, ("Cr", "V"): -2, ("Cr", "Zn"): 5,
    ("Cu", "Fe"): 13, ("Cu", "Mg"): -3, ("Cu", "Mn"): 4, ("Cu", "Mo"): 19,
    ("Cu", "Nb"): 3, ("Cu", "Ni"): 4, ("Cu", "Si"): -19, ("Cu", "Ti"): -9,
    ("Cu", "V"): 5, ("Cu", "Zn"): 1,
    ("Fe", "Mg"): 18, ("Fe", "Mn"): 0, ("Fe", "Mo"): -2, ("Fe", "Nb"): -16,
    ("Fe", "Ni"): -2, ("Fe", "Si"): -35, ("Fe", "Ti"): -17, ("Fe", "V"): -7,
    ("Fe", "Zn"): 4,
    ("Mg", "Ni"): -4, ("Mg", "Si"): -26, ("Mg", "Ti"): 16, ("Mg", "Zn"): -4,
    ("Mn", "Mo"): 5, ("Mn", "Nb"): -4, ("Mn", "Ni"): -8, ("Mn", "Si"): -45,
    ("Mn", "Ti"): -8, ("Mn", "V"): -1,
    ("Mo", "Nb"): -6, ("Mo", "Ni"): -7, ("Mo", "Si"): -35, ("Mo", "Ti"): -4,
    ("Mo", "V"): 0,
    ("Nb", "Ni"): -30, ("Nb", "Si"): -56, ("Nb", "Ti"): 2, ("Nb", "V"): -1,
    ("Ni", "Si"): -40, ("Ni", "Ti"): -35, ("Ni", "V"): -18, ("Ni", "Zn"): -9,
    ("Si", "Ti"): -66, ("Si", "V"): -48,
    ("Ti", "V"): -2,
}

ROUTE_GRAIN_PRIORS_UM = {
    "POWDER": 0.5,
    "WROUGHT": 8.0,
    "ANNEAL": 35.0,
    "CAST": 50.0,
    "OTHER": 25.0,
    "Unknown": 30.0,
}

LEAKY_COLS = [
    "REFERENCE: doi",
    "PROPERTY: UTS (MPa)",
    "PROPERTY: HV",
    "PROPERTY: Elongation (%)",
    "PROPERTY: Elongation plastic (%)",
    "PROPERTY: Exp. Young modulus (GPa)",
    "PROPERTY: Exp. Density (g/cm$^3$)",
]


class FeatureNameSanitizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        seen = {}
        clean_names = []
        for col in X.columns:
            c = re.sub(r"[^A-Za-z0-9_]+", "_", str(col)).strip("_")
            if c in seen:
                seen[c] += 1
                c = f"{c}_{seen[c]}"
            else:
                seen[c] = 0
            clean_names.append(c)
        self.clean_names_ = clean_names
        return self

    def transform(self, X):
        out = X.copy()
        out.columns = self.clean_names_
        return out


def infer_bcc_fcc_other(row):
    other_phases = [
        "PHASE: B2", "PHASE: HCP", "PHASE: L12", "PHASE: Laves",
        "PHASE: Sec.", "PHASE: Other", "PHASE: Multi-phase", "PHASE: IM", "PHASE: AM",
    ]
    has_other = any(row.get(c, 0) == 1 for c in other_phases)
    is_bcc = row.get("PHASE: BCC", 0) == 1
    is_fcc = row.get("PHASE: FCC", 0) == 1
    if is_bcc and not is_fcc and not has_other:
        return "BCC"
    if is_fcc and not is_bcc and not has_other:
        return "FCC"
    return "other"


def load_and_merge_master(master_path, new_xlsx_path=None):
    master_df = pd.read_csv(master_path, low_memory=False)
    master_cols = list(master_df.columns)
    all_74_els = master_cols[:74]

    if new_xlsx_path and os.path.exists(new_xlsx_path):
        new_raw = pd.read_excel(new_xlsx_path, sheet_name="Sheet1")
        new_aligned = new_raw.drop(columns=["Row"], errors="ignore").copy()
        for col in master_cols:
            if col not in new_aligned.columns:
                new_aligned[col] = 0 if col == "PHASE: IM" else np.nan
        new_aligned = new_aligned[master_cols].copy()
        new_aligned["PROPERTY: Processing method"] = (
            new_aligned["PROPERTY: Processing method"].fillna("Unknown").astype(str).str.strip().str.upper()
        )
        new_aligned["PROPERTY: Type of test"] = (
            new_aligned["PROPERTY: Type of test"].fillna("Unknown").astype(str).str.strip().str.upper()
        )
        new_aligned["PROPERTY: BCC/FCC/other"] = new_aligned.apply(infer_bcc_fcc_other, axis=1)
        master_df = pd.concat([master_df, new_aligned], ignore_index=True)

    for col in ["PROPERTY: BCC/FCC/other", "PROPERTY: Processing method", "PROPERTY: Type of test"]:
        if col in master_df.columns:
            master_df[col] = master_df[col].fillna("Unknown").astype(str).str.strip()

    dedup_key = (
        master_df[all_74_els].fillna(0).round(2).astype(str).agg("_".join, axis=1)
        + "|" + master_df[TEMP_COL].fillna(25.0).round(1).astype(str)
        + "|" + master_df[GS_COL].fillna(-1).round(2).astype(str)
        + "|" + master_df["PROPERTY: Type of test"]
        + "|" + master_df["PROPERTY: Processing method"]
        + "|" + master_df[TARGET_COL].fillna(-1).round(1).astype(str)
    )
    master_df = master_df.loc[~dedup_key.duplicated(keep="first")].reset_index(drop=True)
    return master_df, all_74_els


def compute_physics_descriptors(df_in, all_elements, is_target_flag):
    base = df_in.copy()
    missing_els = {el: 0.0 for el in all_elements if el not in base.columns}
    if missing_els:
        base = pd.concat([base, pd.DataFrame(missing_els, index=base.index)], axis=1)
    base[all_elements] = base[all_elements].fillna(0.0)

    comp = base[all_elements].values
    row_sums = comp.sum(axis=1, keepdims=True)
    c = comp / np.where(row_sums == 0, 1.0, row_sums)

    prop_mat = np.array([ELEM_FULL_PROPS[el] for el in all_elements])
    r, vec, chi, tm, g, aw, rho, e_mod, ecoh, ev = prop_mat.T

    molar_mass = c @ aw
    molar_vol = c @ (aw / rho)
    calc_density = molar_mass / np.where(molar_vol == 0, 1.0, molar_vol)
    if DENS_COL not in base.columns:
        base[DENS_COL] = np.nan
    base[DENS_COL] = base[DENS_COL].fillna(pd.Series(calc_density, index=base.index))

    if YOUNGS_COL not in base.columns:
        base[YOUNGS_COL] = np.nan
    base[YOUNGS_COL] = base[YOUNGS_COL].fillna(pd.Series(c @ e_mod, index=base.index))

    n_el = len(all_elements)
    h_mat = np.zeros((n_el, n_el))
    for i, el1 in enumerate(all_elements):
        for j, el2 in enumerate(all_elements):
            if i != j:
                h_mat[i, j] = DH_PAIRS.get((el1, el2), DH_PAIRS.get((el2, el1), 0.0))

    h_neg_mat = np.minimum(h_mat, 0.0)
    h_pos_mat = np.maximum(h_mat, 0.0)

    r_bar, vec_bar, chi_bar, tm_bar, g_bar = c @ r, c @ vec, c @ chi, c @ tm, c @ g
    ecoh_bar, ev_bar = c @ ecoh, c @ ev
    c_safe = np.where(c > 0, c, 1.0)
    ds_mix = -8.314 * np.sum(np.where(c > 0, c * np.log(c_safe), 0.0), axis=1)

    dh_mix = 2.0 * np.sum((c @ h_mat) * c, axis=1)
    dh_neg = 2.0 * np.sum((c @ h_neg_mat) * c, axis=1)
    dh_pos = 2.0 * np.sum((c @ h_pos_mat) * c, axis=1)

    delta_r_frac = np.sqrt(np.sum(c * ((1.0 - r[None, :] / np.where(r_bar[:, None] == 0, 1.0, r_bar[:, None])) ** 2), axis=1))
    delta_g_frac = np.sqrt(np.sum(c * ((1.0 - g[None, :] / np.where(g_bar[:, None] == 0, 1.0, g_bar[:, None])) ** 2), axis=1))
    eps_labusch = np.sqrt(delta_g_frac ** 2 + (3.0 * delta_r_frac) ** 2)

    el_idx = {el: i for i, el in enumerate(all_elements)}
    c_al, c_cr, c_co, c_ni, c_cu = c[:, el_idx["Al"]], c[:, el_idx["Cr"]], c[:, el_idx["Co"]], c[:, el_idx["Ni"]], c[:, el_idx["Cu"]]
    ref_els = [el for el in ["Mo", "Nb", "Ta", "W", "Ti", "Zr", "Hf", "V", "Si", "C", "B"] if el in el_idx]

    temp_c = base[TEMP_COL].fillna(25.0).values
    t_h = (temp_c + 273.15) / np.where(tm_bar == 0, 1.0, tm_bar)
    g_eff_t = g_bar * np.maximum(1.0 - 0.5 * t_h, 0.1)

    proc_series = base["PROPERTY: Processing method"].fillna("Unknown").astype(str).str.strip()
    is_measured_gs = (base[GS_COL].notna() & (base[GS_COL] > 0)).values if GS_COL in base.columns else np.zeros(len(base), dtype=bool)
    prior_gs = proc_series.map(ROUTE_GRAIN_PRIORS_UM).fillna(30.0).values
    eff_gs = np.where(is_measured_gs, base[GS_COL].fillna(30.0).values, prior_gs)
    eff_d_inv_sqrt = 1.0 / np.sqrt(np.maximum(eff_gs, 0.05))

    is_powder = (proc_series == "POWDER").values.astype(float)
    is_wrought = (proc_series == "WROUGHT").values.astype(float)
    is_comp_test = (base["PROPERTY: Type of test"].fillna("T").astype(str).str.strip() == "C").values.astype(float)

    new_cols = {
        "DESC: Grain_Size_Measured_Flag": is_measured_gs.astype(float),
        "DESC: Effective_d_inv_sqrt": eff_d_inv_sqrt,
        "DESC: Hall_Petch_Est_MPa": 144.0 + 674.0 * eff_d_inv_sqrt,
        "DESC: Powder_BCC_Boost": is_powder * (vec_bar <= 7.20).astype(float) * (1.0 - t_h),
        "DESC: Wrought_ColdWork_Boost": is_wrought * (temp_c <= 300.0).astype(float) * g_eff_t,
        "DESC: Test_Mode_Is_Compression": is_comp_test,
        "DESC: VEC": vec_bar,
        "DESC: delta_r (%)": delta_r_frac * 100.0,
        "DESC: delta_G (%)": delta_g_frac * 100.0,
        "DESC: delta_chi": np.sqrt(np.sum(c * ((chi[None, :] - chi_bar[:, None]) ** 2), axis=1)),
        "DESC: dS_mix": ds_mix,
        "DESC: Tm_avg (K)": tm_bar,
        "DESC: G_avg (GPa)": g_bar,
        "DESC: Num_Elements": (c > 0.005).sum(axis=1),
        "DESC: dH_mix (kJ/mol)": dh_mix,
        "DESC: dH_neg (kJ/mol)": dh_neg,
        "DESC: dH_pos (kJ/mol)": dh_pos,
        "DESC: Al_Ni_Order_Drive": 4.0 * c_al * c_ni * 22.0,
        "DESC: Cu_Segregation_Index": c_cu * dh_pos,
        "DESC: Omega": (tm_bar * ds_mix) / (np.abs(dh_mix) * 1000.0 + 1e-6),
        "DESC: Ev_avg (eV)": ev_bar,
        "DESC: Ecoh_avg (eV)": ecoh_bar,
        "DESC: delta_Ecoh (eV)": np.sqrt(np.sum(c * ((ecoh[None, :] - ecoh_bar[:, None]) ** 2), axis=1)),
        "DESC: Labusch_SS_Index": g_bar * (eps_labusch ** (4.0 / 3.0)),
        "DESC: Al_Ni_Ratio": c_al / np.maximum(c_ni, 0.01),
        "DESC: Refractory_Interstitial_Sum": np.sum(c[:, [el_idx[e] for e in ref_els]], axis=1),
        "DESC: Homologous_Temp": t_h,
        "DESC: G_eff_T (GPa)": g_eff_t,
        "DESC: Is_AlCrCoNiFe_System": np.full(len(base), is_target_flag, dtype=int),
    }
    base = base.drop(columns=[k for k in new_cols if k in base.columns])
    return pd.concat([base, pd.DataFrame(new_cols, index=base.index)], axis=1)


def prepare_datasets(master_df, all_74_els):
    df_ys = master_df[master_df[TARGET_COL].notna() & (master_df[TARGET_COL] > 0)].copy()
    df_ys = df_ys.drop(columns=[c for c in LEAKY_COLS if c in df_ys.columns])

    is_target = (df_ys[REQUIRED_ELEMENTS].fillna(0) > 0).all(axis=1)
    tgt_raw = df_ys[is_target].copy().reset_index(drop=True)
    aux_raw = df_ys[~is_target].copy().reset_index(drop=True)

    tgt_df = compute_physics_descriptors(tgt_raw, all_74_els, is_target_flag=1)
    aux_df = compute_physics_descriptors(aux_raw, all_74_els, is_target_flag=0)

    tgt_groups = tgt_df[all_74_els].round(2).astype(str).agg("_".join, axis=1)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(tgt_df, tgt_df[TARGET_COL], groups=tgt_groups))

    train_tgt = tgt_df.iloc[train_idx].reset_index(drop=True)
    test_df = tgt_df.iloc[test_idx].reset_index(drop=True)

    test_groups_set = set(test_df[all_74_els].round(2).astype(str).agg("_".join, axis=1))
    aux_groups = aux_df[all_74_els].round(2).astype(str).agg("_".join, axis=1)
    aux_df = aux_df.loc[~aux_groups.isin(test_groups_set)].reset_index(drop=True)

    return train_tgt, aux_df, test_df


def build_model_pipeline(model_name, params, prep_pandas, prep_et):
    clean_params = {k: v for k, v in params.items() if k not in ["tgt_w", "sim_g"]}
    if model_name == "xgb":
        return Pipeline([
            ("prep", clone(prep_pandas)),
            ("clean", FeatureNameSanitizer()),
            ("reg", XGBRegressor(**clean_params, objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1)),
        ])
    if model_name == "cat":
        return CatBoostRegressor(**clean_params, random_seed=42, thread_count=-1, verbose=0)
    if model_name == "lgb":
        return Pipeline([
            ("prep", clone(prep_pandas)),
            ("clean", FeatureNameSanitizer()),
            ("reg", LGBMRegressor(**clean_params, random_state=42, n_jobs=-1, verbose=-1)),
        ])
    return Pipeline([
        ("prep", clone(prep_et)),
        ("clean", FeatureNameSanitizer()),
        ("reg", ExtraTreesRegressor(**clean_params, random_state=42, n_jobs=-1)),
    ])


def fit_model(model_name, model, X_tr, y_tr, sample_weight, cat_features):
    if model_name == "cat":
        model.fit(X_tr, y_tr, cat_features=cat_features, sample_weight=sample_weight)
    else:
        model.fit(X_tr, y_tr, reg__sample_weight=sample_weight)
    return model


def tune_model(model_name, X_tgt, y_tgt, X_aux, y_aux, aux_sim, target_folds, aux_folds, prep_pandas, prep_et, cat_features, n_trials=25):
    def objective(trial):
        tgt_w = trial.suggest_float("tgt_w", 3.5, 9.0)
        sim_g = trial.suggest_float("sim_g", 0.0, 1.5)
        if model_name == "xgb":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 220, 550),
                "max_depth": trial.suggest_int("max_depth", 4, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 2.0, 25.0, log=True),
            }
        elif model_name == "cat":
            params = {
                "iterations": trial.suggest_int("iterations", 250, 700),
                "depth": trial.suggest_int("depth", 4, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
            }
        elif model_name == "lgb":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 500),
                "num_leaves": trial.suggest_int("num_leaves", 12, 45),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.09, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 20),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            }
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 250, 500),
                "max_depth": trial.suggest_int("max_depth", 10, 24),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 5),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 3),
                "max_features": trial.suggest_float("max_features", 0.5, 1.0),
            }

        rmses = []
        for (t_tr, t_va), (a_tr, _) in zip(target_folds, aux_folds):
            X_tr = pd.concat([X_tgt.iloc[t_tr], X_aux.iloc[a_tr]], ignore_index=True)
            y_tr = np.concatenate([y_tgt[t_tr], y_aux[a_tr]])
            w_tr = np.concatenate([np.full(len(t_tr), tgt_w), aux_sim[a_tr] ** sim_g])
            model = build_model_pipeline(model_name, params, prep_pandas, prep_et)
            fit_model(model_name, model, X_tr, y_tr, w_tr, cat_features)
            rmses.append(root_mean_squared_error(y_tgt[t_va], model.predict(X_tgt.iloc[t_va])))
        return float(np.mean(rmses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def screen_virtual_alloys(models, weights, feature_cols, cat_features, all_74_els, test_df):
    al_vals = np.linspace(0.1, 1.5, 15)
    mo_vals = [0.0, 0.1, 0.2, 0.3, 0.5]
    ti_vals = [0.0, 0.1, 0.2, 0.3, 0.5]
    cu_vals = [0.0, 0.2, 0.5]
    proc_routes = ["CAST", "WROUGHT", "ANNEAL"]

    base_comps = []
    for al in al_vals:
        for mo in mo_vals:
            for ti in ti_vals:
                for cu in cu_vals:
                    if mo > 0 and ti > 0 and cu > 0:
                        continue
                    moles = {"Al": al, "Co": 1.0, "Cr": 1.0, "Fe": 1.0, "Ni": 1.0, "Mo": mo, "Ti": ti, "Cu": cu}
                    tot = sum(moles.values())
                    row = {k: round((v / tot) * 100.0, 3) for k, v in moles.items()}
                    row["Formula"] = "".join(
                        f"{k}{v:g}" for k, v in [("Al", al), ("Co", 1.0), ("Cr", 1.0), ("Fe", 1.0), ("Ni", 1.0), ("Mo", mo), ("Ti", ti), ("Cu", cu)]
                        if v > 0
                    )
                    base_comps.append(row)

    comp_df = pd.DataFrame(base_comps).drop_duplicates(subset=["Formula"]).reset_index(drop=True)
    cand_list = []
    for proc in proc_routes:
        tmp = comp_df.copy()
        tmp["PROPERTY: Processing method"] = proc
        tmp["PROPERTY: Type of test"] = "T"
        tmp[TEMP_COL] = 25.0
        tmp[GS_COL] = np.nan
        cand_list.append(tmp)

    cand_raw = pd.concat(cand_list, ignore_index=True)
    cand_df = compute_physics_descriptors(cand_raw, all_74_els, is_target_flag=1)
    cand_df["PROPERTY: BCC/FCC/other"] = np.where(
        cand_df["DESC: VEC"] >= 8.0, "FCC", np.where(cand_df["DESC: VEC"] <= 6.87, "BCC", "other")
    )

    X_cand = cand_df.reindex(columns=feature_cols, fill_value=0.0).copy()
    X_cand_cb = X_cand.copy()
    for c in cat_features:
        X_cand_cb[c] = X_cand_cb[c].astype(str)

    preds_mat = np.column_stack([
        models["xgb"].predict(X_cand),
        models["cat"].predict(X_cand_cb),
        models["lgb"].predict(X_cand),
        models["et"].predict(X_cand),
    ])
    ys_pred = preds_mat @ weights

    cand_df["Pred_YS_MPa"] = np.round(ys_pred, 1)
    cand_df["Uncertainty_Std"] = np.round(preds_mat.std(axis=1), 1)
    cand_df["Density_g_cm3"] = np.round(cand_df[DENS_COL], 3)
    cand_df["Specific_YS"] = np.round(ys_pred / cand_df[DENS_COL], 1)
    cand_df["VEC"] = np.round(cand_df["DESC: VEC"], 2)

    test_74 = set(test_df[all_74_els].round(2).astype(str).agg("_".join, axis=1))
    cand_74 = cand_df[all_74_els].round(2).astype(str).agg("_".join, axis=1)
    cand_novel = cand_df.loc[~cand_74.isin(test_74)].copy()

    out_cols = ["Formula", "PROPERTY: Processing method", "VEC", "Density_g_cm3", "Pred_YS_MPa", "Uncertainty_Std", "Specific_YS", "Al", "Co", "Cr", "Fe", "Ni", "Mo", "Ti", "Cu"]
    return cand_novel[out_cols].sort_values("Specific_YS", ascending=False).reset_index(drop=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    master_df, all_74_els = load_and_merge_master(MASTER_PATH, NEW_XLSX_PATH)
    train_tgt, aux_df, test_df = prepare_datasets(master_df, all_74_els)

    sim_cols = ["DESC: VEC", "DESC: delta_r (%)", "DESC: dH_neg (kJ/mol)", "DESC: G_avg (GPa)", "DESC: Ev_avg (eV)"]
    scaler_sim = StandardScaler().fit(train_tgt[sim_cols])
    centroid_z = scaler_sim.transform(train_tgt[sim_cols]).mean(axis=0)
    aux_sim = np.exp(-np.sum((scaler_sim.transform(aux_df[sim_cols]) - centroid_z[None, :]) ** 2, axis=1) / 8.0)

    active_els = [el for el in all_74_els if (train_tgt[el] > 0).sum() > 0 or (test_df[el] > 0).sum() > 0]
    cand_non_el = [c for c in test_df.columns if c not in all_74_els + [TARGET_COL, GS_COL]]
    all_cand_cols = active_els + cand_non_el

    X_tgt_all = train_tgt.reindex(columns=all_cand_cols, fill_value=0.0).copy()
    y_tgt = train_tgt[TARGET_COL].values
    groups_tgt = train_tgt[all_74_els].round(2).astype(str).agg("_".join, axis=1).values

    X_aux_all = aux_df.reindex(columns=all_cand_cols, fill_value=0.0).copy()
    y_aux = aux_df[TARGET_COL].values
    groups_aux = aux_df[all_74_els].round(2).astype(str).agg("_".join, axis=1).values

    cat_all = [c for c in all_cand_cols if X_tgt_all[c].dtype == "object" or str(X_tgt_all[c].dtype) == "string"]
    X_sel = pd.concat([X_tgt_all, X_aux_all], ignore_index=True)
    for c in cat_all:
        X_sel[c] = X_sel[c].astype(str)

    selector = CatBoostRegressor(iterations=450, depth=5, learning_rate=0.04, random_seed=42, verbose=0)
    selector.fit(
        X_sel,
        np.concatenate([y_tgt, y_aux]),
        cat_features=cat_all,
        sample_weight=np.concatenate([np.full(len(X_tgt_all), 5.5), aux_sim]),
    )

    imp_series = pd.Series(selector.get_feature_importance(), index=all_cand_cols).sort_values(ascending=False)
    must_keep = ["Al", "Cr", "Co", "Ni", "Fe", TEMP_COL, "PROPERTY: Processing method", "PROPERTY: Type of test", "DESC: Is_AlCrCoNiFe_System"]
    feature_cols = list(dict.fromkeys(must_keep + list(imp_series.head(34).index)))[:36]

    X_tgt = train_tgt.reindex(columns=feature_cols, fill_value=0.0).copy()
    X_aux = aux_df.reindex(columns=feature_cols, fill_value=0.0).copy()
    X_test = test_df.reindex(columns=feature_cols, fill_value=0.0).copy()
    y_test = test_df[TARGET_COL].values

    cat_features = [c for c in feature_cols if X_tgt[c].dtype == "object" or str(X_tgt[c].dtype) == "string"]
    num_features = [c for c in feature_cols if c not in cat_features]

    X_tgt_cb, X_aux_cb, X_test_cb = X_tgt.copy(), X_aux.copy(), X_test.copy()
    for c in cat_features:
        X_tgt_cb[c] = X_tgt_cb[c].astype(str)
        X_aux_cb[c] = X_aux_cb[c].astype(str)
        X_test_cb[c] = X_test_cb[c].astype(str)

    gkf = GroupKFold(n_splits=5)
    target_folds = list(gkf.split(X_tgt, y_tgt, groups=groups_tgt))
    aux_folds = list(gkf.split(X_aux, y_aux, groups=groups_aux))

    prep_pandas = ColumnTransformer([
        ("num", "passthrough", num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])
    prep_pandas.set_output(transform="pandas")

    prep_et = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])
    prep_et.set_output(transform="pandas")

    model_names = ["xgb", "cat", "lgb", "et"]
    oof_preds = {}
    test_preds = {}
    full_models = {}

    for name in model_names:
        X_tr_ref = X_tgt_cb if name == "cat" else X_tgt
        X_ax_ref = X_aux_cb if name == "cat" else X_aux
        X_te_ref = X_test_cb if name == "cat" else X_test

        bp = tune_model(name, X_tr_ref, y_tgt, X_ax_ref, y_aux, aux_sim, target_folds, aux_folds, prep_pandas, prep_et, cat_features)

        oof = np.zeros(len(y_tgt))
        for (t_tr, t_va), (a_tr, _) in zip(target_folds, aux_folds):
            X_tr = pd.concat([X_tr_ref.iloc[t_tr], X_ax_ref.iloc[a_tr]], ignore_index=True)
            y_tr = np.concatenate([y_tgt[t_tr], y_aux[a_tr]])
            w_tr = np.concatenate([np.full(len(t_tr), bp["tgt_w"]), aux_sim[a_tr] ** bp["sim_g"]])
            m = build_model_pipeline(name, bp, prep_pandas, prep_et)
            fit_model(name, m, X_tr, y_tr, w_tr, cat_features)
            oof[t_va] = m.predict(X_tr_ref.iloc[t_va])
        oof_preds[name] = oof

        X_full = pd.concat([X_tr_ref, X_ax_ref], ignore_index=True)
        y_full = np.concatenate([y_tgt, y_aux])
        w_full = np.concatenate([np.full(len(X_tr_ref), bp["tgt_w"]), aux_sim ** bp["sim_g"]])
        full_m = build_model_pipeline(name, bp, prep_pandas, prep_et)
        fit_model(name, full_m, X_full, y_full, w_full, cat_features)
        full_models[name] = full_m
        test_preds[name] = full_m.predict(X_te_ref)

    oof_stack = np.column_stack([oof_preds[m] for m in model_names])
    w_meta = minimize(
        lambda w: root_mean_squared_error(y_tgt, oof_stack @ w),
        x0=np.full(len(model_names), 1.0 / len(model_names)),
        bounds=[(0, 1)] * len(model_names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ).x

    oof_ens = oof_stack @ w_meta
    test_ens = np.column_stack([test_preds[m] for m in model_names]) @ w_meta
    rt_test = test_df[TEMP_COL].fillna(25.0).values <= 30.0

    rows = []
    labels = {"xgb": "Hist-XGBoost", "cat": "CatBoost", "lgb": "LightGBM", "et": "ExtraTrees"}
    for name in model_names:
        rows.append({
            "Model": labels[name],
            "OOF_RMSE": round(root_mean_squared_error(y_tgt, oof_preds[name]), 2),
            "Test_R2": round(r2_score(y_test, test_preds[name]), 4),
            "Test_MAE": round(mean_absolute_error(y_test, test_preds[name]), 1),
            "Test_RMSE": round(root_mean_squared_error(y_test, test_preds[name]), 1),
            "RT_MAE": round(mean_absolute_error(y_test[rt_test], test_preds[name][rt_test]), 1),
        })
    rows.append({
        "Model": "Super-Ensemble",
        "OOF_RMSE": round(root_mean_squared_error(y_tgt, oof_ens), 2),
        "Test_R2": round(r2_score(y_test, test_ens), 4),
        "Test_MAE": round(mean_absolute_error(y_test, test_ens), 1),
        "Test_RMSE": round(root_mean_squared_error(y_test, test_ens), 1),
        "RT_MAE": round(mean_absolute_error(y_test[rt_test], test_ens[rt_test]), 1),
    })

    print(pd.DataFrame(rows).to_string(index=False))

    joblib.dump(
        {
            "models": full_models,
            "weights": w_meta,
            "feature_cols": feature_cols,
            "cat_features": cat_features,
        },
        os.path.join(OUTPUT_DIR, "AlCoCrNiFe_SuperEnsemble.joblib"),
    )

    screened_df = screen_virtual_alloys(full_models, w_meta, feature_cols, cat_features, all_74_els, test_df)
    screened_df.to_csv(os.path.join(OUTPUT_DIR, "Screened_AlCoCrNiFe_Candidates.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    max_val = max(y_test.max(), test_ens.max()) * 1.05
    ax.scatter(y_test[rt_test], test_ens[rt_test], color="seagreen", alpha=0.85, edgecolors="black", linewidth=0.5, label="Room Temp (<=30 C)")
    ax.scatter(y_test[~rt_test], test_ens[~rt_test], color="darkorange", marker="s", alpha=0.9, edgecolors="black", linewidth=0.5, label="High Temp (>30 C)")
    ax.plot([0, max_val], [0, max_val], "r--", lw=1.5, label="Ideal (y = x)")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel("Experimental Yield Strength (MPa)")
    ax.set_ylabel("Predicted Yield Strength (MPa)")
    ax.set_title(f"Super-Ensemble Parity (R2={r2_score(y_test, test_ens):.4f}, RMSE={root_mean_squared_error(y_test, test_ens):.1f} MPa)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "AlCoCrNiFe_Parity.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
