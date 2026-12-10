"""
postprocess_paris.py
Extracts Paris' Law (C, m), collapses multi-(D_L, f) sweeps onto universal
dimensionless Pi = D_L / (f * r_p^2), fits the Modified Paris' Law for
ASME B31.12 RUL assessments, and computes HEDE vs. HELP % contributions.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def extract_paris_curve(csv_path: str):
    df = pd.read_csv(csv_path)
    N = df["cycle"].values
    a = df["a_mm"].values
    dK = df["delta_K_MPa_sqrtm"].values
    Pi_med = float(np.median(df["Pi"].values))

    da_dN = np.gradient(a, N)
    valid = (da_dN > 1e-9) & (dK > 0)
    # Exclude initial notch incubation points (a - a0 < 0.04 mm) when active propagation exists
    active = valid & ((a - a[0]) >= 0.04) & (da_dN >= 0.05 * float(np.max(da_dN[valid])) if np.any(valid) else False)
    if np.sum(active) >= 3:
        valid = active
    if np.sum(valid) < 2:
        raise ValueError(
            f"Not enough active crack-growth points in {csv_path} to fit Paris' Law "
            f"(found {int(np.sum(valid))} points with da/dN > 1e-9)."
        )
    log_dK = np.log10(dK[valid])
    log_dadN = np.log10(da_dN[valid])

    m, log_C = np.polyfit(log_dK, log_dadN, 1)
    C = 10.0 ** log_C
    return {"dK": dK[valid], "da_dN": da_dN[valid], "C": float(C), "m": float(m), "Pi": Pi_med}


def sigmoid_paris(Pi, val_air, delta_sat, Pi_crit, k):
    return val_air + delta_sat * (Pi**k) / (Pi**k + Pi_crit**k)


def fit_modified_paris_law(sweep_results: list, C_air: float, m_air: float):
    Pis = np.array([r["Pi"] for r in sweep_results])
    log_Cs = np.array([np.log10(r["C"]) for r in sweep_results])
    ms = np.array([r["m"] for r in sweep_results])

    popt_C, _ = curve_fit(
        lambda Pi, dC, Pic, k: sigmoid_paris(Pi, np.log10(C_air), dC, Pic, k),
        Pis, log_Cs, p0=[1.5, 1.0, 1.0], bounds=([0.0, 1e-5, 0.2], [5.0, 1e5, 5.0])
    )
    popt_m, _ = curve_fit(
        lambda Pi, dm, Pic, k: sigmoid_paris(Pi, m_air, dm, Pic, k),
        Pis, ms, p0=[0.5, 1.0, 1.0], bounds=([-2.0, 1e-5, 0.2], [4.0, 1e5, 5.0])
    )
    pred_C = sigmoid_paris(Pis, np.log10(C_air), *popt_C)
    pred_m = sigmoid_paris(Pis, m_air, *popt_m)
    ss_tot_C = float(np.sum((log_Cs - np.mean(log_Cs)) ** 2))
    ss_tot_m = float(np.sum((ms - np.mean(ms)) ** 2))
    r2_C = 1.0 - float(np.sum((log_Cs - pred_C) ** 2)) / ss_tot_C if ss_tot_C > 0 else 1.0
    r2_m = 1.0 - float(np.sum((ms - pred_m) ** 2)) / ss_tot_m if ss_tot_m > 0 else 1.0

    return {
        "log10_C_air": float(np.log10(C_air)),
        "m_air": float(m_air),
        "C_sigmoid_params": popt_C.tolist(),
        "m_sigmoid_params": popt_m.tolist(),
        "r2_C": float(r2_C),
        "r2_m": float(r2_m),
    }


def decompose_hede_help(air_res: dict, ep_hede_res: dict, ep_hede_help_res: dict, dK_eval: float):
    rate_air = air_res["C"] * (dK_eval ** air_res["m"])
    rate_hede = ep_hede_res["C"] * (dK_eval ** ep_hede_res["m"])
    rate_total = ep_hede_help_res["C"] * (dK_eval ** ep_hede_help_res["m"])

    total_acc = max(rate_total - rate_air, 1e-12)
    hede_pct = 100.0 * (rate_hede - rate_air) / total_acc
    help_pct = 100.0 - hede_pct
    return {
        "dK_MPa_sqrtm": dK_eval,
        "accel_factor": float(rate_total / rate_air),
        "HEDE_percent": float(hede_pct),
        "HELP_percent": float(help_pct),
    }


def nist_air_baseline_dadN(dK_MPa_sqrtm: np.ndarray, R_ratio: float = 0.5) -> np.ndarray:
    """
    Reference ferritic API 5L pipeline steel in-air fatigue crack growth curve [mm/cycle]
    (Slifka et al. 2018 / ASME BPVC Sec. XI air baseline scaled for load ratio R).
    """
    f_R = ((2.88 - R_ratio) / (2.88 - 0.1)) ** (-1.0)
    return 1.03e-8 * f_R * (np.asarray(dK_MPa_sqrtm, dtype=float) ** 3.00)


def asme_b3112_upper_bound_dadN(dK_MPa_sqrtm: np.ndarray, R_ratio: float = 0.5) -> np.ndarray:
    """
    Reference ASME B31.12 / ASME BPVC Section VIII Div. 3 Case KD-10 ferritic steel
    gaseous H2 master fatigue crack growth curve [mm/cycle].
    """
    a1, m1 = 4.08e-11, 6.48
    a2, m2 = 3.50e-8, 3.00
    f_R = ((2.88 - R_ratio) / (2.88 - 0.1)) ** (-1.0)
    rate1 = a1 * f_R * (dK_MPa_sqrtm ** m1)
    rate2 = a2 * f_R * (dK_MPa_sqrtm ** m2)
    return np.minimum(rate1, rate2)
