"""
constitutive.py
Miehe (2010) 2D plane-strain spectral split, vectorized exact plane-strain J2
radial return with HELP yield softening, Oriani dislocation trapping (Kumnick-Johnson),
Langmuir-McLean HEDE degradation, and Carrara (2020) fatigue degradation.
"""
import numpy as np
from config import N_L_SITES, RT_J


def radial_return_j2_plane_strain(
    eps_tot_xx, eps_tot_yy, eps_tot_xy,
    ep_xx_old, ep_yy_old, ep_zz_old, ep_xy_old, eq_p_old,
    theta_b_cell, E, nu, sigma_y0, n_hard, xi_help
):
    """
    Exact vectorized 2D plane-strain J2 radial return mapping on DG0 cells
    with power-law isotropic hardening and HELP yield softening.
    """
    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    ee_xx = eps_tot_xx - ep_xx_old
    ee_yy = eps_tot_yy - ep_yy_old
    ee_zz = -ep_zz_old
    ee_xy = eps_tot_xy - ep_xy_old

    tr_ee = ee_xx + ee_yy + ee_zz
    s_xx = lmbda * tr_ee + 2.0 * mu * ee_xx
    s_yy = lmbda * tr_ee + 2.0 * mu * ee_yy
    s_zz = lmbda * tr_ee + 2.0 * mu * ee_zz
    s_xy = 2.0 * mu * ee_xy

    p_m = (s_xx + s_yy + s_zz) / 3.0
    dev_xx, dev_yy, dev_zz, dev_xy = s_xx - p_m, s_yy - p_m, s_zz - p_m, s_xy
    q_tr = np.sqrt(1.5 * (dev_xx**2 + dev_yy**2 + dev_zz**2 + 2.0 * dev_xy**2) + 1e-32)

    sy_scale = sigma_y0 * (1.0 - xi_help * theta_b_cell)
    sy_old = sy_scale * (1.0 + (E * eq_p_old) / sigma_y0) ** n_hard

    active = q_tr > sy_old
    d_gamma = np.zeros_like(q_tr)

    if np.any(active):
        dg = np.zeros(np.sum(active))
        q_a = q_tr[active]
        eq_a = eq_p_old[active]
        sc_a = sy_scale[active]
        for _ in range(8):
            base = 1.0 + (E * (eq_a + dg)) / sigma_y0
            sy = sc_a * (base ** n_hard)
            H_t = sc_a * n_hard * (E / sigma_y0) * (base ** (n_hard - 1.0))
            res = q_a - 3.0 * mu * dg - sy
            dg += res / (3.0 * mu + H_t)
            dg = np.maximum(dg, 0.0)
        d_gamma[active] = dg

    factor = np.where(active, 1.5 * d_gamma / q_tr, 0.0)
    ep_xx_new = ep_xx_old + factor * dev_xx
    ep_yy_new = ep_yy_old + factor * dev_yy
    ep_zz_new = ep_zz_old + factor * dev_zz
    ep_xy_new = ep_xy_old + factor * dev_xy
    eq_p_new = eq_p_old + d_gamma

    # Exact Clausius-Duhem incremental plastic dissipation: d_psi_p = sigma_y(eq_p, theta_b) * d_gamma
    sy_new = sy_scale * (1.0 + (E * eq_p_new) / sigma_y0) ** n_hard
    d_psi_p = sy_new * d_gamma

    return ep_xx_new, ep_yy_new, ep_zz_new, ep_xy_new, eq_p_new, d_psi_p


def cycle_phase_schedule(steps_per_cycle: int) -> np.ndarray:
    """
    Peak-focused cycle phase schedule phi in (0, 1] with exact peak at phi = 0.50.
    Concentrates ~75% of steps on the loading ramp (especially near u_max where crack
    growth occurs) and ~25% on elastic unloading, cutting peak staggered iterations
    2-3x while preserving exact physical cycle duration sum(dt_k) == 1/f.
    """
    n_tot = max(int(steps_per_cycle), 4)
    n_unload = max(n_tot // 4, 1)
    n_load = n_tot - n_unload
    s_load = np.linspace(1.0 / n_load, 1.0, n_load)
    phi_load = 0.5 * (1.0 - (1.0 - s_load) ** 1.45)
    phi_load[-1] = 0.5
    phi_unload = np.linspace(0.5, 1.0, n_unload + 1)[1:]
    phi_unload[-1] = 1.0
    return np.concatenate([phi_load, phi_unload])


def aitken_relax(d_prev, d_raw, r_prev, omega_prev, d_min):
    """Damped Aitken Delta^2 relaxation for AT2 phase-field staggered fixed point."""
    r_cur = d_raw - d_prev
    if r_prev is None:
        return d_raw.copy(), r_cur, 1.0
    dr = r_cur - r_prev
    denom = float(np.dot(dr, dr))
    if denom > 1e-24:
        omega = -omega_prev * float(np.dot(r_prev, dr)) / denom
        omega = float(np.clip(omega, 0.4, 3.0))
    else:
        omega = 1.0
    d_next = np.clip(d_prev + omega * r_cur, d_min, 1.0)
    return d_next, r_cur, omega


def get_ufl_constitutive():
    """Lazy import of UFL expressions so pure-NumPy unit tests run without FEniCSx."""
    import ufl

    def eps_2d(u):
        return ufl.sym(ufl.grad(u))

    def miehe_spectral_split_elastoplastic(u, ep_xx, ep_yy, ep_zz, ep_xy, lmbda, mu, d, kappa=1e-6):
        eps = eps_2d(u)
        ee_xx = eps[0, 0] - ep_xx
        ee_yy = eps[1, 1] - ep_yy
        ee_xy = eps[0, 1] - ep_xy
        ee_zz = -ep_zz

        def mac_pos(x): return 0.5 * (x + ufl.sqrt(x**2 + 1e-32))
        def mac_neg(x): return 0.5 * (x - ufl.sqrt(x**2 + 1e-32))

        ee_var = ufl.variable(ufl.as_tensor([[ee_xx, ee_xy], [ee_xy, ee_yy]]))
        tr_v = ee_var[0, 0] + ee_var[1, 1] + ee_zz
        tp_v, tn_v = mac_pos(tr_v), mac_neg(tr_v)
        em_v = 0.5 * (ee_var[0, 0] + ee_var[1, 1])
        er_v = ufl.sqrt((0.5 * (ee_var[0, 0] - ee_var[1, 1])) ** 2 + ee_var[0, 1] ** 2 + 1e-32)

        psi_pos = 0.5 * lmbda * tp_v**2 + mu * (mac_pos(em_v + er_v)**2 + mac_pos(em_v - er_v)**2 + mac_pos(ee_zz)**2)
        psi_neg = 0.5 * lmbda * tn_v**2 + mu * (mac_neg(em_v + er_v)**2 + mac_neg(em_v - er_v)**2 + mac_neg(ee_zz)**2)

        g_d = (1.0 - d) ** 2 + kappa
        sigma_2d = g_d * ufl.diff(psi_pos, ee_var) + ufl.diff(psi_neg, ee_var)
        sigma_zz = g_d * (lmbda * tp_v + 2.0 * mu * mac_pos(ee_zz)) + (lmbda * tn_v + 2.0 * mu * mac_neg(ee_zz))
        sigma_h = (sigma_2d[0, 0] + sigma_2d[1, 1] + sigma_zz) / 3.0
        return sigma_2d, sigma_h, psi_pos

    def theta_b_langmuir_mclean(c_norm, c_env_sites, dg_b):
        if c_env_sites <= 0.0:
            return 0.0
        theta_L = ufl.max_value(c_norm, 0.0) * (c_env_sites / N_L_SITES)
        return theta_L / (theta_L + np.exp(-dg_b / RT_J))

    def oriani_trapping_factor(eq_p, c_norm_prev, c_env_sites, W_B_trap):
        if c_env_sites <= 0.0:
            return 1.0
        K_T = np.exp(W_B_trap / RT_J)
        N_T = 10.0 ** (23.26 - 2.33 * ufl.exp(-5.5 * eq_p))
        theta_L = ufl.max_value(c_norm_prev, 0.0) * (c_env_sites / N_L_SITES)
        dcT_dcL = (N_T / N_L_SITES) * K_T / ((1.0 + K_T * theta_L) ** 2)
        return 1.0 + dcT_dcL

    def f_fatigue_carrara(alpha_bar, alpha_T, p_fat: float = 1.25):
        return ufl.conditional(
            ufl.le(alpha_bar, alpha_T),
            1.0,
            (2.0 * alpha_T / (alpha_bar + alpha_T)) ** p_fat,
        )

    return eps_2d, miehe_spectral_split_elastoplastic, theta_b_langmuir_mclean, oriani_trapping_factor, f_fatigue_carrara
