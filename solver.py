"""
solver.py (v2)
Unified FEniCSx staggered operator-split solver supporting:
  - Stage 1:  mode == 'elastic_hede'
  - Stage 2a: mode == 'ep_hede'      (J2 plasticity + Oriani trapping, xi_help = 0)
  - Stage 2b: mode == 'ep_hede_help' (J2 plasticity + Oriani trapping + HELP)

Key v2 upgrades:
  1. Exact nodal reaction force P(t)/B [N/mm] assembled from the mechanical
     equilibrium residual on the top pin (C(T)) or top edge (SENT) DOFs,
     giving exact ASTM E647 Delta K even under plasticity & crack growth.
  2. ParaView-ready XDMF + HDF5 (.xdmf + .h5) output exporting u, d, c_norm,
     sigma_h, and projected eq_p (P1) for smooth contour visualization.
"""
import csv
import inspect
import os
import time
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import fem, io
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem, assemble_vector
try:
    from dolfinx.nls.petsc import NewtonSolver
except ImportError:
    NewtonSolver = None

_LINEAR_HAS_PREFIX = "petsc_options_prefix" in inspect.signature(LinearProblem.__init__).parameters
_NONLINEAR_HAS_PREFIX = "petsc_options_prefix" in inspect.signature(NonlinearProblem.__init__).parameters
_SOLVER_COUNTER = 0


def _make_linear_problem(a, L, *, bcs=None, u=None, prefix="lin_"):
    """Compatible with both dolfinx <= 0.9 and dolfinx >= 0.10 (uses fast MUMPS LU)."""
    kwargs = {
        "bcs": bcs or [],
        "u": u,
        "petsc_options": {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    }
    if _LINEAR_HAS_PREFIX:
        kwargs["petsc_options_prefix"] = prefix
    return LinearProblem(a, L, **kwargs)

from config import SteelConfig, VH_OVER_RT, N_L_SITES, RT_J, sieverts_c_env_sites
from constitutive import (
    radial_return_j2_plane_strain,
    get_ufl_constitutive,
    cycle_phase_schedule,
    aitken_relax,
)
from mesh_ct_sent import delta_K_sent, delta_K_astm_ct


def _compute_reaction_y(res_form, V_u, top_uy_dofs):
    """
    Assemble the internal mechanical force vector F_int = int(sigma : eps(v)) dx
    and sum over owned top-boundary u_y DOFs to obtain exact reaction force P/B [N/mm].
    """
    res_vec = assemble_vector(res_form)
    res_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    n_owned = V_u.dofmap.index_map.size_local * V_u.dofmap.index_map_bs
    owned_dofs = top_uy_dofs[top_uy_dofs < n_owned]
    local_force = float(np.sum(res_vec.array[owned_dofs]))
    res_vec.destroy()
    return float(MPI.COMM_WORLD.allreduce(local_force, op=MPI.SUM))


def _write_csv(csv_out: str, rows: list):
    """Atomically write cycle log CSV so completed cycles survive Colab disconnects."""
    tmp_csv = f"{csv_out}.tmp"
    with open(tmp_csv, "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "cycle", "a_mm", "delta_P_per_B_N_mm", "delta_K_MPa_sqrtm",
            "Pi", "c_max_norm", "eq_p_max"
        ])
        writer.writerows(rows)
    os.replace(tmp_csv, csv_out)


def _default_checkpoint_path(csv_out: str, comm) -> str:
    stem, _ = os.path.splitext(csv_out or "run_log.csv")
    suffix = f"_r{comm.rank}" if comm.size > 1 else ""
    return f"{stem}_checkpoint{suffix}.npz"


def _save_checkpoint(
    ckpt_path: str, step: int, P_min_cyc: float, P_max_cyc: float, rows: list,
    u, d_old, c_old, ep_xx_old, ep_yy_old, ep_zz_old, ep_xy_old,
    eq_p_old, psi_p_old, H_field, alpha_bar, alpha_old, phys_sig=None,
    u_max_cur: float = 0.0, P_target_ct: float = -1.0,
):
    """Atomically save full solver state after each step for seamless resume."""
    tmp_path = ckpt_path[:-4] + ".tmp.npz" if ckpt_path.endswith(".npz") else ckpt_path + ".tmp.npz"
    rows_arr = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 7), dtype=np.float64)
    np.savez(
        tmp_path,
        step=np.int64(step),
        P_min_cyc=np.float64(P_min_cyc),
        P_max_cyc=np.float64(P_max_cyc),
        u_max_cur=np.float64(u_max_cur),
        P_target_ct=np.float64(P_target_ct),
        rows=rows_arr,
        phys_sig=np.asarray(phys_sig if phys_sig is not None else [], dtype=np.float64),
        u=u.x.array,
        d_old=d_old.x.array,
        c_old=c_old.x.array,
        ep_xx_old=ep_xx_old.x.array,
        ep_yy_old=ep_yy_old.x.array,
        ep_zz_old=ep_zz_old.x.array,
        ep_xy_old=ep_xy_old.x.array,
        eq_p_old=eq_p_old.x.array,
        psi_p_old=psi_p_old.x.array,
        H_field=H_field.x.array,
        alpha_bar=alpha_bar.x.array,
        alpha_old=alpha_old.x.array,
    )
    os.replace(tmp_path, ckpt_path)


def run_h2_fatigue(
    domain,
    cfg: SteelConfig,
    specimen: str = "SENT",      # "SENT" or "CT"
    p_H2_MPa: float = 5.5,
    freq_Hz: float = 1.0,
    u_max: float = 0.018,
    R_ratio: float = 0.5,
    n_cycles: int = 20,
    steps_per_cycle: int = 16,
    W: float = None,
    H: float = None,
    a0: float = None,
    csv_out: str = "run_log.csv",
    xdmf_out: str = None,        # e.g. "outputs/fig2_X52.xdmf" (auto-creates paired .h5)
    save_every_cycles: int = 1,
    resume: bool = True,         # Auto-load last saved step checkpoint & continue
    checkpoint_path: str = None,
    alpha_T_val: float = None,   # Optional Carrara fatigue threshold [N/mm^2] (default Gc0 / (12*ell))
    max_stag_it: int = 80,       # Full staggered convergence at peak load (prevents high-dK throttling)
    diff_time_scale: float = 1.0,  # Exact 1:1 physical diffusion timescale (matches logged Pi = D_L / (f*r_p^2))
    c_init: float = 0.0,         # Initial normalized H (0.0 = in-situ gaseous H2 per NIST autoclave C(T))
    crack_bc_d: float = 0.5,     # Immersed active crack-surface threshold for gaseous H2 ingress
):
    eps_2d, miehe_split, theta_b_lm, oriani_trap, f_fat = get_ufl_constitutive()

    V_u = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    V_s = fem.functionspace(domain, ("Lagrange", 1))
    V_dg = fem.functionspace(domain, ("DG", 0))

    t_start = time.perf_counter()
    n_cells = domain.topology.index_map(domain.topology.dim).size_global
    n_verts = domain.topology.index_map(0).size_global
    total_steps = n_cycles * steps_per_cycle
    if domain.comm.rank == 0:
        print(
            f"Starting {cfg.name} ({cfg.mode}) | {specimen.upper()} | "
            f"{n_cells:,} cells, {n_verts:,} vertices | {n_cycles} cycles ({total_steps} steps)",
            flush=True,
        )
        print("Compiling FEniCSx forms & setting up solvers (first run takes ~15-30s)...", flush=True)

    mu_val = cfg.E / (2.0 * (1.0 + cfg.nu))
    lmbda_val = cfg.E * cfg.nu / ((1.0 + cfg.nu) * (1.0 - 2.0 * cfg.nu))
    c_env_sites = sieverts_c_env_sites(p_H2_MPa)

    mu = fem.Constant(domain, PETSc.ScalarType(mu_val))
    lmbda = fem.Constant(domain, PETSc.ScalarType(lmbda_val))
    Gc0_c = fem.Constant(domain, PETSc.ScalarType(cfg.Gc0))
    ell_c = fem.Constant(domain, PETSc.ScalarType(cfg.ell))
    D_c = fem.Constant(domain, PETSc.ScalarType(cfg.D_L))
    vh_rt_c = fem.Constant(domain, PETSc.ScalarType(VH_OVER_RT))
    alpha_T_num = alpha_T_val if alpha_T_val is not None else (cfg.Gc0 / (12.0 * cfg.ell))
    alpha_T = fem.Constant(domain, PETSc.ScalarType(alpha_T_num))

    phase_sched = cycle_phase_schedule(steps_per_cycle)
    dphi_sched = np.diff(np.concatenate([[0.0], phase_sched]))
    peak_substep = int(np.argmin(np.abs(phase_sched - 0.5))) + 1  # 1-based substep at phi == 0.50
    dt_val = 1.0 / (freq_Hz * steps_per_cycle)
    dt_diff = fem.Constant(domain, PETSc.ScalarType(diff_time_scale * dphi_sched[0] / freq_Hz))
    u_top = fem.Constant(domain, PETSc.ScalarType(0.0))
    u_bot = fem.Constant(domain, PETSc.ScalarType(0.0))

    u = fem.Function(V_u, name="u_displacement")
    d = fem.Function(V_s, name="d_phase_field")
    d_old = fem.Function(V_s)
    c_norm = fem.Function(V_s, name="c_L_normalized")
    c_old = fem.Function(V_s)
    # In-situ gaseous H2 (default c_init = 0.0, matching NIST autoclave C(T)): H2 enters via notch & crack front
    c_bc_val = 1.0 if p_H2_MPa > 0.0 else 0.0
    c_init_val = float(c_init) if (c_init is not None and p_H2_MPa > 0.0) else 0.0
    c_norm.x.array[:] = c_init_val
    c_old.x.array[:] = c_init_val
    sigma_h_fn = fem.Function(V_s, name="sigma_h_MPa")
    eq_p_p1 = fem.Function(V_s, name="eq_plastic_strain")

    ep_xx, ep_yy, ep_zz, ep_xy = (fem.Function(V_dg) for _ in range(4))
    ep_xx_old, ep_yy_old, ep_zz_old, ep_xy_old = (fem.Function(V_dg) for _ in range(4))
    eq_p, eq_p_old = fem.Function(V_dg, name="eq_p_dg0"), fem.Function(V_dg)
    psi_p, psi_p_old = fem.Function(V_dg), fem.Function(V_dg)
    H_field, H_old = fem.Function(V_dg, name="H_history"), fem.Function(V_dg)
    alpha_bar, alpha_old = fem.Function(V_dg, name="alpha_bar"), fem.Function(V_dg)

    # Auto-detect geometry dimensions from mesh when not explicitly supplied
    g_coords = domain.geometry.x
    x_min_g = float(domain.comm.allreduce(float(np.min(g_coords[:, 0])), op=MPI.MIN))
    x_max_g = float(domain.comm.allreduce(float(np.max(g_coords[:, 0])), op=MPI.MAX))
    y_min_g = float(domain.comm.allreduce(float(np.min(g_coords[:, 1])), op=MPI.MIN))
    y_max_g = float(domain.comm.allreduce(float(np.max(g_coords[:, 1])), op=MPI.MAX))
    if specimen.upper() == "SENT":
        W = float(W) if W is not None else (x_max_g - x_min_g)
        H = float(H) if H is not None else (y_max_g - y_min_g)
        a0 = float(a0) if a0 is not None else 0.05 * W
    else:
        W = float(W) if W is not None else 25.4
        H = float(H) if H is not None else 1.2 * W
        a0 = float(a0) if a0 is not None else 0.25 * W

    # Boundary conditions & exact top-boundary u_y DOFs for reaction force P/B
    if specimen.upper() == "SENT":
        def bot_edge(x): return np.isclose(x[1], -H / 2, atol=1e-4)
        def top_edge(x): return np.isclose(x[1], H / 2, atol=1e-4)
        def pin_pt(x): return np.isclose(x[1], -H / 2, atol=1e-4) & np.isclose(x[0], 0.0, atol=1e-4)
        def exposed(x):
            on_left = np.isclose(x[0], 0.0, atol=1e-4)
            notch_h = 0.5 * a0
            on_vnotch = (
                (x[0] >= -1e-4) & (x[0] <= a0 + 1e-4)
                & np.isclose(np.abs(x[1]), notch_h * np.maximum(1.0 - x[0] / max(a0, 1e-9), 0.0), atol=5e-3)
            )
            return on_left | on_vnotch

        bot_uy_dofs = fem.locate_dofs_geometrical((V_u.sub(1), V_u.sub(1).collapse()[0]), bot_edge)[0]
        pin_ux_dofs = fem.locate_dofs_geometrical((V_u.sub(0), V_u.sub(0).collapse()[0]), pin_pt)[0]
        top_uy_dofs = fem.locate_dofs_geometrical((V_u.sub(1), V_u.sub(1).collapse()[0]), top_edge)[0]

        bcs_u = [
            fem.dirichletbc(PETSc.ScalarType(0.0), bot_uy_dofs, V_u.sub(1)),
            fem.dirichletbc(PETSc.ScalarType(0.0), pin_ux_dofs, V_u.sub(0)),
            fem.dirichletbc(u_top, top_uy_dofs, V_u.sub(1)),
        ]
    elif specimen.upper() == "CT":
        r_pin = 0.125 * W
        y_pin = 0.275 * W
        notch_h = 0.012 * W
        v_len = min(2.0 * notch_h, 0.4 * a0)
        def top_pin(x): return np.isclose(x[0]**2 + (x[1] - y_pin)**2, r_pin**2, atol=0.06 * r_pin)
        def bot_pin(x): return np.isclose(x[0]**2 + (x[1] + y_pin)**2, r_pin**2, atol=0.06 * r_pin)
        def exposed(x):
            on_front = np.isclose(x[0], -0.25 * W, atol=1e-3)
            on_slot = (
                (x[0] >= -0.25 * W - 1e-3) & (x[0] <= a0 - v_len + 1e-3)
                & np.isclose(np.abs(x[1]), notch_h, atol=5e-3)
            )
            on_vtip = (
                (x[0] >= a0 - v_len - 1e-3) & (x[0] <= a0 + 1e-3)
                & np.isclose(np.abs(x[1]), notch_h * np.maximum((a0 - x[0]) / max(v_len, 1e-9), 0.0), atol=5e-3)
            )
            return on_front | on_slot | on_vtip

        top_ux_dofs = fem.locate_dofs_geometrical((V_u.sub(0), V_u.sub(0).collapse()[0]), top_pin)[0]
        bot_ux_dofs = fem.locate_dofs_geometrical((V_u.sub(0), V_u.sub(0).collapse()[0]), bot_pin)[0]
        top_uy_dofs = fem.locate_dofs_geometrical((V_u.sub(1), V_u.sub(1).collapse()[0]), top_pin)[0]
        bot_uy_dofs = fem.locate_dofs_geometrical((V_u.sub(1), V_u.sub(1).collapse()[0]), bot_pin)[0]

        bcs_u = [
            fem.dirichletbc(PETSc.ScalarType(0.0), top_ux_dofs, V_u.sub(0)),
            fem.dirichletbc(PETSc.ScalarType(0.0), bot_ux_dofs, V_u.sub(0)),
            fem.dirichletbc(u_top, top_uy_dofs, V_u.sub(1)),
            fem.dirichletbc(u_bot, bot_uy_dofs, V_u.sub(1)),
        ]
    else:
        raise ValueError("specimen must be 'SENT' or 'CT'")

    bcs_c = [fem.dirichletbc(PETSc.ScalarType(c_bc_val), fem.locate_dofs_geometrical(V_s, exposed), V_s)]
    if p_H2_MPa > 0.0:
        exp_dofs = fem.locate_dofs_geometrical(V_s, exposed)
        c_norm.x.array[exp_dofs] = c_bc_val
        c_old.x.array[exp_dofs] = c_bc_val

    # Elastic loading-pin collar mask on C(T) so rigid-pin Dirichlet BCs never nucleate spurious damage
    if specimen.upper() == "CT":
        dg_xy = V_dg.tabulate_dof_coordinates()
        r_collar_sq = (1.6 * r_pin) ** 2
        pin_collar_mask = (
            (dg_xy[:, 0] ** 2 + (dg_xy[:, 1] - y_pin) ** 2 <= r_collar_sq)
            | (dg_xy[:, 0] ** 2 + (dg_xy[:, 1] + y_pin) ** 2 <= r_collar_sq)
        )
    else:
        pin_collar_mask = np.zeros(len(H_field.x.array), dtype=bool)
    has_pin_collar = bool(np.any(pin_collar_mask))

    # Analytical plane-strain von Mises elastic yield energy density [N/mm^2] (zero magic constants)
    alpha_yield_end = (cfg.sigma_y0 ** 2) / (2.0 * cfg.E * (1.0 - cfg.nu + cfg.nu ** 2))

    # 1. Mechanical Equilibrium (dolfinx <= 0.9 NewtonSolver and >= 0.10 SNES NonlinearProblem)
    global _SOLVER_COUNTER
    _SOLVER_COUNTER += 1
    pfx = f"h2pf_{_SOLVER_COUNTER}_"

    v_u = ufl.TestFunction(V_u)
    sigma_2d, sigma_h_expr, psi_pos_expr = miehe_split(u, ep_xx, ep_yy, ep_zz, ep_xy, lmbda, mu, d)
    F_u = ufl.inner(sigma_2d, eps_2d(v_u)) * ufl.dx
    res_u_form = fem.form(F_u)
    if _NONLINEAR_HAS_PREFIX:
        mech_prob = NonlinearProblem(
            F_u, u, bcs=bcs_u, J=ufl.derivative(F_u, u),
            petsc_options_prefix=f"{pfx}mech_",
            petsc_options={
                "snes_type": "newtonls",
                "snes_rtol": 1e-6,
                "snes_atol": 1e-8,
                "snes_max_it": 15,
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            },
        )
        def solve_mech():
            mech_prob.solve()
    else:
        mech_prob = NonlinearProblem(F_u, u, bcs=bcs_u, J=ufl.derivative(F_u, u))
        mech_solver = NewtonSolver(MPI.COMM_WORLD, mech_prob)
        mech_solver.rtol, mech_solver.atol, mech_solver.max_it = 1e-6, 1e-8, 15
        def solve_mech():
            mech_solver.solve(u)

    # 2. Regularized P1 Projections (eliminates DG0->P1 Gibbs ringing & stabilizes grad(sigma_h))
    sh_tr, sh_te = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    h_reg_sh = fem.Constant(domain, PETSc.ScalarType(0.75 * cfg.ell))
    h_reg_ep = fem.Constant(domain, PETSc.ScalarType(0.35 * cfg.ell))
    proj_sh = _make_linear_problem(
        (ufl.inner(sh_tr, sh_te) + (h_reg_sh**2) * ufl.inner(ufl.grad(sh_tr), ufl.grad(sh_te))) * ufl.dx,
        ufl.inner(sigma_h_expr, sh_te) * ufl.dx,
        u=sigma_h_fn, prefix=f"{pfx}sh_"
    )
    proj_eqp = _make_linear_problem(
        (ufl.inner(sh_tr, sh_te) + (h_reg_ep**2) * ufl.inner(ufl.grad(sh_tr), ufl.grad(sh_te))) * ufl.dx,
        ufl.inner(eq_p, sh_te) * ufl.dx,
        u=eq_p_p1, prefix=f"{pfx}eqp_"
    )

    # 3. Stress-Assisted Diffusion + Oriani Trapping + Peclet Stabilization + Moving Crack-Face BC
    if p_H2_MPa > 0.0:
        c_tr, q = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
        c_bc_const = fem.Constant(domain, PETSc.ScalarType(c_bc_val))
        trap_cap = oriani_trap(eq_p, c_norm, c_env_sites, cfg.W_B_trap) if cfg.mode != "elastic_hede" else 1.0
        eta_crack = fem.Constant(domain, PETSc.ScalarType(1e4 * cfg.D_L / (cfg.ell**2)))
        crack_mask = ufl.conditional(ufl.ge(d, crack_bc_d), 1.0, 0.0)

        v_drift = -D_c * vh_rt_c * ufl.grad(sigma_h_fn)
        h_cell = ufl.CellDiameter(domain)
        v_mag = ufl.sqrt(ufl.inner(v_drift, v_drift) + 1e-30)
        D_stab = 0.5 * ufl.max_value(v_mag * h_cell - 2.0 * D_c, 0.0)

        a_c = (
            trap_cap * (c_tr / dt_diff) * q * ufl.dx
            + (D_c + D_stab) * ufl.inner(ufl.grad(c_tr), ufl.grad(q)) * ufl.dx
            - D_c * vh_rt_c * c_tr * ufl.inner(ufl.grad(sigma_h_fn), ufl.grad(q)) * ufl.dx
            + eta_crack * crack_mask * c_tr * q * ufl.dx
        )
        L_c = trap_cap * (c_old / dt_diff) * q * ufl.dx + eta_crack * crack_mask * c_bc_const * q * ufl.dx
        diff_prob = _make_linear_problem(a_c, L_c, bcs=bcs_c, u=c_norm, prefix=f"{pfx}diff_")
    else:
        diff_prob = None

    # 4. Phase-Field Evolution (HEDE-coupled Carrara fatigue threshold: alpha_T_eff = alpha_T * (1 - chi * theta_b))
    d_tr, w = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    theta_b = theta_b_lm(c_norm, c_env_sites, cfg.dg_b)
    hede_factor = 1.0 - cfg.chi_hede * theta_b
    alpha_T_eff = alpha_T * hede_factor
    Gc_eff = f_fat(alpha_bar, alpha_T_eff) * Gc0_c * hede_factor
    a_d = (
        Gc_eff * (d_tr / ell_c * w + ell_c * ufl.inner(ufl.grad(d_tr), ufl.grad(w))) * ufl.dx
        + 2.0 * d_tr * H_field * w * ufl.dx
    )
    L_d = 2.0 * H_field * w * ufl.dx
    pf_prob = _make_linear_problem(a_d, L_d, u=d, prefix=f"{pfx}pf_")

    # DG0 helpers (dolfinx 0.8 & 0.9/0.10 compatible)
    pts_dg = (
        V_dg.element.interpolation_points()
        if callable(V_dg.element.interpolation_points)
        else V_dg.element.interpolation_points
    )
    eps_u = eps_2d(u)
    exx_expr = fem.Expression(eps_u[0, 0], pts_dg)
    eyy_expr = fem.Expression(eps_u[1, 1], pts_dg)
    exy_expr = fem.Expression(eps_u[0, 1], pts_dg)
    psi_e_expr = fem.Expression(psi_pos_expr, pts_dg)
    c_cell_expr = fem.Expression(c_norm, pts_dg)
    alpha_expr = fem.Expression(((1.0 - d) ** 2 + 1e-6) * (psi_pos_expr + cfg.beta_p * psi_p), pts_dg)

    tmp_exx, tmp_eyy, tmp_exy = (fem.Function(V_dg) for _ in range(3))
    tmp_psi_e, tmp_c, tmp_alpha = (fem.Function(V_dg) for _ in range(3))

    crack_len_form = fem.form(0.5 * (d**2 / ell_c + ell_c * ufl.inner(ufl.grad(d), ufl.grad(d))) * ufl.dx)

    # Checkpoint / auto-resume handling (mirrors legacy read_state / output_state workflow)
    ckpt_path = checkpoint_path or _default_checkpoint_path(csv_out, domain.comm)
    if os.path.dirname(ckpt_path):
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    if xdmf_out and os.path.dirname(xdmf_out):
        os.makedirs(os.path.dirname(xdmf_out), exist_ok=True)
    if csv_out and os.path.dirname(csv_out):
        os.makedirs(os.path.dirname(csv_out), exist_ok=True)

    start_step = 0
    rows = []
    P_min_cyc = np.inf
    P_max_cyc = -np.inf
    u_max_cur = float(u_max)
    P_target_ct = -1.0

    phys_sig = np.array([
        float(u_max), float(alpha_T_num), float(p_H2_MPa), float(freq_Hz),
        float(cfg.sigma_y0), float(cfg.Gc0), float(cfg.xi_help), float(cfg.beta_p),
        float(cfg.dg_b), float(cfg.W_B_trap), float(cfg.D_L), float(c_init_val),
        float(crack_bc_d), float(diff_time_scale), float(max_stag_it), 10.0
    ], dtype=np.float64)
    a_stop = 0.48 * W if specimen.upper() == "CT" else 0.50 * W

    if resume and os.path.exists(ckpt_path):
        with np.load(ckpt_path) as ckpt:
            shapes_ok = (
                ckpt["u"].shape == u.x.array.shape
                and ckpt["d_old"].shape == d_old.x.array.shape
                and ckpt["H_field"].shape == H_field.x.array.shape
            )
            params_ok = (
                "phys_sig" in ckpt.files
                and ckpt["phys_sig"].shape == phys_sig.shape
                and np.allclose(ckpt["phys_sig"], phys_sig, rtol=1e-6, atol=1e-9)
            )
            if shapes_ok and params_ok:
                start_step = int(ckpt["step"])
                P_min_cyc = float(ckpt["P_min_cyc"])
                P_max_cyc = float(ckpt["P_max_cyc"])
                if "u_max_cur" in ckpt.files:
                    u_max_cur = float(ckpt["u_max_cur"])
                if "P_target_ct" in ckpt.files:
                    P_target_ct = float(ckpt["P_target_ct"])
                rows = [[int(r[0]), *r[1:]] for r in ckpt["rows"].tolist()]

                u.x.array[:] = ckpt["u"]
                d.x.array[:] = ckpt["d_old"]
                d_old.x.array[:] = ckpt["d_old"]
                c_norm.x.array[:] = ckpt["c_old"]
                c_old.x.array[:] = ckpt["c_old"]
                ep_xx.x.array[:] = ckpt["ep_xx_old"]
                ep_xx_old.x.array[:] = ckpt["ep_xx_old"]
                ep_yy.x.array[:] = ckpt["ep_yy_old"]
                ep_yy_old.x.array[:] = ckpt["ep_yy_old"]
                ep_zz.x.array[:] = ckpt["ep_zz_old"]
                ep_zz_old.x.array[:] = ckpt["ep_zz_old"]
                ep_xy.x.array[:] = ckpt["ep_xy_old"]
                ep_xy_old.x.array[:] = ckpt["ep_xy_old"]
                eq_p.x.array[:] = ckpt["eq_p_old"]
                eq_p_old.x.array[:] = ckpt["eq_p_old"]
                psi_p.x.array[:] = ckpt["psi_p_old"]
                psi_p_old.x.array[:] = ckpt["psi_p_old"]
                H_field.x.array[:] = ckpt["H_field"]
                H_old.x.array[:] = ckpt["H_field"]
                alpha_bar.x.array[:] = ckpt["alpha_bar"]
                alpha_old.x.array[:] = ckpt["alpha_old"]
                for fn in (u, d, d_old, c_norm, c_old, ep_xx, ep_yy, ep_zz, ep_xy, eq_p, psi_p, H_field, H_old, alpha_bar, alpha_old):
                    fn.x.scatter_forward()

                if start_step >= total_steps:
                    if domain.comm.rank == 0:
                        print(
                            f"Checkpoint already completed ({start_step}/{total_steps} steps) at {ckpt_path}. "
                            "Pass resume=False to rerun from scratch.",
                            flush=True,
                        )
                    return rows
                if domain.comm.rank == 0:
                    print(
                        f"Resuming from checkpoint step {start_step}/{total_steps} ({ckpt_path})...",
                        flush=True,
                    )
            elif domain.comm.rank == 0:
                print(
                    f"Checkpoint mesh/parameter mismatch ({ckpt_path}) — starting fresh from step 1.",
                    flush=True,
                )

    # ParaView XDMF + HDF5 (.xdmf + .h5) writer (preserve earlier frames if resuming)
    active_xdmf_out = xdmf_out
    if xdmf_out and start_step > 0 and os.path.exists(xdmf_out):
        stem, ext = os.path.splitext(xdmf_out)
        active_xdmf_out = f"{stem}_resume_step{start_step}{ext}"
        if domain.comm.rank == 0:
            print(f"Preserving existing XDMF; resumed frames will be saved to {active_xdmf_out}", flush=True)
    xdmf = io.XDMFFile(domain.comm, active_xdmf_out, "w") if active_xdmf_out else None
    if xdmf:
        xdmf.write_mesh(domain)

    if domain.comm.rank == 0:
        print(f"Setup ready in {time.perf_counter() - t_start:.1f}s. Running time steps...", flush=True)

    for step in range(start_step + 1, total_steps + 1):
        cyc_idx = (step - 1) // steps_per_cycle
        sub_idx = (step - 1) % steps_per_cycle
        phi_cur = float(phase_sched[sub_idx])
        dt_step = float(dphi_sched[sub_idx]) / freq_Hz
        dt_diff.value = PETSc.ScalarType(diff_time_scale * dt_step)
        t_new = (cyc_idx + phi_cur) / freq_Hz

        u_mean = 0.5 * u_max_cur * (1.0 + R_ratio)
        u_half = 0.5 * u_max_cur * (1.0 - R_ratio)
        u_app = u_mean - u_half * np.cos(2.0 * np.pi * phi_cur)
        if specimen.upper() == "CT":
            u_top.value = PETSc.ScalarType(0.5 * u_app)
            u_bot.value = PETSc.ScalarType(-0.5 * u_app)
        else:
            u_top.value = PETSc.ScalarType(u_app)

        stag_it = 0
        r_prev_aitken = None
        omega_aitken = 1.0
        for stag_it in range(1, max_stag_it + 1):
            d_prev = d.x.array.copy()
            solve_mech()

            if cfg.mode != "elastic_hede":
                tmp_exx.interpolate(exx_expr)
                tmp_eyy.interpolate(eyy_expr)
                tmp_exy.interpolate(exy_expr)
                tmp_c.interpolate(c_cell_expr)

                theta_L_cell = np.maximum(tmp_c.x.array, 0.0) * (c_env_sites / N_L_SITES)
                theta_b_cell = (
                    theta_L_cell / (theta_L_cell + np.exp(-cfg.dg_b / RT_J))
                    if c_env_sites > 0.0 else np.zeros_like(theta_L_cell)
                )
                nx, ny, nz, nxy, neq, d_wp = radial_return_j2_plane_strain(
                    tmp_exx.x.array, tmp_eyy.x.array, tmp_exy.x.array,
                    ep_xx_old.x.array, ep_yy_old.x.array, ep_zz_old.x.array,
                    ep_xy_old.x.array, eq_p_old.x.array,
                    theta_b_cell, cfg.E, cfg.nu, cfg.sigma_y0, cfg.n_hard, cfg.xi_help
                )
                ep_xx.x.array[:], ep_yy.x.array[:] = nx, ny
                ep_zz.x.array[:], ep_xy.x.array[:] = nz, nxy
                eq_p.x.array[:] = neq
                psi_p.x.array[:] = psi_p_old.x.array + d_wp

            tmp_psi_e.interpolate(psi_e_expr)
            drive = tmp_psi_e.x.array + (cfg.beta_p * psi_p.x.array if cfg.mode != "elastic_hede" else 0.0)
            if has_pin_collar:
                drive = np.where(pin_collar_mask, 0.0, drive)
            H_field.x.array[:] = np.maximum(H_old.x.array, drive)

            if diff_prob is not None:
                proj_sh.solve()
                diff_prob.solve()

            pf_prob.solve()
            d_raw = np.clip(d.x.array, d_old.x.array, 1.0)
            rel_res = np.linalg.norm(d_raw - d_prev) / (np.linalg.norm(d_raw) + 1e-12)
            if rel_res < 5e-4:
                d.x.array[:] = d_raw
                break
            d_next, r_prev_aitken, omega_aitken = aitken_relax(
                d_prev, d_raw, r_prev_aitken, omega_aitken, d_old.x.array
            )
            d.x.array[:] = d_next

        # Exact reaction force P/B [N/mm] on top pin/edge for ASTM Delta K
        P_cur = _compute_reaction_y(res_u_form, V_u, top_uy_dofs)
        P_min_cyc = min(P_min_cyc, P_cur)
        P_max_cyc = max(P_max_cyc, P_cur)

        # Commit fatigue history on loading increments above the plane-strain yield energy density
        tmp_alpha.interpolate(alpha_expr)
        d_alpha = np.maximum(tmp_alpha.x.array - alpha_old.x.array, 0.0)
        if has_pin_collar:
            d_alpha = np.where(pin_collar_mask, 0.0, d_alpha)
        alpha_bar.x.array[:] += np.where(tmp_alpha.x.array > alpha_yield_end, d_alpha, 0.0)
        alpha_old.x.array[:] = tmp_alpha.x.array

        # Commit converged step state (H_old committed strictly after staggered convergence)
        H_old.x.array[:] = H_field.x.array
        d_old.x.array[:] = d.x.array
        c_old.x.array[:] = c_norm.x.array
        ep_xx_old.x.array[:], ep_yy_old.x.array[:] = ep_xx.x.array, ep_yy.x.array
        ep_zz_old.x.array[:], ep_xy_old.x.array[:] = ep_zz.x.array, ep_xy.x.array
        eq_p_old.x.array[:], psi_p_old.x.array[:] = eq_p.x.array, psi_p.x.array

        if domain.comm.rank == 0:
            cyc_cur = (step - 1) // steps_per_cycle + 1
            print(
                f"  Step {step:3d}/{total_steps} (Cyc {cyc_cur}) | "
                f"u={u_app:.4f} mm | stag_it={stag_it:2d} | "
                f"d_max={float(np.max(d.x.array)):.4f} | "
                f"elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

        # Save ParaView/contour snapshots at PEAK tensile load (u = u_max, phi = 0.50)
        cyc_cur = (step - 1) // steps_per_cycle + 1
        sub_1based = ((step - 1) % steps_per_cycle) + 1
        if xdmf and (sub_1based == peak_substep) and (cyc_cur % save_every_cycles == 0):
            proj_sh.solve()
            proj_eqp.solve()
            xdmf.write_function(u, t_new)
            xdmf.write_function(d, t_new)
            xdmf.write_function(c_norm, t_new)
            xdmf.write_function(sigma_h_fn, t_new)
            xdmf.write_function(eq_p_p1, t_new)

        if step % steps_per_cycle == 0:
            cycle = step // steps_per_cycle
            a_eff = a0 + float(domain.comm.allreduce(fem.assemble_scalar(crack_len_form), op=MPI.SUM))
            delta_P_per_B = max(P_max_cyc - P_min_cyc, 0.0)
            dK_val = (
                delta_K_sent(delta_P_per_B, a_eff, W)
                if specimen.upper() == "SENT"
                else delta_K_astm_ct(delta_P_per_B, a_eff, W)
            )
            r_p_mm = max((1.0 / (3.0 * np.pi)) * ((dK_val * np.sqrt(1000.0)) / (2.0 * cfg.sigma_y0)) ** 2, 1e-6)
            Pi_val = cfg.D_L / (freq_Hz * r_p_mm**2)
            rows.append([
                cycle, a_eff, delta_P_per_B, dK_val, Pi_val,
                float(np.max(c_norm.x.array)), float(np.max(eq_p.x.array))
            ])

            if domain.comm.rank == 0:
                _write_csv(csv_out, rows)
                print(
                    f"[{cfg.name} | {cfg.mode} | {p_H2_MPa} MPa | {freq_Hz} Hz] "
                    f"Cyc {cycle:3d} | a={a_eff:.3f} mm | dP/B={delta_P_per_B:.1f} N/mm "
                    f"| dK={dK_val:.2f} MPa*sqrt(m) | Pi={Pi_val:.2e}",
                    flush=True,
                )

            # ASTM E647 constant-Delta-P compliance adjustment for C(T) rising-Delta-K fatigue
            if specimen.upper() == "CT" and delta_P_per_B > 1e-6:
                if P_target_ct <= 0.0:
                    P_target_ct = delta_P_per_B
                else:
                    comp_ratio = float(np.clip(P_target_ct / delta_P_per_B, 1.0, 1.18))
                    u_max_cur = min(u_max_cur * comp_ratio, 2.5 * float(u_max))

            P_min_cyc, P_max_cyc = np.inf, -np.inf

            # Fine-mesh ligament stop guard: stop cleanly before crack exits refined band
            if a_eff >= a_stop:
                if xdmf and (cycle % save_every_cycles != 0):
                    proj_sh.solve()
                    proj_eqp.solve()
                    xdmf.write_function(u, t_new)
                    xdmf.write_function(d, t_new)
                    xdmf.write_function(c_norm, t_new)
                    xdmf.write_function(sigma_h_fn, t_new)
                    xdmf.write_function(eq_p_p1, t_new)
                if domain.comm.rank == 0:
                    print(
                        f"Reached fine-mesh ligament limit a={a_eff:.2f} mm >= {a_stop:.2f} mm "
                        f"at Cyc {cycle} — stopping cleanly.",
                        flush=True,
                    )
                _save_checkpoint(
                    ckpt_path, total_steps, P_min_cyc, P_max_cyc, rows,
                    u, d_old, c_old, ep_xx_old, ep_yy_old, ep_zz_old, ep_xy_old,
                    eq_p_old, psi_p_old, H_field, alpha_bar, alpha_old, phys_sig=phys_sig,
                    u_max_cur=u_max_cur, P_target_ct=P_target_ct,
                )
                break

        _save_checkpoint(
            ckpt_path, step, P_min_cyc, P_max_cyc, rows,
            u, d_old, c_old, ep_xx_old, ep_yy_old, ep_zz_old, ep_xy_old,
            eq_p_old, psi_p_old, H_field, alpha_bar, alpha_old, phys_sig=phys_sig,
            u_max_cur=u_max_cur, P_target_ct=P_target_ct,
        )

    if xdmf:
        xdmf.close()
    if domain.comm.rank == 0:
        _write_csv(csv_out, rows)
    return rows
