"""
mesh_ct_sent.py
Gmsh + FEniCSx (dolfinx) mesh generators for:
  1. ASTM E647 Compact Tension (C(T)) specimen (matching NIST API 5L X52/X70 tests)
  2. Single-Edge Notched Tension (SENT) specimen (for fast benchmarking & convergence)
Includes exact ASTM E647 / Tada-Paris-Irwin geometry factors Y(a/W) for Delta K.
"""
import numpy as np
from mpi4py import MPI
import gmsh
try:
    from dolfinx.io import gmsh as gmshio
except ImportError:
    from dolfinx.io import gmshio


def _model_to_domain(model, comm, rank: int = 0, gdim: int = 2):
    """Compatible with both dolfinx <= 0.9 (tuple return) and dolfinx >= 0.10 (MeshData)."""
    out = gmshio.model_to_mesh(model, comm, rank, gdim=gdim)
    return out.mesh if hasattr(out, "mesh") else out[0]


def build_sent_mesh(
    W: float = 20.0,
    H: float = 10.0,
    a0: float = 1.0,
    notch_half_h: float = 0.50,
    lc_coarse: float = 0.90,
    lc_fine: float = 0.0125,
    band_half_y: float = 0.14,
    x_fine_min: float = None,
    x_fine_max: float = None,
):
    """
    Single-Edge V-Notched Tension (SENT) strip: x in [0, W], y in [-H/2, H/2],
    with a pure 7-point triangular V-notch (0, -notch_half_h) -> (a0, 0) -> (0, +notch_half_h)
    (2:1 aspect ratio, a0/W = 0.05, matching real API 5L wall-thickness scale)
    and a graded fine refinement band along the crack plane y = 0.
    """
    if x_fine_min is None:
        x_fine_min = max(0.0, a0 - 0.15)
    if x_fine_max is None:
        x_fine_max = min(W, 0.65 * W)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("SENT")

    v_len = 2.0 * notch_half_h
    if v_len >= a0 - 1e-9:
        # Pure 7-point V-notch right on the left edge x = 0 (matches reference mesh)
        pts = [
            gmsh.model.geo.addPoint(0.0, -notch_half_h, 0.0, lc_coarse * 0.45),
            gmsh.model.geo.addPoint(0.0, -H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(W, -H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(W, H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(0.0, H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(0.0, notch_half_h, 0.0, lc_coarse * 0.45),
            gmsh.model.geo.addPoint(a0, 0.0, 0.0, lc_fine),
        ]
    else:
        # Deeper pre-crack: parallel starter slot + 2:1 V-notch tip
        pts = [
            gmsh.model.geo.addPoint(0.0, -notch_half_h, 0.0, lc_coarse * 0.35),
            gmsh.model.geo.addPoint(0.0, -H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(W, -H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(W, H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(0.0, H / 2, 0.0, lc_coarse),
            gmsh.model.geo.addPoint(0.0, notch_half_h, 0.0, lc_coarse * 0.35),
            gmsh.model.geo.addPoint(a0 - v_len, notch_half_h, 0.0, max(lc_fine * 2.0, 0.025)),
            gmsh.model.geo.addPoint(a0, 0.0, 0.0, lc_fine),
            gmsh.model.geo.addPoint(a0 - v_len, -notch_half_h, 0.0, max(lc_fine * 2.0, 0.025)),
        ]
    lines = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    loop = gmsh.model.geo.addCurveLoop(lines)
    surf = gmsh.model.geo.addPlaneSurface([loop])

    f_box = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(f_box, "VIn", lc_fine)
    gmsh.model.mesh.field.setNumber(f_box, "VOut", lc_coarse)
    gmsh.model.mesh.field.setNumber(f_box, "XMin", x_fine_min)
    gmsh.model.mesh.field.setNumber(f_box, "XMax", x_fine_max)
    gmsh.model.mesh.field.setNumber(f_box, "YMin", -band_half_y)
    gmsh.model.mesh.field.setNumber(f_box, "YMax", band_half_y)
    gmsh.model.mesh.field.setNumber(f_box, "Thickness", min(0.45 * H, 2.0))
    gmsh.model.mesh.field.setAsBackgroundMesh(f_box)

    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [surf], tag=1)
    gmsh.model.mesh.generate(2)

    domain = _model_to_domain(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    gmsh.finalize()
    return domain


def build_ct_mesh(
    W: float = 25.4,           # mm (1-inch ASTM E647 C(T) specimen matching manuscript Sec. 3)
    a0: float = 6.35,          # mm (a0 / W = 0.25 from load line x = 0)
    lc_coarse: float = 1.6,
    lc_fine: float = 0.025,    # ell / 2 (validated by Fig. 1 convergence; pass ell/4 for fine check)
    band_half_y: float = 0.14,
    x_fine_max: float = None,
):
    """
    ASTM E647 Compact Tension C(T) specimen in 2D plane strain.
    Origin (0, 0) is placed on the load line (centerline of the two pin holes):
      - Back edge: x = W
      - Front edge: x = -0.25 * W
      - Top/Bottom edges: y = +/- 0.6 * W
      - Pin hole centers: (0, +/- 0.275 * W), radius r = 0.125 * W
      - Pre-crack tip: (a0, 0)
    """
    if x_fine_max is None:
        x_fine_max = min(0.80 * W, a0 + 8.5)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("CT_ASTM_E647")

    x_front = -0.25 * W
    y_top = 0.6 * W
    r_pin = 0.125 * W
    y_pin = 0.275 * W
    notch_h = 0.012 * W
    v_len = min(2.0 * notch_h, 0.4 * a0)

    p0 = gmsh.model.occ.addPoint(x_front, -notch_h, 0.0)
    p1 = gmsh.model.occ.addPoint(x_front, -y_top, 0.0)
    p2 = gmsh.model.occ.addPoint(W, -y_top, 0.0)
    p3 = gmsh.model.occ.addPoint(W, y_top, 0.0)
    p4 = gmsh.model.occ.addPoint(x_front, y_top, 0.0)
    p5 = gmsh.model.occ.addPoint(x_front, notch_h, 0.0)
    p6 = gmsh.model.occ.addPoint(a0 - v_len, notch_h, 0.0)
    p7 = gmsh.model.occ.addPoint(a0, 0.0, 0.0)
    p8 = gmsh.model.occ.addPoint(a0 - v_len, -notch_h, 0.0)

    pts = [p0, p1, p2, p3, p4, p5, p6, p7, p8]
    lines = [gmsh.model.occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    outer_loop = gmsh.model.occ.addCurveLoop(lines)
    outer_surf = gmsh.model.occ.addPlaneSurface([outer_loop])

    pin_top = gmsh.model.occ.addDisk(0.0, y_pin, 0.0, r_pin, r_pin)
    pin_bot = gmsh.model.occ.addDisk(0.0, -y_pin, 0.0, r_pin, r_pin)
    ct_geom, _ = gmsh.model.occ.cut([(2, outer_surf)], [(2, pin_top), (2, pin_bot)])
    gmsh.model.occ.synchronize()

    f_box = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(f_box, "VIn", lc_fine)
    gmsh.model.mesh.field.setNumber(f_box, "VOut", lc_coarse)
    gmsh.model.mesh.field.setNumber(f_box, "XMin", a0 - 0.5)
    gmsh.model.mesh.field.setNumber(f_box, "XMax", x_fine_max)
    gmsh.model.mesh.field.setNumber(f_box, "YMin", -band_half_y)
    gmsh.model.mesh.field.setNumber(f_box, "YMax", band_half_y)
    gmsh.model.mesh.field.setNumber(f_box, "Thickness", 2.0)
    gmsh.model.mesh.field.setAsBackgroundMesh(f_box)

    gmsh.model.addPhysicalGroup(2, [ct_geom[0][1]], tag=1)
    gmsh.model.mesh.generate(2)

    domain = _model_to_domain(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    gmsh.finalize()
    return domain


def delta_K_astm_ct(delta_P_per_B: float, a_mm: float, W_mm: float) -> float:
    """
    ASTM E647 stress intensity factor range Delta K [MPa * sqrt(m)] for C(T) specimen.
    delta_P_per_B: exact cyclic pin reaction force range per unit thickness [N / mm].
    Valid for 0.2 <= a/W <= 0.8.
    """
    alpha = np.clip(a_mm / W_mm, 0.2, 0.85)
    f_alpha = (
        (2.0 + alpha) / ((1.0 - alpha) ** 1.5)
        * (0.886 + 4.64 * alpha - 13.32 * alpha**2 + 14.72 * alpha**3 - 5.6 * alpha**4)
    )
    dK_MPa_sqrtmm = (max(delta_P_per_B, 0.0) / np.sqrt(W_mm)) * f_alpha
    return float(dK_MPa_sqrtmm / np.sqrt(1000.0))


def delta_K_sent(delta_P_per_B: float, a_mm: float, W_mm: float) -> float:
    """
    Tada-Paris-Irwin stress intensity factor range Delta K [MPa * sqrt(m)] for SENT specimen.
    delta_P_per_B: exact cyclic top-edge reaction force range per unit thickness [N / mm].
    """
    delta_sigma_MPa = max(delta_P_per_B, 0.0) / W_mm
    xi = np.clip(a_mm / W_mm, 0.05, 0.85)
    Y_sent = 1.12 - 0.231 * xi + 10.55 * xi**2 - 21.72 * xi**3 + 30.39 * xi**4
    dK_MPa_sqrtmm = Y_sent * delta_sigma_MPa * np.sqrt(np.pi * a_mm)
    return float(dK_MPa_sqrtmm / np.sqrt(1000.0))
