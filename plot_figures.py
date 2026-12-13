"""
plot_figures.py
Publication-grade (600 DPI PNG + embedded-font vector PDF) figure suite
tailored for Elsevier Engineering Fracture Mechanics two-column layout
(single-column = 3.54 in, double-column = 7.48 in).

Covers all 6 manuscript figures:
  - Fig. 1: Mesh refinement (with crack-tip inset) & numerical convergence
  - Fig. 2: Coupled 2D crack-tip field contours (d, c_L/c_env, sigma_h, eq_p)
            directly from FEniCSx .xdmf + .h5 outputs (regime grid or temporal)
  - Fig. 3: NIST API 5L X52/X70 validation & blind frequency prediction + ASME B31.12
  - Fig. 4: Universal Damkohler regime map (Pi = D_L / (f * l_p^2)) & a(N) evolution
  - Fig. 5: Quantitative HEDE vs. HELP mechanism decomposition
  - Fig. 6: Physics-derived Modified Paris' Law C_eff(Pi), m_eff(Pi) with R^2
"""
import logging
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter, ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

logging.getLogger("fontTools").setLevel(logging.ERROR)

from postprocess_paris import (
    extract_paris_curve,
    eval_rate_at_dK,
    sigmoid_paris,
    m_eff_chain_rule,
    fit_modified_paris_law,
    decompose_hede_help,
    nist_air_baseline_dadN,
    asme_b3112_upper_bound_dadN,
)

# Colorblind-safe scientific palette (8 distinct hues — Okabe-Ito / Paul Tol inspired)
PALETTE = [
    "#0072B2",  # Deep scientific blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Amber
    "#56B4E9",  # Sky blue
    "#8C564B",  # Warm brown
    "#222222",  # Charcoal
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


_STYLE_CHECKED = False


def apply_pub_style():
    """Apply SciencePlots ['science', 'notebook', 'grid'] + 600 DPI embedded-font vector settings."""
    global _STYLE_CHECKED
    if not _STYLE_CHECKED:
        _STYLE_CHECKED = True
        try:
            import scienceplots  # noqa: F401
        except ImportError:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "-q", "scienceplots"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                import scienceplots  # noqa: F401
            except Exception:
                pass

    if "science" in plt.style.available:
        styles = ["science", "notebook", "grid"]
        if not shutil.which("latex") and "no-latex" in plt.style.available:
            styles.append("no-latex")
        plt.style.use(styles)
        if not shutil.which("latex"):
            plt.rcParams["text.usetex"] = False

    plt.rcParams.update({
        "axes.axisbelow": True,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


apply_pub_style()


def _save_fig(fig, out_prefix: str):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png", dpi=600)
    plt.close(fig)


def _panel_label(ax, label: str, x: float = 0.02, y: float = 0.96, color: str = "black", fontsize: float = 12.0):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", va="top", ha="left", color=color,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.8),
    )


def _enable_minor_ticks(ax, logx: bool = False, logy: bool = False):
    if logx:
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    else:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if logy:
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator())


def load_xdmf_fields(xdmf_path: str):
    """
    Parse a FEniCSx XDMF + HDF5 (.xdmf + .h5) output into mesh geometry,
    triangle connectivity, and time-indexed nodal P1 field arrays.
    """
    import h5py

    base_dir = os.path.dirname(os.path.abspath(xdmf_path))
    tree = ET.parse(xdmf_path)
    root = tree.getroot()

    h5_handles = {}

    def _read_dataitem(elem):
        text = (elem.text or "").strip()
        if ":" not in text:
            return None
        h5_rel, dset = text.split(":", 1)
        h5_abs = os.path.join(base_dir, h5_rel)
        if h5_abs not in h5_handles:
            h5_handles[h5_abs] = h5py.File(h5_abs, "r")
        return np.array(h5_handles[h5_abs][dset])

    coords = None
    triangles = None
    fields = {}

    try:
        for grid in root.iter("Grid"):
            topo = grid.find("Topology")
            geom = grid.find("Geometry")
            if topo is not None and triangles is None:
                di = topo.find("DataItem")
                if di is not None:
                    triangles = _read_dataitem(di)
            if geom is not None and coords is None:
                di = geom.find("DataItem")
                if di is not None:
                    coords = _read_dataitem(di)[:, :2]

            time_elem = grid.find("Time")
            t_val = float(time_elem.attrib["Value"]) if time_elem is not None else 0.0
            for attr in grid.findall("Attribute"):
                name = attr.attrib.get("Name", "field")
                di = attr.find("DataItem")
                if di is None:
                    continue
                arr = _read_dataitem(di)
                if arr is None:
                    continue
                arr = np.squeeze(arr)
                fields.setdefault(name, []).append((t_val, arr))
    finally:
        for fh in h5_handles.values():
            fh.close()

    for name in fields:
        fields[name].sort(key=lambda item: item[0])

    if coords is None or triangles is None:
        raise ValueError(f"Could not read mesh geometry/topology from {xdmf_path}")
    return coords, triangles, fields


# ---------------------------------------------------------------------------
# Figure 1: Mesh Refinement & Numerical Verification (Manuscript Section 4.1)
# ---------------------------------------------------------------------------
def plot_fig1_convergence(
    mesh_csvs: dict,
    mesh_xdmf: str = None,
    tip_xy: tuple = (1.0, 0.0),
    tip_half_win: float = 0.8,
    out_prefix: str = "figures/fig1_convergence",
):
    """
    If `mesh_xdmf` is provided, creates a double-column 2-panel figure:
      (a) Graded FE mesh with crack-tip zoom inset
      (b) Mesh convergence trajectories a(N) for h/ell = 1/2, 1/4, 1/6
    Otherwise creates a single-column convergence plot.
    """
    apply_pub_style()
    if mesh_xdmf and os.path.exists(mesh_xdmf):
        coords, tris, _ = load_xdmf_fields(mesh_xdmf)
        fig, (ax_m, ax_c) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

        triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)
        ax_m.triplot(triang, linewidth=0.35, color="#555555", alpha=0.90)
        ax_m.set_aspect("equal")
        ax_m.margins(0.05)
        ax_m.grid(False)
        ax_m.set_xlabel(r"$x$ [mm]", fontsize=13.0)
        ax_m.set_ylabel(r"$y$ [mm]", fontsize=13.0)
        ax_m.set_title(rf"Graded FE mesh ({len(tris):,} cells, {len(coords):,} nodes)", fontsize=13.0)
        _enable_minor_ticks(ax_m)
        ax_m.tick_params(axis="both", labelsize=12)
        _panel_label(ax_m, "(a)", x=0.04, y=0.95)

        # Zoomed crack-tip inset (native Axes.inset_axes avoids Matplotlib 3.8+ _tight_bbox crash)
        axins = ax_m.inset_axes([0.55, 0.54, 0.42, 0.42])
        axins.triplot(triang, linewidth=0.40, color="#0072B2")
        axins.set_xlim(tip_xy[0] - tip_half_win, tip_xy[0] + tip_half_win)
        axins.set_ylim(tip_xy[1] - tip_half_win * 0.7, tip_xy[1] + tip_half_win * 0.7)
        axins.set_aspect("equal")
        axins.grid(False)
        axins.set_xticks([])
        axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor("#D55E00")
            sp.set_linewidth(1.1)
        ax_m.indicate_inset_zoom(axins, edgecolor="#D55E00", linewidth=0.9, linestyle="--", alpha=0.9)
    else:
        fig, ax_c = plt.subplots(figsize=(8.0, 5.8))

    for i, (label, path) in enumerate(mesh_csvs.items()):
        df = pd.read_csv(path)
        ax_c.plot(
            df["cycle"], df["a_mm"],
            color=PALETTE[i % len(PALETTE)],
            marker=MARKERS[i % len(MARKERS)],
            markerfacecolor="white" if i == 0 else PALETTE[i % len(PALETTE)],
            markeredgewidth=1.2,
            markersize=6.5,
            linewidth=2.0,
            label=label,
        )
    ax_c.set_xlabel(r"Cycle number, $N$", fontsize=12.5)
    ax_c.set_ylabel(r"Effective crack length, $a$ [mm]", fontsize=12.5)
    ax_c.set_title("Spatial mesh convergence", fontsize=12.5)
    ax_c.grid(True)
    _enable_minor_ticks(ax_c)
    ax_c.tick_params(axis="both", labelsize=12)
    ax_c.legend(loc="best", fontsize=10.5, frameon=True)
    if mesh_xdmf and os.path.exists(mesh_xdmf):
        _panel_label(ax_c, "(b)")
        fig.subplots_adjust(wspace=0.20)
    else:
        fig.tight_layout()
    _save_fig(fig, out_prefix)


# ---------------------------------------------------------------------------
# Figure 2: Coupled 2D Crack-Tip Field Contours (Direct from XDMF + HDF5)
# Uses smooth Gouraud tripcolor, 4 distinct colormaps (one per physical field),
# PowerNorm contrast tuning, full 4-column grids (4x4 temporal / 3x4 regimes),
# and one shared top horizontal colorbar per column.
# ---------------------------------------------------------------------------
_FIELD_META = {
    "d_phase_field": {
        "title": r"Phase field, $d$",
        "cmap": "coolwarm",
        "vmin": 0.0,
        "vmax": 1.0,
        "gamma": 1.0,
    },
    "c_L_normalized": {
        "title": r"Hydrogen, $c_L / c_{\mathrm{env}}$",
        "cmap": "RdYlBu_r",
        "vmin": 1.0,
        "vmax": None,
        "gamma": 1.0,
    },
    "sigma_h_MPa": {
        "title": r"Hydrostatic, $\sigma_h$ [MPa]",
        "cmap": "Spectral_r",
        "vmin": 0.0,
        "vmax": None,
        "gamma": 1.5,
    },
    "eq_plastic_strain": {
        "title": r"Plastic strain, $\bar{\varepsilon}^p$",
        "cmap": "plasma",
        "vmin": 0.0,
        "vmax": None,
        "gamma": 0.55,
    },
}


def _crop_mask(coords, xlim, ylim):
    return (
        (coords[:, 0] >= xlim[0]) & (coords[:, 0] <= xlim[1])
        & (coords[:, 1] >= ylim[0]) & (coords[:, 1] <= ylim[1])
    )


def _compute_field_limits(field_names, cropped_arrays, intact_ep_arrays=None):
    """Compute crisp [vmin, vmax] inside the cropped plot window for each field."""
    col_limits = {}
    for fname in field_names:
        meta = _FIELD_META.get(fname, {"vmin": None, "vmax": None})
        vals = cropped_arrays.get(fname, [])
        if fname == "eq_plastic_strain" and intact_ep_arrays:
            non_empty = [v for v in intact_ep_arrays if v.size > 0]
            if non_empty:
                vals = non_empty
        if not vals:
            col_limits[fname] = (0.0, 1.0)
            continue
        all_v = np.concatenate([v.ravel() for v in vals if v.size > 0])
        if all_v.size == 0:
            col_limits[fname] = (0.0, 1.0)
            continue

        vmin = meta["vmin"] if meta["vmin"] is not None else float(np.min(all_v))
        vmax = meta["vmax"] if meta["vmax"] is not None else float(np.max(all_v))
        if fname == "d_phase_field" and float(np.max(all_v)) < 0.05:
            vmax = max(float(np.max(all_v)), 1e-4)
        if fname == "c_L_normalized":
            if float(np.min(all_v)) < 0.5:
                vmin = 0.0
                vmax = max(float(np.max(all_v)), 1.0) if float(np.max(all_v)) > 0.1 else max(float(np.max(all_v)), 1e-3)
            else:
                vmin = 1.0
                vmax = max(float(np.max(all_v)), 1.05)
        if vmax <= vmin:
            vmax = vmin + max(abs(vmin) * 0.05, 1e-4)
        col_limits[fname] = (vmin, vmax)
    return col_limits


def _format_cbar_ticks(vmin: float, vmax: float, gamma: float = 1.0, n_ticks: int = 4):
    """Return visually uniform colorbar ticks (accounting for PowerNorm gamma)."""
    u = np.linspace(0.0, 1.0, n_ticks)
    ticks = vmin + (vmax - vmin) * (u ** (1.0 / gamma)) if gamma != 1.0 else (vmin + (vmax - vmin) * u)
    span = abs(vmax - vmin)
    if span >= 50:
        labels = [f"{t:.0f}" for t in ticks]
    elif span >= 2.0:
        labels = [f"{t:.1f}" for t in ticks]
    elif span >= 0.20:
        labels = [f"{t:.2f}" for t in ticks]
    else:
        labels = [f"{t:.3f}" for t in ticks]
    return ticks, labels


def _padded_limits(coords, xlim, ylim, pad_x_frac: float = 0.05, pad_y_frac: float = 0.06):
    """
    Return padded axis limits (eff_xlim, eff_ylim) and optional data clip box (clip_xlim, clip_ylim).
    Always adds clean white border padding around all 4 edges (both full-domain and zoomed crops)
    so the mesh silhouette and V-notch opening sit cleanly inside the axis frame ticks.
    """
    x0, x1 = float(coords[:, 0].min()), float(coords[:, 0].max())
    y0, y1 = float(coords[:, 1].min()), float(coords[:, 1].max())
    bx0, bx1 = xlim if xlim is not None else (x0, x1)
    by0, by1 = ylim if ylim is not None else (y0, y1)
    dx = max(bx1 - bx0, 1e-9)
    dy = max(by1 - by0, 1e-9)
    eff_xlim = (bx0 - pad_x_frac * dx, bx1 + pad_x_frac * dx)
    eff_ylim = (by0 - pad_y_frac * dy, by1 + pad_y_frac * dy)
    clip_box = ((bx0, bx1), (by0, by1)) if (xlim is not None or ylim is not None) else None
    return eff_xlim, eff_ylim, clip_box


def _layout_contour_grid(n_rows: int, n_cols: int, xlim, ylim, fig_w: float = 22.0):
    """
    Compute generous, publication-grade figure height and margins from the data aspect ratio
    so equal-aspect subplots are wide, tall, cleanly spaced, and carry one shared top colorbar.
    """
    aspect = (ylim[1] - ylim[0]) / max(xlim[1] - xlim[0], 1e-9)
    left_in = 1.45
    right_in = 0.35
    wspace_in = 0.55
    hspace_in = 0.42
    top_in = 1.35
    bot_in = 0.85

    col_w_in = (fig_w - left_in - right_in - (n_cols - 1) * wspace_in) / n_cols
    row_h_in = col_w_in * aspect
    fig_h = top_in + bot_in + n_rows * row_h_in + (n_rows - 1) * hspace_in

    margins = dict(
        left=left_in / fig_w,
        right=1.0 - right_in / fig_w,
        bottom=bot_in / fig_h,
        top=1.0 - top_in / fig_h,
        wspace=wspace_in / col_w_in,
        hspace=hspace_in / row_h_in,
    )
    cbar_h = 0.24 / fig_h
    cbar_gap = 0.18 / fig_h
    return fig_w, fig_h, margins, cbar_h, cbar_gap


def _add_top_colorbars(fig, axes, field_names, mappables, col_limits, cbar_h, cbar_gap):
    """Draw one shared horizontal colorbar above each column with non-overlapping ticks."""
    for c, fname in enumerate(field_names):
        if mappables[c] is None:
            continue
        meta = _FIELD_META.get(fname, {"title": fname, "gamma": 1.0})
        vmin, vmax = col_limits[fname]
        gamma = meta.get("gamma", 1.0)
        pos = axes[0, c].get_position()
        cax = fig.add_axes([pos.x0, pos.y1 + cbar_gap, pos.width, cbar_h])
        cb = fig.colorbar(mappables[c], cax=cax, orientation="horizontal")
        cb.ax.grid(False)
        ticks, labels = _format_cbar_ticks(vmin, vmax, gamma=gamma, n_ticks=5)
        cb.set_ticks(ticks)
        cb.set_ticklabels(labels)
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")
        cb.set_label(meta["title"], fontsize=14.0, labelpad=8)
        cb.ax.tick_params(labelsize=12.0, length=4.5, width=1.1, pad=3.5, direction="in")
        tick_lbls = cb.ax.get_xticklabels()
        if len(tick_lbls) >= 2:
            tick_lbls[0].set_ha("left")
            tick_lbls[-1].set_ha("right")
        cb.outline.set_linewidth(1.0)


def _render_gouraud_cell(ax, triang, arr, cmap: str, vmin: float, vmax: float, gamma: float, xlim, ylim, clip_box=None):
    arr_clip = np.clip(arr, vmin, vmax)
    norm = PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax) if gamma != 1.0 else Normalize(vmin=vmin, vmax=vmax)
    im = ax.tripcolor(triang, arr_clip, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
    if clip_box is not None:
        (cx0, cx1), (cy0, cy1) = clip_box
        im.set_clip_path(Rectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, transform=ax.transData))
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(False)
    _enable_minor_ticks(ax)
    ax.tick_params(axis="both", which="major", labelsize=12.5)
    return im


def plot_fig2_four_fields_2x2(
    xdmf_path: str,
    field_names=("d_phase_field", "c_L_normalized", "sigma_h_MPa", "eq_plastic_strain"),
    time_index: int = -1,
    xlim=None,
    ylim=None,
    out_prefix: str = "figures/fig2_four_fields_2x2",
):
    """Spacious 2x2 figure displaying all 4 coupled fields at a single snapshot with top colorbars."""
    apply_pub_style()
    coords, tris, fdict = load_xdmf_fields(xdmf_path)
    eff_xlim, eff_ylim, clip_box = _padded_limits(coords, xlim, ylim)
    mask_xlim, mask_ylim = clip_box if clip_box is not None else (eff_xlim, eff_ylim)
    mask = _crop_mask(coords, mask_xlim, mask_ylim)

    d_arr = fdict["d_phase_field"][time_index][1] if "d_phase_field" in fdict else None
    intact_mask = mask & (d_arr < 0.35) if d_arr is not None else mask

    cropped_arrays = {
        fname: [fdict[fname][time_index][1][mask]]
        for fname in field_names if fname in fdict and fdict[fname]
    }
    intact_ep = [fdict["eq_plastic_strain"][time_index][1][intact_mask]] if "eq_plastic_strain" in fdict else None
    col_limits = _compute_field_limits(field_names, cropped_arrays, intact_ep_arrays=intact_ep)
    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)

    aspect = (eff_ylim[1] - eff_ylim[0]) / max(eff_xlim[1] - eff_xlim[0], 1e-9)
    fig_w = 18.0
    fig_h = max(2.0 * 7.6 * aspect + 2.8, 9.0)

    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), gridspec_kw={"hspace": 0.48, "wspace": 0.16})
    for idx, fname in enumerate(field_names[:4]):
        r, c = divmod(idx, 2)
        ax = axes[r, c]
        meta = _FIELD_META.get(fname, {"title": fname, "cmap": "coolwarm", "gamma": 1.0})
        vmin, vmax = col_limits[fname]
        gamma = meta.get("gamma", 1.0)
        _, arr = fdict[fname][time_index]
        im = _render_gouraud_cell(ax, triang, arr, meta["cmap"], vmin, vmax, gamma, eff_xlim, eff_ylim, clip_box=clip_box)
        _panel_label(ax, f"({chr(ord('a') + idx)})", x=0.06, y=0.92, fontsize=13.0)
        if c == 0:
            ax.set_ylabel(r"$y$ [mm]", fontsize=13.5)
        else:
            ax.tick_params(axis="y", which="both", labelleft=False)
        if r == 1:
            ax.set_xlabel(r"$x$ [mm]", fontsize=13.5)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("top", size="8.0%", pad=0.14)
        cb = plt.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.grid(False)
        ticks, labels = _format_cbar_ticks(vmin, vmax, gamma=gamma, n_ticks=5)
        cb.set_ticks(ticks)
        cb.set_ticklabels(labels)
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")
        cb.set_label(meta["title"], fontsize=13.5, labelpad=7)
        cb.ax.tick_params(labelsize=11.5, length=4.0, direction="in")
        cb.outline.set_linewidth(1.0)

    _save_fig(fig, out_prefix)


def plot_fig2_multifield_contours(
    regime_xdmfs: dict,
    field_names=("d_phase_field", "c_L_normalized", "sigma_h_MPa", "eq_plastic_strain"),
    xlim=None,
    ylim=None,
    time_index: int = -1,
    out_prefix: str = "figures/fig2_multifield_regimes",
):
    r"""
    Full n_rows x 4 (default 3 regimes x 4 fields) 600 DPI Gouraud-shaded grid
    with 4 distinct colormaps and one shared top horizontal colorbar per column.
    """
    apply_pub_style()
    loaded = []
    for row_label, path in regime_xdmfs.items():
        coords, tris, fdict = load_xdmf_fields(path)
        loaded.append((row_label, coords, tris, fdict))

    n_rows = len(loaded)
    n_cols = len(field_names)
    coords0 = loaded[0][1]
    eff_xlim, eff_ylim, clip_box = _padded_limits(coords0, xlim, ylim)
    mask_xlim, mask_ylim = clip_box if clip_box is not None else (eff_xlim, eff_ylim)

    cropped_arrays = {fname: [] for fname in field_names}
    intact_ep = []
    for _, coords, _, fdict in loaded:
        mask = _crop_mask(coords, mask_xlim, mask_ylim)
        def _tidx(series):
            return min(time_index, len(series) - 1) if time_index >= 0 else time_index
        d_arr = fdict["d_phase_field"][_tidx(fdict["d_phase_field"])][1] if "d_phase_field" in fdict and fdict["d_phase_field"] else None
        imask = mask & (d_arr < 0.35) if d_arr is not None else mask
        if "eq_plastic_strain" in fdict and fdict["eq_plastic_strain"]:
            intact_ep.append(fdict["eq_plastic_strain"][_tidx(fdict["eq_plastic_strain"])][1][imask])
        for fname in field_names:
            if fname in fdict and fdict[fname]:
                cropped_arrays[fname].append(fdict[fname][_tidx(fdict[fname])][1][mask])
    col_limits = _compute_field_limits(field_names, cropped_arrays, intact_ep_arrays=intact_ep)

    fig_w, fig_h, margins, cbar_h, cbar_gap = _layout_contour_grid(n_rows, n_cols, eff_xlim, eff_ylim)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False, sharex=True, sharey=True)

    panel_idx = 0
    mappables = [None] * n_cols
    for r, (row_label, coords, tris, fdict) in enumerate(loaded):
        triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)
        for c, fname in enumerate(field_names):
            ax = axes[r, c]
            meta = _FIELD_META.get(fname, {"title": fname, "cmap": "coolwarm", "gamma": 1.0})
            vmin, vmax = col_limits[fname]
            gamma = meta.get("gamma", 1.0)
            if fname in fdict and fdict[fname]:
                ti = min(time_index, len(fdict[fname]) - 1) if time_index >= 0 else time_index
                mappables[c] = _render_gouraud_cell(
                    ax, triang, fdict[fname][ti][1], meta["cmap"], vmin, vmax, gamma, eff_xlim, eff_ylim, clip_box=clip_box
                )
            _panel_label(ax, f"({chr(ord('a') + panel_idx)})", x=0.06, y=0.92, fontsize=13.0)
            panel_idx += 1

            if c == 0:
                ax.set_ylabel(f"{row_label}\n" + r"$y$ [mm]", fontsize=13.0)
            if r == n_rows - 1:
                ax.set_xlabel(r"$x$ [mm]", fontsize=13.5)

    fig.subplots_adjust(**margins)
    _add_top_colorbars(fig, axes, field_names, mappables, col_limits, cbar_h, cbar_gap)
    _save_fig(fig, out_prefix)


def plot_fig2_temporal_evolution(
    xdmf_path: str,
    field_names=("d_phase_field", "c_L_normalized", "sigma_h_MPa", "eq_plastic_strain"),
    time_indices=None,
    xlim=None,
    ylim=None,
    out_prefix: str = "figures/fig2_temporal_evolution",
):
    """
    Full n_rows x 4 (default 4 time levels x 4 fields) temporal evolution figure
    with 4 distinct colormaps, Gouraud shading, and one shared top colorbar per column.
    """
    apply_pub_style()
    coords, tris, fdict = load_xdmf_fields(xdmf_path)
    first_key = next(k for k in field_names if k in fdict and fdict[k])
    n_times = len(fdict[first_key])
    if time_indices is None:
        if n_times <= 4:
            time_indices = list(range(n_times))
        else:
            time_indices = sorted(set(np.linspace(0, n_times - 1, 4, dtype=int).tolist()))

    n_rows = len(time_indices)
    n_cols = len(field_names)
    eff_xlim, eff_ylim, clip_box = _padded_limits(coords, xlim, ylim)
    mask_xlim, mask_ylim = clip_box if clip_box is not None else (eff_xlim, eff_ylim)
    mask = _crop_mask(coords, mask_xlim, mask_ylim)

    cropped_arrays = {
        fname: [fdict[fname][idx][1][mask] for idx in time_indices if fname in fdict and idx < len(fdict[fname])]
        for fname in field_names
    }
    intact_ep = []
    if "eq_plastic_strain" in fdict:
        for idx in time_indices:
            d_arr = fdict["d_phase_field"][idx][1] if "d_phase_field" in fdict else None
            imask = mask & (d_arr < 0.35) if d_arr is not None else mask
            intact_ep.append(fdict["eq_plastic_strain"][idx][1][imask])

    col_limits = _compute_field_limits(field_names, cropped_arrays, intact_ep_arrays=intact_ep)

    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)
    fig_w, fig_h, margins, cbar_h, cbar_gap = _layout_contour_grid(n_rows, n_cols, eff_xlim, eff_ylim)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False, sharex=True, sharey=True)

    panel_idx = 0
    mappables = [None] * n_cols
    for r, tidx in enumerate(time_indices):
        t_val = fdict[first_key][tidx][0]
        for c, fname in enumerate(field_names):
            ax = axes[r, c]
            meta = _FIELD_META.get(fname, {"title": fname, "cmap": "coolwarm", "gamma": 1.0})
            vmin, vmax = col_limits[fname]
            gamma = meta.get("gamma", 1.0)
            mappables[c] = _render_gouraud_cell(
                ax, triang, fdict[fname][tidx][1], meta["cmap"], vmin, vmax, gamma, eff_xlim, eff_ylim, clip_box=clip_box
            )
            _panel_label(ax, f"({chr(ord('a') + panel_idx)})", x=0.06, y=0.92, fontsize=13.0)
            panel_idx += 1

            if c == 0:
                ylbl = rf"$t = {t_val:.0f}\ \mathrm{{s}}$" + "\n" + r"$y$ [mm]" if t_val >= 10 else rf"$t = {t_val:.2f}\ \mathrm{{s}}$" + "\n" + r"$y$ [mm]"
                ax.set_ylabel(ylbl, fontsize=13.0)
            if r == n_rows - 1:
                ax.set_xlabel(r"$x$ [mm]", fontsize=13.5)

    fig.subplots_adjust(**margins)
    _add_top_colorbars(fig, axes, field_names, mappables, col_limits, cbar_h, cbar_gap)
    _save_fig(fig, out_prefix)


# ---------------------------------------------------------------------------
# Figure 3: NIST Validation & Blind Frequency Prediction + ASME B31.12
# ---------------------------------------------------------------------------
def _format_subdecade_logx(ax, x_lo: float, x_hi: float):
    """Use clean non-overlapping integer ticks on narrow (<1.5 decade) log-x axes."""
    if x_hi / max(x_lo, 1e-9) < 3.5:
        candidates = [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35, 40]
        ticks = [t for t in candidates if x_lo * 1.01 <= t <= x_hi * 0.99]
        if len(ticks) > 7:
            ticks = ticks[::2]
        if ticks:
            ax.set_xticks(ticks)
            fmt = ScalarFormatter()
            fmt.set_scientific(False)
            ax.xaxis.set_major_formatter(fmt)
            ax.xaxis.set_minor_formatter(NullFormatter())


def plot_fig3_nist_validation(
    sim_csvs: dict,
    nist_csv: str = None,
    R_ratio: float = 0.5,
    grade_label: str = "API 5L X52",
    calibrate_air_cycle_scale: bool = True,
    out_prefix: str = "figures/fig3_validation",
):
    """
    sim_csvs: dict like {"Air (cal.)": "path", "5.5 MPa, 1 Hz (cal.)": "path",
                         "5.5 MPa, 0.1 Hz (blind)": "path", ...}
    When `calibrate_air_cycle_scale=True`, calibrates one single cycle-jump factor N_scale
    strictly on the Air curve against the NIST/ASME in-air baseline and applies it blindly
    (zero refitting) to all H2 frequencies.
    """
    apply_pub_style()
    fig, ax = plt.subplots(figsize=(8.8, 6.4))

    extracted = {label: extract_paris_curve(path) for label, path in sim_csvs.items()}
    N_scale = 1.0
    if calibrate_air_cycle_scale:
        air_key = next((k for k in extracted if "air" in k.lower()), None)
        if air_key is not None:
            air_res = extracted[air_key]
            dK_mid = float(np.median(air_res["dK"]))
            fem_air_mid = air_res["C"] * (dK_mid ** air_res["m"])
            ref_air_mid = float(nist_air_baseline_dadN(dK_mid, R_ratio))
            if ref_air_mid > 0.0 and fem_air_mid > 0.0:
                N_scale = fem_air_mid / ref_air_mid

    all_dK = []
    print(f"--- {grade_label} Paris Summary (Air-calibrated N_scale = {N_scale:.1f} cycles/sim-cycle) ---")
    for i, (label, res) in enumerate(extracted.items()):
        dK_vals = res["dK"]
        rate_vals = res["da_dN"] / N_scale
        all_dK.extend(dK_vals.tolist())
        is_blind = "blind" in label.lower()
        color = PALETTE[i % len(PALETTE)]
        print(f"  {label:28s} | m={res['m']:.2f} | C={res['C']/N_scale:.2e} | Pi_med={res['Pi']:.2e}")
        ax.loglog(
            dK_vals, rate_vals,
            linestyle="--" if is_blind else "-",
            color=color,
            marker=MARKERS[i % len(MARKERS)],
            markerfacecolor="white" if is_blind else color,
            markeredgewidth=1.2,
            markersize=6.5,
            linewidth=2.0,
            label=label,
        )

    has_nist = False
    all_rates = []
    for res in extracted.values():
        all_rates.extend((res["da_dN"] / N_scale).tolist())

    if nist_csv and os.path.exists(nist_csv):
        exp_df = pd.read_csv(nist_csv, comment="#")
        if not exp_df.empty and {"condition", "dK", "da_dN"}.issubset(exp_df.columns):
            has_nist = True
            nist_styles = [
                ("#4D4D4D", "o"),   # Air experimental scatter
                ("#8C564B", "D"),   # 5.5 MPa 1 Hz (modern / X70)
                ("#E69F00", "v"),   # 5.5 MPa 1 Hz (vintage) / 0.1 Hz
                ("#56B4E9", "P"),
            ]
            for j, (grp, sub) in enumerate(exp_df.groupby("condition", sort=False)):
                ncol_c, nmk = nist_styles[j % len(nist_styles)]
                all_rates.extend(sub["da_dN"].astype(float).tolist())
                ax.loglog(
                    sub["dK"], sub["da_dN"],
                    linestyle="none",
                    marker=nmk,
                    markersize=5.6,
                    markerfacecolor="none" if "air" in str(grp).lower() else ncol_c,
                    markeredgecolor=ncol_c if "air" in str(grp).lower() else "#111111",
                    markeredgewidth=1.0 if "air" in str(grp).lower() else 0.65,
                    alpha=0.82,
                    label=f"NIST {grp}",
                    zorder=4,
                )

    dK_min = min(all_dK) * 0.88 if all_dK else 8.0
    dK_max = max(all_dK) * 1.15 if all_dK else 35.0
    dK_ref = np.logspace(np.log10(max(dK_min, 5.0)), np.log10(max(dK_max, dK_min * 1.35)), 100)
    air_ref = nist_air_baseline_dadN(dK_ref, R_ratio)
    asme_rate = asme_b3112_upper_bound_dadN(dK_ref, R_ratio)
    ax.loglog(dK_ref, air_ref, color="#666666", linestyle=":", linewidth=1.7, label=rf"API 5L Air ref. ($R={R_ratio}$)")
    ax.loglog(dK_ref, asme_rate, color="#111111", linestyle="-.", linewidth=2.2, label=rf"ASME B31.12 ($R={R_ratio}$)")
    ax.fill_between(dK_ref, asme_rate, asme_rate * 2.2, color="#111111", alpha=0.06)
    ax.set_xlim(dK_ref[0], dK_ref[-1])
    if has_nist and all_rates:
        r_lo = min(min(all_rates), float(np.min(air_ref)))
        r_hi = max(max(all_rates), float(np.max(asme_rate)) * 1.4)
        ax.set_ylim(r_lo * 0.38, r_hi * 1.35)

    ax.set_xlabel(r"Stress intensity factor range, $\Delta K\ [\mathrm{MPa}\sqrt{\mathrm{m}}]$", fontsize=13.0)
    ax.set_ylabel(r"Fatigue crack growth rate, $da/dN\ [\mathrm{mm/cycle}]$", fontsize=13.0)
    ax.set_title(rf"{grade_label} C(T) validation & blind frequency prediction", fontsize=13.5)
    ax.grid(True, which="both")
    _enable_minor_ticks(ax, logx=True, logy=True)
    _format_subdecade_logx(ax, float(dK_ref[0]), float(dK_ref[-1]))
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(
        loc="lower right",
        ncol=2 if has_nist else 1,
        fontsize=8.3 if has_nist else 10.0,
        columnspacing=0.9,
        handlelength=1.9,
        frameon=True,
        framealpha=0.95,
    )

    fig.tight_layout()
    _save_fig(fig, out_prefix)


# ---------------------------------------------------------------------------
# Figure 4: Universal Dimensionless Regime Map (Manuscript Section 4.3)
# ---------------------------------------------------------------------------
def plot_fig4_regime_map(
    sweep_csvs: list,
    air_csv: str,
    dK_eval: float = 18.0,
    sweep_labels: list = None,
    primary_label: str = None,
    extra_grade_sweeps: dict = None,
    out_prefix: str = "figures/fig4_regime_map",
):
    """
    Double-column 2-panel figure:
      (a) Universal collapse of normalized acceleration vs. Pi(Delta K_0) = D_L / (f * r_p^2)
          with optional multi-grade overlay (e.g., API 5L X52 + blind X70).
      (b) Crack-length a(N) trajectories across frequencies with 8-color palette & peak H2 inset.
    """
    apply_pub_style()
    air_res = extract_paris_curve(air_csv, dK_pivot=dK_eval)
    rate_air = air_res["C"] * (dK_eval ** air_res["m"])

    sweep_res = [extract_paris_curve(p, dK_pivot=dK_eval) for p in sweep_csvs]
    order = np.argsort([r["Pi"] for r in sweep_res])
    sweep_csvs = [sweep_csvs[i] for i in order]
    sweep_res = [sweep_res[i] for i in order]
    if sweep_labels:
        sweep_labels = [sweep_labels[i] for i in order]

    Pis = np.array([r["Pi"] for r in sweep_res])
    accels = np.array([eval_rate_at_dK(r, dK_eval, fallback_m=air_res["m"]) / rate_air for r in sweep_res])

    extra_series = []
    all_pis = [Pis]
    all_acc = [accels]
    if extra_grade_sweeps:
        for glbl, (g_air, g_csvs) in extra_grade_sweeps.items():
            if not (g_air and os.path.exists(g_air)):
                continue
            valid_g = [p for p in g_csvs if os.path.exists(p)]
            if not valid_g:
                continue
            ga_r = extract_paris_curve(g_air, dK_pivot=dK_eval)
            ga_rate = ga_r["C"] * (dK_eval ** ga_r["m"])
            gs_r = [extract_paris_curve(p, dK_pivot=dK_eval) for p in valid_g]
            g_ord = np.argsort([r["Pi"] for r in gs_r])
            g_pis = np.array([gs_r[i]["Pi"] for i in g_ord])
            g_acc = np.array(
                [eval_rate_at_dK(gs_r[i], dK_eval, fallback_m=ga_r["m"]) / ga_rate for i in g_ord]
            )
            extra_series.append((glbl, g_pis, g_acc))
            all_pis.append(g_pis)
            all_acc.append(g_acc)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6))

    # Panel (a): Universal Damkohler master curve (evaluated at common pivot dK_eval)
    pi_min_all = float(min(np.min(p) for p in all_pis))
    pi_max_all = float(max(np.max(p) for p in all_pis))
    acc_min_all = float(min(np.min(a) for a in all_acc))
    acc_max_all = float(max(np.max(a) for a in all_acc))
    xlo = min(pi_min_all * 0.35, 1e-2)
    xhi = max(pi_max_all * 2.8, 1e3)
    ax1.axvspan(xlo, 0.1, color="#DCEAF7", alpha=0.55, label=r"Diffusion-starved ($\Pi \ll 1$)")
    ax1.axvspan(0.1, 10.0, color="#FFF3CD", alpha=0.55, label=r"Transition ($\Pi \sim 1$)")
    ax1.axvspan(10.0, xhi, color="#FADBD8", alpha=0.45, label=r"Saturated ($\Pi \gg 1$)")
    ax1.axhline(1.0, color="#555555", linestyle=":", linewidth=1.4, label="Air baseline")

    p_lbl = primary_label or rf"API 5L X52 ($\Delta K={dK_eval:g}$)"
    ax1.semilogx(
        Pis, accels, color="#111111", marker="o", markerfacecolor="#0072B2",
        markersize=7.2, linewidth=2.0, label=p_lbl, zorder=4
    )
    for idx_e, (glbl, g_pis, g_acc) in enumerate(extra_series):
        ax1.semilogx(
            g_pis, g_acc, color="#D55E00", linestyle="none",
            marker=MARKERS[(idx_e + 3) % len(MARKERS)], markerfacecolor="#D55E00",
            markeredgecolor="#111111", markeredgewidth=0.9,
            markersize=8.2, label=glbl, zorder=5
        )
    ax1.set_xlim(xlo, xhi)
    ax1.set_ylim(bottom=min(0.85, acc_min_all * 0.85), top=acc_max_all * 1.14)
    ax1.set_xlabel(r"Dimensionless Damköhler number, $\Pi(\Delta K_0) = D_L / (f r_p^2)$", fontsize=12.5)
    ax1.set_ylabel(r"Acceleration, $(da/dN)_{\mathrm{H}_2} / (da/dN)_{\mathrm{air}}$", fontsize=12.5)
    ax1.grid(True, which="both")
    _enable_minor_ticks(ax1, logx=True, logy=False)
    ax1.tick_params(axis="both", labelsize=12)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.89), fontsize=9.2, frameon=True, framealpha=0.95)
    _panel_label(ax1, "(a)", x=0.015, y=0.975)

    # Panel (b): Crack length evolution + peak c_max inset positioned cleanly right of 0.001 Hz end
    a_max_seen = 0.0
    a_min_seen = np.inf
    axins = ax2.inset_axes([0.63, 0.56, 0.34, 0.37], zorder=6)
    axins.set_facecolor("white")
    for sp in axins.spines.values():
        sp.set_linewidth(0.9)
    for i, path in enumerate(sweep_csvs):
        df = pd.read_csv(path)
        lbl = sweep_labels[i] if sweep_labels else rf"$\Pi = {sweep_res[i]['Pi']:.1e}$"
        col = PALETTE[i % len(PALETTE)]
        a_vals = df["a_mm"].values
        a_max_seen = max(a_max_seen, float(np.max(a_vals)))
        a_min_seen = min(a_min_seen, float(np.min(a_vals)))
        ax2.plot(df["cycle"], a_vals, color=col, linewidth=2.0, label=lbl)
        axins.plot(df["cycle"], df["c_max_norm"], color=col, linewidth=1.4)

    a_span = max(a_max_seen - a_min_seen, 1.0)
    ax2.set_ylim(a_min_seen - 0.16 * a_span, a_max_seen + 0.18 * a_span)
    ax2.set_xlabel(r"Cycle number, $N$", fontsize=12.5)
    ax2.set_ylabel(r"Effective crack length, $a$ [mm]", fontsize=12.5)
    ax2.grid(True)
    _enable_minor_ticks(ax2)
    ax2.tick_params(axis="both", labelsize=12)
    ax2.legend(
        loc="lower right", ncol=2, fontsize=8.5, frameon=True, framealpha=0.96,
        columnspacing=0.9, handlelength=1.6,
    )
    _panel_label(ax2, "(b)", x=0.02, y=0.96)

    axins.set_xlabel(r"$N$", fontsize=9.0, labelpad=1.5)
    axins.set_ylabel(
        r"$c_{\max}/c_{\mathrm{env}}$", fontsize=9.0, labelpad=2.5,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0),
    )
    axins.tick_params(labelsize=8.0, length=3.0, direction="in")
    axins.grid(True, alpha=0.3)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.94, wspace=0.22)
    _save_fig(fig, out_prefix)


# ---------------------------------------------------------------------------
# Figure 5: Quantitative HEDE vs. HELP Mechanism Decomposition (Section 4.4)
# ---------------------------------------------------------------------------
def plot_fig5_hede_help(
    air_csv: str,
    ep_hede_csv: str,
    ep_hede_help_csv: str,
    elastic_hede_csv: str = None,
    dK_list=(14.0, 17.0, 20.0, 24.0),
    R_ratio: float = 0.5,
    calibrate_air_cycle_scale: bool = True,
    out_prefix: str = "figures/fig5_hede_help",
):
    """
    Double-column 2-panel figure:
      (a) Paris curves across Air, elastic_hede (optional), ep_hede, and ep_hede_help
      (b) Stacked HEDE % vs. HELP % bar chart with acceleration factors annotated
    """
    apply_pub_style()
    air_r = extract_paris_curve(air_csv)
    hede_r = extract_paris_curve(ep_hede_csv)
    tot_r = extract_paris_curve(ep_hede_help_csv)

    N_scale = 1.0
    if calibrate_air_cycle_scale:
        dK_mid = float(np.median(air_r["dK"]))
        fem_air_mid = air_r["C"] * (dK_mid ** air_r["m"])
        ref_air_mid = float(nist_air_baseline_dadN(dK_mid, R_ratio))
        if ref_air_mid > 0.0 and fem_air_mid > 0.0:
            N_scale = fem_air_mid / ref_air_mid

    hede_pcts, help_pcts, accels = [], [], []
    for dK in dK_list:
        d = decompose_hede_help(air_r, hede_r, tot_r, dK)
        hede_pcts.append(d["HEDE_percent"])
        help_pcts.append(d["HELP_percent"])
        accels.append(d["accel_factor"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5))

    # Panel (a): Paris mechanism curves (with consistent Air-calibrated physical scale)
    dK_grid = np.logspace(np.log10(min(dK_list) * 0.88), np.log10(max(dK_list) * 1.12), 80)
    r_air = (air_r["C"] * (dK_grid ** air_r["m"])) / N_scale
    r_hede = (hede_r["C"] * (dK_grid ** hede_r["m"])) / N_scale
    r_tot = (tot_r["C"] * (dK_grid ** tot_r["m"])) / N_scale

    ax1.loglog(dK_grid, r_air, color="#444444", linestyle=":", linewidth=2.0, label="Air baseline")
    ax1.loglog(air_r["dK"], air_r["da_dN"] / N_scale, "o", color="#444444", markersize=4.5, alpha=0.65)
    if elastic_hede_csv and os.path.exists(elastic_hede_csv):
        el_r = extract_paris_curve(elastic_hede_csv)
        ax1.loglog(dK_grid, (el_r["C"] * (dK_grid ** el_r["m"])) / N_scale, color="#009E73", linestyle="-.", linewidth=1.8, label=r"Elastic + HEDE")
    ax1.loglog(dK_grid, r_hede, color="#0072B2", linestyle="--", linewidth=2.1, label=r"EP + HEDE ($\xi_p = 0$)")
    ax1.loglog(hede_r["dK"], hede_r["da_dN"] / N_scale, "s", color="#0072B2", markersize=4.5, alpha=0.65)
    ax1.loglog(dK_grid, r_tot, color="#D55E00", linestyle="-", linewidth=2.2, label=r"EP + HEDE + HELP ($\xi_p > 0$)")
    ax1.loglog(tot_r["dK"], tot_r["da_dN"] / N_scale, "^", color="#D55E00", markersize=5.0, alpha=0.70)
    ax1.fill_between(dK_grid, r_air, r_hede, color="#0072B2", alpha=0.12)
    ax1.fill_between(dK_grid, r_hede, r_tot, color="#D55E00", alpha=0.14)

    ax1.set_xlabel(r"$\Delta K\ [\mathrm{MPa}\sqrt{\mathrm{m}}]$", fontsize=12.5)
    ax1.set_ylabel(r"$da/dN\ [\mathrm{mm/cycle}]$", fontsize=12.5)
    ax1.grid(True, which="both")
    _enable_minor_ticks(ax1, logx=True, logy=True)
    _format_subdecade_logx(ax1, float(dK_grid[0]), float(dK_grid[-1]))
    ax1.tick_params(axis="both", labelsize=12)
    ax1.legend(loc="lower right", fontsize=10.0, frameon=True)
    _panel_label(ax1, "(a)")

    # Panel (b): Signed diverging decomposition when HELP shields, else positive stacked bars
    x = np.arange(len(dK_list))
    w = 0.54
    has_shielding = any(v < 0.0 for v in help_pcts)
    if has_shielding:
        ax2.axhline(0.0, color="#111111", linewidth=1.1, zorder=3)
        ax2.axhline(100.0, color="#444444", linestyle="--", linewidth=1.3, label=r"Net $\mathrm{H}_2$ accel. (100%)", zorder=3)
        ax2.bar(
            x, hede_pcts, width=w, color="#0072B2", edgecolor="#1A1A1A", linewidth=0.8,
            label="HEDE decohesion driving", zorder=2,
        )
        ax2.bar(
            x, help_pcts, width=w, color="#D55E00", edgecolor="#1A1A1A", linewidth=0.8,
            label="HELP plastic shielding", zorder=2,
        )
        for xi, hp, lp, af in zip(x, hede_pcts, help_pcts, accels):
            ax2.text(xi, hp * 0.5, f"+{hp:.0f}%", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=4)
            if abs(lp) >= 16.0:
                ax2.text(xi, lp * 0.5, f"{lp:.0f}%", ha="center", va="center", color="white", fontsize=10.0, fontweight="bold", zorder=4)
            else:
                ax2.text(xi, lp - 4.0, f"{lp:.0f}%", ha="center", va="top", color="#D55E00", fontsize=10.0, fontweight="bold", zorder=4)
            ax2.text(xi, hp + 4.5, rf"$\times${af:.1f}", ha="center", va="bottom", color="#222222", fontsize=10.5, fontweight="bold", zorder=4)
        y_lo = min(help_pcts) - 22.0
        y_hi = max(hede_pcts) + 46.0
        ax2.set_ylim(y_lo, y_hi)
        ax2.set_ylabel(r"Signed share of net $\mathrm{H}_2$ acceleration [%]", fontsize=12.0)
        ax2.legend(loc="upper right", ncol=1, fontsize=9.2, frameon=True, framealpha=0.95)
    else:
        hede_bar = np.clip(hede_pcts, 0.0, 100.0)
        help_bar = np.clip(help_pcts, 0.0, 100.0)
        ax2.bar(x, hede_bar, width=w, color="#0072B2", edgecolor="#1A1A1A", linewidth=0.8, label="HEDE contribution")
        ax2.bar(x, help_bar, width=w, bottom=hede_bar, color="#D55E00", edgecolor="#1A1A1A", linewidth=0.8, label="HELP contribution")
        for xi, hp, lp, af in zip(x, hede_bar, help_bar, accels):
            if hp >= 12:
                ax2.text(xi, hp / 2.0, f"{hp:.0f}%", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
            if lp >= 12:
                ax2.text(xi, hp + lp / 2.0, f"{lp:.0f}%", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
            ax2.text(xi, max(hp + lp, 100.0) + 2.0, rf"$\times${af:.1f}", ha="center", va="bottom", color="#222222", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0, 118)
        ax2.set_ylabel(r"Share of $\mathrm{H}_2$ acceleration [%]", fontsize=12.5)
        ax2.legend(loc="upper right", ncol=2, fontsize=10.0, frameon=True)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{k:g}" for k in dK_list])
    ax2.set_xlabel(r"$\Delta K\ [\mathrm{MPa}\sqrt{\mathrm{m}}]$", fontsize=12.5)
    ax2.grid(True, axis="y")
    ax2.tick_params(axis="both", labelsize=12)
    _panel_label(ax2, "(b)")

    fig.tight_layout()
    _save_fig(fig, out_prefix)


# ---------------------------------------------------------------------------
# Figure 6: Physics-Derived Modified Paris' Law (Section 4.3, Eqs. 15-16)
# ---------------------------------------------------------------------------
def plot_fig6_modified_paris(
    sweep_csvs: list,
    air_csv: str,
    dK_pivot: float = 18.0,
    R_ratio: float = 0.5,
    calibrate_air_cycle_scale: bool = True,
    anchor_to_air: bool = True,
    out_prefix: str = "figures/fig6_modified_paris",
):
    apply_pub_style()
    air_r = extract_paris_curve(air_csv, dK_pivot=dK_pivot)
    sweep_r = [extract_paris_curve(p, dK_pivot=dK_pivot) for p in sweep_csvs]

    N_scale = 1.0
    if calibrate_air_cycle_scale:
        dK_mid = float(np.median(air_r["dK"]))
        fem_air_mid = air_r["C"] * (dK_mid ** air_r["m"])
        ref_air_mid = float(nist_air_baseline_dadN(dK_mid, R_ratio))
        if ref_air_mid > 0.0 and fem_air_mid > 0.0:
            N_scale = fem_air_mid / ref_air_mid

    scaled_sweep = [{**r, "C": r["C"] / N_scale} for r in sweep_r]
    fit = fit_modified_paris_law(
        scaled_sweep, air_r["C"] / N_scale, air_r["m"],
        dK_pivot=dK_pivot, anchor_to_air=anchor_to_air,
    )

    Pis = np.array([r["Pi"] for r in scaled_sweep])
    log_Cpivs = np.array(
        [np.log10(eval_rate_at_dK(r, dK_pivot, fallback_m=air_r["m"])) for r in scaled_sweep],
        dtype=float,
    )
    m_vals = np.array([r["m"] for r in scaled_sweep])
    wide_mask = np.array(fit.get("m_wide_mask", [True] * len(Pis)), dtype=bool)
    Pi_grid = np.logspace(np.log10(min(Pis) * 0.4), np.log10(max(Pis) * 2.5), 250)

    log_Cpiv_air = fit["log10_C_piv_air"]
    log_Cpiv_lo = fit.get("log10_C_piv_lo", log_Cpiv_air)
    m_lo = fit.get("m_lo", fit["m_air"])
    dC_sat, Pi_c_C, k_C = fit["C_sigmoid_params"]
    r2_C = fit.get("r2_C", 1.0)
    r2_m = fit.get("r2_m", 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5))

    # Panel (a): Pivoted log10 C_piv(Pi) at Delta K_0
    ax1.axhline(log_Cpiv_air, color="#777777", linestyle=":", linewidth=1.4, label="Air baseline")
    if abs(log_Cpiv_lo - log_Cpiv_air) > 0.05:
        ax1.axhline(log_Cpiv_lo, color="#56B4E9", linestyle=":", linewidth=1.3, label=r"High-$f$ limit ($\Pi \to 0$)")
    ax1.axhline(log_Cpiv_lo + dC_sat, color="#777777", linestyle="--", linewidth=1.3, label=r"Saturated ($\Pi \to \infty$)")
    ax1.axvline(Pi_c_C, color="#009E73", linestyle="-.", linewidth=1.3, alpha=0.8)
    ax1.semilogx(Pis, log_Cpivs, "o", color="#111111", markersize=7.0, label="Phase-field FEM")
    c_curve = sigmoid_paris(Pi_grid, log_Cpiv_lo, *fit["C_sigmoid_params"])
    ax1.semilogx(Pi_grid, c_curve, color="#D55E00", linewidth=2.2, label=rf"Modified Paris ($R^2={r2_C:.3f}$)")
    c_lo = min(float(np.min(log_Cpivs)), log_Cpiv_air, float(np.min(c_curve)))
    c_hi = max(float(np.max(log_Cpivs)), log_Cpiv_lo + dC_sat, float(np.max(c_curve)))
    c_pad = max(0.10 * (c_hi - c_lo), 0.08)
    ax1.set_xlim(Pi_grid[0], Pi_grid[-1])
    ax1.set_ylim(c_lo - c_pad, c_hi + c_pad)
    ax1.set_xlabel(r"Dimensionless number, $\Pi(\Delta K_0) = D_L / (f r_p^2)$", fontsize=12.5)
    ax1.set_ylabel(rf"$\log_{{10}} C_{{\mathrm{{piv}}}}(\Pi)\ [\mathrm{{mm/cyc\ at\ }}\Delta K_0={dK_pivot:g}]$", fontsize=12.0)
    ax1.grid(True, which="both")
    _enable_minor_ticks(ax1, logx=True, logy=False)
    ax1.tick_params(axis="both", labelsize=12)
    ax1.legend(loc="lower right", fontsize=9.5, frameon=True, framealpha=0.95)
    _panel_label(ax1, "(a)")

    # Panel (b): m_eff(Pi) — chain-rule transition trough or monotonic Hill sigmoid
    Pis_m = Pis[wide_mask]
    m_vals_m = m_vals[wide_mask]
    if fit.get("m_model") == "chain_rule" and fit.get("m_chain_params"):
        dm_sat_m, n_eff_m = fit["m_chain_params"]
        m_curve = m_eff_chain_rule(Pi_grid, m_lo, dm_sat_m, n_eff_m, dC_sat, Pi_c_C, k_C)
        Pi_vline = Pi_c_C
        m_fit_lbl = rf"Chain-rule model ($R^2={r2_m:.3f}$)"
    else:
        dm_sat_m, Pi_vline, _ = fit["m_sigmoid_params"]
        m_curve = sigmoid_paris(Pi_grid, m_lo, *fit["m_sigmoid_params"])
        m_fit_lbl = rf"Modified Paris ($R^2={r2_m:.3f}$)"

    ax2.axhline(fit["m_air"], color="#777777", linestyle=":", linewidth=1.4, label="Air baseline")
    ax2.axhline(m_lo + dm_sat_m, color="#777777", linestyle="--", linewidth=1.3, label=r"Saturated ($\Pi \to \infty$)")
    ax2.axvline(Pi_vline, color="#009E73", linestyle="-.", linewidth=1.3, alpha=0.8)
    ax2.semilogx(Pis_m, m_vals_m, "s", color="#111111", markersize=7.0, label="Phase-field FEM")
    ax2.semilogx(Pi_grid, m_curve, color="#0072B2", linewidth=2.2, label=m_fit_lbl)
    m_min_v = min(float(np.min(m_vals_m)), fit["m_air"], float(np.min(m_curve)))
    m_max_v = max(float(np.max(m_vals_m)), fit["m_air"], m_lo + dm_sat_m, float(np.max(m_curve)))
    m_span = max(m_max_v - m_min_v, 0.5)
    ax2.set_xlim(Pi_grid[0], Pi_grid[-1])
    ax2.set_ylim(max(0.0, m_min_v - 0.22 * m_span), m_max_v + 0.42 * m_span)
    ax2.set_xlabel(r"Dimensionless number, $\Pi(\Delta K_0) = D_L / (f r_p^2)$", fontsize=12.5)
    ax2.set_ylabel(r"Paris exponent, $m_{\mathrm{eff}}(\Pi)$", fontsize=12.5)
    ax2.grid(True, which="both")
    _enable_minor_ticks(ax2, logx=True, logy=False)
    ax2.tick_params(axis="both", labelsize=12)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.95)
    _panel_label(ax2, "(b)")

    fig.tight_layout()
    _save_fig(fig, out_prefix)
    return fit
