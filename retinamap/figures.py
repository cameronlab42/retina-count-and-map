"""
Drawing helpers shared by the app and the Summary PDF.

Each draw_* function draws into a matplotlib Figure or SubFigure (it adds its own axes), so the same
code makes the on-screen plots, single-panel exports and the panels of the summary.
"""
from __future__ import annotations

import datetime
import math
import os

import numpy as np

from . import density as D
from . import __version__

TEAR_COLS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c",
             "#008080", "#9a6324", "#800000", "#808000", "#000075"]


def mplcol(c):
    import matplotlib.colors as mc
    c = str(c).strip()
    if mc.is_color_like(c):
        return c
    c2 = c.lower().rstrip("0123456789")
    return c2 if mc.is_color_like(c2) else "orange"


def _axes(fig, title=None):
    top = 0.90 if title else 0.97
    ax = fig.add_axes([0.03, 0.03, 0.94, top - 0.03])
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=12, fontweight="bold")
    return ax


def _scalebar_px(ax, P, scale, colour="black", fs=10, lw=3.0, mirror=None):
    """Scale bar under the outline (bottom right as displayed), for plots in folder pixel coordinates.
    mirror: the object carrying LRflip / DVflip when the view is mirrored with D.mirror_axes."""
    if not scale:
        return
    lr = bool(getattr(mirror, "LRflip", False))
    dv = bool(getattr(mirror, "DVflip", False))
    span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
    L_um = D.nice_length(0.2 * span * scale)
    L = L_um / scale
    x1 = P[:, 0].min() if lr else P[:, 0].max()
    xa, xb = (x1, x1 + L) if lr else (x1 - L, x1)
    y1 = P[:, 1].max() + 0.03 * span if dv else P[:, 1].min() - 0.03 * span
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=4, foreground="white")]
    ax.plot([xa, xb], [y1, y1], color=colour, lw=lw, solid_capstyle="butt", path_effects=halo)
    ax.text((xa + xb) / 2, y1 + (0.01 if dv else -0.01) * span, D.scalebar_label(L_um), ha="center", va="top",
            color=colour, fontsize=fs, path_effects=[pe.withStroke(linewidth=3, foreground="white")])


def _limits(ax, P, pad=0.06, mirror=None):
    span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
    dv = bool(getattr(mirror, "DVflip", False))
    lo, hi = (pad, 1.6 * pad) if dv else (1.6 * pad, pad)
    ax.set_xlim(P[:, 0].min() - pad * span, P[:, 0].max() + pad * span)
    ax.set_ylim(P[:, 1].min() - lo * span, P[:, 1].max() + hi * span)
    D.mirror_axes(ax, mirror)


def draw_image_outline(fig, ds, img, groups=(), tears=False, title=None, cell_size=2.5, legend=True):
    """The flat-mount image with the contour, optionally with cells of the named groups and the tears."""
    ax = _axes(fig, title)
    ol = ds.ol
    if img is not None:
        arr, W, H = img
        ax.imshow(arr, extent=[0, W, ds.offset - H, ds.offset], origin="upper",
                  cmap="gray" if arr.ndim == 2 else None, interpolation="bilinear")
    P = ol.P
    b = np.where(ol.gf >= 0)[0]
    dd = ol.gf[b]
    xs = np.c_[P[b, 0], P[dd, 0], np.full(len(b), np.nan)].ravel()
    ys = np.c_[P[b, 1], P[dd, 1], np.full(len(b), np.nan)].ravel()
    ax.plot(xs, ys, color="#ffcc00" if img is not None else "black", lw=1.2)
    handles = []
    for name, col, pts in ds.groups:
        if name in groups and len(pts):
            h, = ax.plot(pts[:, 0], pts[:, 1], ".", color=mplcol(col), ms=cell_size, alpha=0.9,
                         label="%s (%d)" % (name, len(pts)))
            handles.append(h)
    if tears:
        for k, (V0, VB, VF) in enumerate(ol.tears):
            c = TEAR_COLS[k % len(TEAR_COLS)]
            ax.plot(P[[VB, V0, VF], 0], P[[VB, V0, VF], 1], color=c, lw=1.5)
    if handles and legend:
        ax.legend(handles=handles, loc="lower left", fontsize=8, markerscale=4, framealpha=0.8)
    _scalebar_px(ax, P, ds.scale, mirror=ol)
    _limits(ax, P, mirror=ol)
    return ax


def warp_image_polar(rec, img, size=1000, pad=1.0):
    """Warp the flat-mount picture onto the reconstructed retina in the polar (circle) view.

    Every output pixel is traced back the same way the cells are placed, so the picture and the cell
    markers stay together: the pixel's point on the sphere is found in the reconstructed mesh, its
    position inside that triangle is taken on the sphere (the inverse of the barycentric placement of
    cells in Retistruct's mapping), and the flat-mount position at the same barycentric coordinates is
    sampled. (Interpolating linearly in the projected plane instead pushes cells outward relative to the
    picture, by several µm in large triangles.) img is (array, W, H) as from load_display_image; size is
    the output width/height in pixels. Returns (RGBA uint8 array, extent [x0, x1, y0, y1]) with
    transparent pixels outside the tissue, or None if there is no picture."""
    if img is None:
        return None
    arr, W, H = img
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = a.astype(float)
        hi = np.nanpercentile(a, 99.9) or 1.0
        a = np.clip(a / hi * 255, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
    ah, aw = a.shape[:2]
    rm = 2 * math.sin((rec.phi0 + math.pi / 2) / 2) * pad
    n = int(size)
    px = 2 * rm / n
    out = np.zeros((n, n, 4), np.uint8)
    P = np.asarray(rec.mesh_P, float)
    T = np.asarray(rec.mesh_T, int)
    U = D.unitvec(rec.mesh_phi, rec.mesh_lam)
    # per-triangle inverse of the matrix whose columns are the three vertex unit vectors
    Mt = np.transpose(U[T], (0, 2, 1))
    det = np.linalg.det(Mt)
    good_t = np.isfinite(det) & (np.abs(det) > 1e-12)
    Minv = np.zeros_like(Mt)
    Minv[good_t] = np.linalg.inv(Mt[good_t])
    loc = D.SphereMeshLocator(rec)
    xs = -rm + (np.arange(n) + 0.5) * px
    step = max(1, 400000 // n)
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        ys = rm - (np.arange(i0, i1) + 0.5) * px
        X, Y = np.meshgrid(xs, ys)
        rho = np.hypot(X, Y)
        inside = rho <= rm * (1 + 1e-9)
        x, y = X[inside], Y[inside]
        if not len(x):
            continue
        idx = np.asarray(loc.finder(x, y), int) if loc.finder is not None else np.full(len(x), -1)
        ok = idx >= 0
        ok[ok] = good_t[idx[ok]]
        if not ok.any():
            continue
        xo, yo, io = x[ok], y[ok], idx[ok]
        psi = 2 * np.arcsin(np.clip(np.hypot(xo, yo) / 2, 0, 1))
        V = D.unitvec(psi - math.pi / 2, np.arctan2(yo, xo))
        b = np.einsum("nij,nj->ni", Minv[io], V)
        b = b / b.sum(axis=1, keepdims=True)
        Tk = T[io]
        fx = np.sum(b * P[Tk, 0], axis=1)
        fy = np.sum(b * P[Tk, 1], axis=1)
        col = np.clip((fx / W * aw).astype(int), 0, aw - 1)
        row = np.clip(((rec.offset - fy) / H * ah).astype(int), 0, ah - 1)
        ii, jj = np.where(inside)
        out[i0 + ii[ok], jj[ok]] = a[row, col]
    return out, [-rm, rm, -rm, rm]


def load_full_image(folder):
    """The chosen picture (image.png unless another was chosen) at full resolution as (array, W, H), or None."""
    from .folder import picture_file
    f = picture_file(folder)
    if not os.path.exists(f):
        return None
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from .folder import image_size
    ref = image_size(folder)
    with Image.open(f) as im:
        if im.mode not in ("RGB", "L", "RGBA"):
            im = im.convert("RGB")
        if ref is not None and im.size != tuple(ref):     # another picture of the same framing, other size
            im = im.resize(tuple(ref), Image.LANCZOS)
        arr = np.asarray(im)
    return arr, arr.shape[1], arr.shape[0]


def save_warped_image(path, rec, img, size=None, background=None):
    """Write the picture warped onto the reconstructed retina (polar view) as a PNG with no axes.

    size defaults to the flat-mount's own resolution (the larger image side, at most 8000 px). Outside the
    retina is transparent unless background (e.g. "white", "black") is given. Returns the pixel size."""
    from PIL import Image
    if size is None:
        size = min(max(img[1], img[2]), 8000)
    out, _ = warp_image_polar(rec, img, size)
    im = Image.fromarray(out, "RGBA")
    if background:
        import matplotlib.colors as mc
        bg = Image.new("RGBA", im.size, tuple(int(255 * c) for c in mc.to_rgba(background)))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
    im.save(path)
    return size


def draw_recon_polar(fig, rec, grid=True, cells=True, tears=True, mesh=False, title=None, groups=None,
                     cell_size=2.5, cell_alpha=0.8, colours=None, tear_lw=2.0, label_size=13, grid_alpha=1.0,
                     sb=False, sb_fs=10, sb_lw=3.0, warped=None, grid_step=15, grid_labels=True, sizes=None,
                     grid_col=None):
    """Retistruct-style polar plot of the reconstructed retina.

    groups: names of cell groups to show (None = all); colours: {group name: colour} overriding the saved colours;
    sizes: {group name: marker size} overriding cell_size; grid_col: one colour for the grid (None = automatic).
    warped: (RGBA array, extent) from warp_image_polar to show the picture on the reconstructed retina."""
    ax = _axes(fig, title)
    th = np.linspace(0, 2 * math.pi, 400)
    rm = 2 * math.sin((rec.phi0 + math.pi / 2) / 2)
    if warped is not None:
        ax.imshow(warped[0], extent=warped[1], origin="upper", interpolation="bilinear", zorder=0)
    if mesh:
        x, y = D.polar_xy(rec.sph_phi, rec.sph_lam)
        ax.triplot(x, y, rec.sph_T, color="#bbb", lw=0.4)
    if grid:
        gc = ("#ffffff", "#dddddd") if warped is not None else ("#555", "#999")
        if grid_col:
            gc = (mplcol(grid_col), mplcol(grid_col))
        step = float(grid_step)
        for ph in np.arange(-90 + step, 90, step):
            rr = 2 * math.sin((math.radians(ph) + math.pi / 2) / 2)
            if rr < rm:
                ax.plot(rr * np.cos(th), rr * np.sin(th), color=gc[1] if (ph + 90) % 45 else gc[0],
                        lw=0.6 if (ph + 90) % 45 else 1.0, alpha=grid_alpha)
        for la in np.arange(0, 360, step):
            a = math.radians(la)
            ax.plot([0, rm * math.cos(a)], [0, rm * math.sin(a)], color=gc[1] if la % 45 else gc[0],
                    lw=0.6 if la % 45 else 1.0, alpha=grid_alpha)
        if grid_labels:
            D.polar_grid_labels(ax, rm, step, col="#333", fs=8)
    ax.plot(rm * np.cos(th), rm * np.sin(th), color="black", lw=1.5)
    if tears:
        for k, (sp_, sl_) in enumerate(rec.seams):
            x, y = D.polar_xy(sp_, sl_)
            ax.plot(x, y, color=TEAR_COLS[k % len(TEAR_COLS)], lw=tear_lw)
    if cells:
        for g in rec.groups:
            if groups is not None and g["name"] not in groups:
                continue
            ok = np.isfinite(g["phi"])
            x, y = D.polar_xy(g["phi"][ok], g["lam"][ok])
            col = (colours or {}).get(g["name"]) or g["colour"]
            ax.plot(x, y, ".", color=mplcol(col), ms=(sizes or {}).get(g["name"]) or cell_size, alpha=cell_alpha,
                    label=g["name"], mew=0)
    nas = math.pi if rec.side == "Left" else 0.0
    for lab, a in (("N", nas), ("D", math.pi / 2), ("T", nas + math.pi), ("V", 3 * math.pi / 2)):
        ax.text(1.08 * rm * math.cos(a), 1.08 * rm * math.sin(a), lab, fontweight="bold", ha="center",
                va="center", fontsize=label_size)
    ax.set_xlim(-1.18 * rm, 1.18 * rm)
    ax.set_ylim(-1.18 * rm, 1.18 * rm)
    if sb and getattr(rec, "scale", None) and rec.R > 0:
        L = D.nice_length(0.25 * rm * rec.R)
        Lp = L / rec.R
        x1, y1 = 1.10 * rm, -1.08 * rm
        ax.plot([x1 - Lp, x1], [y1, y1], color="black", lw=sb_lw, solid_capstyle="butt", clip_on=False)
        ax.text(x1 - Lp / 2, y1 + 0.03 * rm, D.scalebar_label(L), ha="center", va="bottom", fontsize=sb_fs)
    return ax


def draw_recon_flat(fig, rec, img=None, grid=True, cells=True, mesh=False, title=None, groups=None,
                    cell_size=2.0, cell_alpha=0.7, colours=None, grid_alpha=1.0, sb=True, sb_fs=10, sb_lw=3.0,
                    outline_lw=1.2, grid_step=15, sizes=None, grid_col=None, dorsal_up=False):
    """The flat-mount with Retistruct's latitude (red) and longitude (blue) lines. Pass img=None to leave out
    the picture. dorsal_up: turn the whole view (picture, outline, grid, cells) so that dorsal is at the top
    (a mirrored image is then shown mirrored left-right, dorsal still up)."""
    ax = _axes(fig, title)
    P, T = rec.mesh_P, rec.mesh_T
    fn = None
    if dorsal_up:
        sc = rec.scale or 1.0
        fn_um, Mu, _ = D.flat_transform(rec, True, bool(getattr(rec, "LRflip", False)),
                                        bool(getattr(rec, "DVflip", False)))
        if fn_um is not None:                         # the matrix is in um: convert to folder pixels
            S, Si = np.diag([sc, sc, 1.0]), np.diag([1 / sc, 1 / sc, 1.0])
            Mp = Si @ Mu @ S

            def fn(Q):
                Q = np.asarray(Q, float)[:, :2]
                return Q @ Mp[:2, :2].T + Mp[:2, 2]
    if img is not None:
        arr, W, H = img
        im = ax.imshow(arr, extent=[0, W, rec.offset - H, rec.offset], origin="upper",
                       cmap="gray" if arr.ndim == 2 else None)
        if fn is not None:
            from matplotlib.transforms import Affine2D
            im.set_transform(Affine2D(Mp) + ax.transData)
    if fn is not None:
        P = fn(P)
    if mesh:
        ax.triplot(P[:, 0], P[:, 1], T, color="#bbb", lw=0.4)
    O = rec.tears_P[rec.boundary]
    if fn is not None:
        O = fn(O)
    ax.plot(np.r_[O[:, 0], O[:1, 0]], np.r_[O[:, 1], O[:1, 1]], color="black", lw=outline_lw)
    if grid:
        import matplotlib.tri as mtri
        trg = mtri.Triangulation(P[:, 0], P[:, 1], T)
        lat = np.degrees(rec.mesh_phi)
        c_lat, c_lon = (mplcol(grid_col), mplcol(grid_col)) if grid_col else ("#c00", "#06c")
        ax.tricontour(trg, lat, levels=np.arange(-90 + float(grid_step), 90, float(grid_step)), colors=c_lat, linewidths=0.7, linestyles="solid",
                      alpha=grid_alpha)
        lam = rec.mesh_lam
        for la in np.arange(0, 180, float(grid_step)):
            a = math.radians(la)
            f = np.cos(rec.mesh_phi) * (np.sin(lam) * math.cos(a) - np.cos(lam) * math.sin(a))
            ax.tricontour(trg, f, levels=[0], colors=c_lon, linewidths=0.7, linestyles="solid", alpha=grid_alpha)
    if cells:
        for g in rec.groups:
            if groups is not None and g["name"] not in groups:
                continue
            if len(g["flat"]):
                col = (colours or {}).get(g["name"]) or g["colour"]
                F = fn(g["flat"]) if fn is not None else g["flat"]
                ax.plot(F[:, 0], F[:, 1], ".", color=mplcol(col),
                        ms=(sizes or {}).get(g["name"]) or cell_size, alpha=cell_alpha, mew=0)
    mir = None if fn is not None else rec
    _limits(ax, O, mirror=mir)
    if sb:
        _scalebar_px(ax, O, rec.scale, fs=sb_fs, lw=sb_lw, mirror=mir)
    return ax


def heat_underlay(img, rec, dm):
    if img is None or rec.scale is None:
        return None
    arr, W, H = img
    sc = rec.scale
    return (arr, [0, W * sc, (rec.offset - H) * sc, rec.offset * sc], dm.get("rot"))


def compute_heatmaps(rec, group_index, bw=300, rim=75, grid=160, circle_method="strain", dorsal_up=True):
    """Return (circle density map, wholemount density map) for one cell group."""
    if circle_method == "sphere":
        dpol = D.sphere_map(rec, group_index, bw, grid, rim)
    else:
        dpol = D.strain_corrected_map(rec, group_index, bw, grid, rim)
    fn, M, dorsal = D.flat_transform(rec, dorsal_up, bool(getattr(rec, "LRflip", False)),
                                     bool(getattr(rec, "DVflip", False)))
    dflat = D.flat_density_map(rec, group_index, bw, grid, rim, rotate=fn)
    dflat["dorsal"] = dorsal
    dflat["rot"] = M if fn is not None else None
    return dpol, dflat


def write_summary_pdf(path, ds, rec, img, roi_groups, heat_group, heat_opts=None, bw=300, rim=75, grid=160,
                      circle_method="strain", dorsal_up=True, underlay=True, report=print):
    """Summary PDF: page 1 has all six panels, then one page per panel.

    1 image + contour, 2 image + chosen ROIs, 3 Retistruct wholemount with grid, 4 Retistruct circle with
    grid, 5 wholemount heatmap, 6 circle heatmap (for the cell group heat_group)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages

    names = [g["name"] for g in rec.groups if len(g["phi"])]
    if not names:
        return _write_image_summary_pdf(path, ds, rec, img, report)
    names = [g["name"] for g in rec.groups]
    gi = names.index(heat_group) if heat_group in names else 0
    report("Computing heatmaps for the summary...")
    dpol, dflat = compute_heatmaps(rec, gi, bw, rim, grid, circle_method, dorsal_up)
    o = dict(heat_opts or {})
    o.setdefault("title", "")
    o["bg"] = "white" if o.get("bg") == "transparent" else o.get("bg", "white")
    o_flat = dict(o)
    if underlay:
        o_flat["underlay"] = heat_underlay(img, rec, dflat)
    meth = {"strain": "strain-corrected", "sphere": "uncorrected"}.get(circle_method, circle_method)
    gname = names[gi] if names else ""
    panels = [
        ("1. Image + contour", lambda f, t: draw_image_outline(f, ds, img, (), False, t)),
        ("2. Image + cells (%s)" % (", ".join(roi_groups) or "none"),
         lambda f, t: draw_image_outline(f, ds, img, tuple(roi_groups), False, t)),
        ("3. Retistruct wholemount with grid + cells", lambda f, t: draw_recon_flat(f, rec, img, True, True, False, t, groups=list(roi_groups), cell_size=4, cell_alpha=0.95)),
        ("4. Retistruct circle with grid + cells", lambda f, t: draw_recon_polar(f, rec, True, True, False, False, t, groups=list(roi_groups), cell_size=4, cell_alpha=0.95)),
        ("5. Wholemount heatmap: %s" % gname, lambda f, t: _heat_panel(f, dflat, rec, o_flat, t)),
        ("6. Circle heatmap (%s): %s" % (meth, gname), lambda f, t: _heat_panel(f, dpol, rec, o, t)),
    ]
    st_pol = D.density_stats(dpol)
    st_flat = D.density_stats(dflat)
    info = [
        "Folder: %s" % ds.folder,
        "Made %s with RetinaMap %s (port of Retistruct; cite Sterratt et al. 2013, PLoS Comput Biol 9:e1002921)"
        % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), __version__),
        "Scale %s   |   Rim %.4g° from pole (phi0 %.4g°)   |   Eye %s%s   |   Tears %d   |   Radius %.0f µm"
        % ("%.4g µm/px" % rec.scale if rec.scale else "none", math.degrees(rec.phi0) + 90, math.degrees(rec.phi0),
           rec.side, ", mirrored L-R" if getattr(rec, "LRflip", False) else (", DV flipped" if rec.DVflip else ""),
           len(ds.ol.tears), rec.R),
        "Deformation eL %.4f   |   Flipped triangles %d   |   Cells: %s"
        % (math.sqrt(rec.E_l), rec.nflip, ", ".join("%s %d" % (g["name"], len(g["phi"])) for g in rec.groups)),
        "Heatmaps (%s): smoothing %g µm, rim exclusion %g µm. Circle: %d cells in %.2f mm², mean %.0f cells/mm² "
        "(smoothed %.0f to %.0f). Wholemount: %d cells in %.2f mm², mean %.0f cells/mm²."
        % (gname, bw, rim, dpol["n_in"], dpol["area_mm2"], st_pol["mean"], st_pol["min"], st_pol["max"],
           dflat["n_in"], dflat["area_mm2"], st_flat["mean"]),
    ]
    report("Writing %s..." % os.path.basename(path))
    with PdfPages(path) as pdf:
        fig = Figure(figsize=(16.5, 11.7))  # A3 landscape: room for six panels
        head, bodyf = fig.subfigures(2, 1, height_ratios=[0.13, 0.87])
        head.text(0.5, 0.92, "RetinaMap summary: %s" % os.path.basename(os.path.normpath(ds.folder)),
                  ha="center", va="top", fontsize=16, fontweight="bold")
        head.text(0.01, 0.62, "\n".join(info), ha="left", va="top", fontsize=8.5, family="monospace")
        subs = np.ravel(bodyf.subfigures(2, 3, wspace=0.02, hspace=0.03))
        for sf, (t, fn) in zip(subs, panels):
            try:
                fn(sf, t)
            except Exception as e:
                sf.text(0.5, 0.5, "%s\n\ncould not be drawn:\n%s" % (t, e), ha="center", va="center")
        pdf.savefig(fig)
        for t, fn in panels:
            fig = Figure(figsize=(11.7, 8.3))
            try:
                fn(fig, t)
            except Exception as e:
                fig.text(0.5, 0.5, "%s\n\ncould not be drawn:\n%s" % (t, e), ha="center", va="center")
            pdf.savefig(fig)
        d = pdf.infodict()
        d["Title"] = "RetinaMap summary"
        d["Creator"] = "RetinaMap %s" % __version__
    return path


def _summary_info(ds, rec):
    return [
        "Folder: %s" % ds.folder,
        "Made %s with RetinaMap %s (port of Retistruct; cite Sterratt et al. 2013, PLoS Comput Biol 9:e1002921)"
        % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), __version__),
        "Scale %s   |   Rim %.4g° from pole (phi0 %.4g°)   |   Eye %s%s   |   Tears %d   |   Radius %.0f %s"
        % ("%.4g µm/px" % rec.scale if rec.scale else "none", math.degrees(rec.phi0) + 90, math.degrees(rec.phi0),
           rec.side, ", mirrored L-R" if getattr(rec, "LRflip", False) else (", DV flipped" if rec.DVflip else ""),
           len(ds.ol.tears), rec.R, "µm" if rec.scale else "px"),
        "Deformation eL %.4f   |   Flipped triangles %d" % (math.sqrt(rec.E_l), rec.nflip),
    ]


def _write_image_summary_pdf(path, ds, rec, img, report=print):
    """Summary for a folder with a picture and no cells: overview page of four panels, then one page each."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    report("Warping the picture for the summary...")
    warped = warp_image_polar(rec, img, 2000) if img is not None else None
    panels = [
        ("1. Image + contour", lambda f, t: draw_image_outline(f, ds, img, (), False, t)),
        ("2. Retistruct wholemount with grid", lambda f, t: draw_recon_flat(f, rec, img, True, False, False, t)),
        ("3. Reconstructed picture with grid",
         lambda f, t: draw_recon_polar(f, rec, True, False, False, False, t, warped=warped, grid_alpha=0.5)),
        ("4. Reconstructed picture",
         lambda f, t: draw_recon_polar(f, rec, False, False, False, False, t, warped=warped)),
    ]
    report("Writing %s..." % os.path.basename(path))
    with PdfPages(path) as pdf:
        fig = Figure(figsize=(11.7, 13.0))
        head, bodyf = fig.subfigures(2, 1, height_ratios=[0.09, 0.91])
        head.text(0.5, 0.92, "RetinaMap summary: %s" % os.path.basename(os.path.normpath(ds.folder)),
                  ha="center", va="top", fontsize=16, fontweight="bold")
        head.text(0.01, 0.55, "\n".join(_summary_info(ds, rec)), ha="left", va="top", fontsize=8, family="monospace")
        subs = np.ravel(bodyf.subfigures(2, 2, wspace=0.02, hspace=0.03))
        for sf, (t, fn) in zip(subs, panels):
            try:
                fn(sf, t)
            except Exception as e:
                sf.text(0.5, 0.5, "%s\n\ncould not be drawn:\n%s" % (t, e), ha="center", va="center")
        pdf.savefig(fig)
        for t, fn in panels:
            fig = Figure(figsize=(11.7, 8.3))
            try:
                fn(fig, t)
            except Exception as e:
                fig.text(0.5, 0.5, "%s\n\ncould not be drawn:\n%s" % (t, e), ha="center", va="center")
            pdf.savefig(fig)
        d = pdf.infodict()
        d["Title"] = "RetinaMap summary"
        d["Creator"] = "RetinaMap %s" % __version__
    return path


def _heat_panel(fig, dm, rec, o, title):
    oo = dict(o)
    oo["title"] = title
    D.draw_map(fig, dm, rec, oo)
