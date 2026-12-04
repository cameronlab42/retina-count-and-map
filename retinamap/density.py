"""
Cell-density heatmaps (cells/mm^2) from a reconstruction. A Python port of the retina
density heatmap Shiny app (app.R), with the November 2026 fixes (outline Y flip about the
image height, scale.csv applied to flat areas) built in: everything here works in one
coordinate frame, so the flip cannot go wrong.

Three methods:
  "strain"  smoothing on the reconstructed sphere; each cell weighted by the local area change of
            the reconstruction (sphere area / flat area of its mesh triangle), kernel mass counted only
            where tissue maps (recommended).
  "sphere"  smoothing on the reconstructed sphere, no correction (density of the reconstruction).
  "flat"    smoothing on the flat-mounted tissue as imaged (wholemount view), edge corrected;
            the rim exclusion trims only the true retinal margin, never the cut edges.
"""
from __future__ import annotations

import math
import numpy as np

from .reconstruct import sph2cart, _bary


def unitvec(phi, lam):
    return sph2cart(phi, lam, 1.0)


def polar_xy(phi, lam):
    """Azimuthal equal-area projection used by Retistruct's polar plots."""
    rho = 2 * np.sin((np.asarray(phi) + math.pi / 2) / 2)
    return rho * np.cos(lam), rho * np.sin(lam)


def polar_grid_labels(ax, rm, step, col="#555", fs=8, alpha=1.0, lam_deg=67.5):
    """Label the latitude rings of a polar plot with their angle from the pole (30°, 60°, ...)."""
    import matplotlib.patheffects as pe
    a = math.radians(lam_deg)
    for ang in np.arange(step, 180, step):
        rr = 2 * math.sin(math.radians(ang) / 2)
        if rr < rm * 0.999:
            ax.text(rr * math.cos(a), rr * math.sin(a), "%g°" % ang, color=col, fontsize=fs, alpha=alpha,
                    ha="center", va="center", zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])


def mirror_axes(ax, obj):
    """Show a wholemount (flat-mount) view mirrored when the Mark up mirror setting is on:
    left-right mirror flips x, the Retistruct top-bottom (DV) flip flips y."""
    if obj is None:
        return
    if getattr(obj, "LRflip", False):
        ax.invert_xaxis()
    if getattr(obj, "DVflip", False):
        ax.invert_yaxis()


def is_mirrored(obj):
    return bool(getattr(obj, "LRflip", False) or getattr(obj, "DVflip", False))


def _kernel(kappa):
    norm = kappa / (2 * math.pi * (-math.expm1(-2 * kappa)))
    return lambda cosang: norm * np.exp(kappa * (cosang - 1))


def density_map(phi, lam, phi0, R_mm, bw_mm, grid_n=160, pw=None, covered=None):
    """Kernel density on the sphere (von Mises-Fisher kernel, SD ~ bw), sampled on the polar plot grid."""
    phi = np.asarray(phi, float)
    lam = np.asarray(lam, float)
    kappa = (R_mm / bw_mm) ** 2
    K = _kernel(kappa)
    P = unitvec(phi, lam)
    wts = np.ones(len(P)) if pw is None else np.asarray(pw, float)
    if len(P) > 5000:  # pool many cells into small bins (1/8 of the smoothing width)
        rho = 2 * np.sin((phi + math.pi / 2) / 2)
        h = (bw_mm / R_mm) / 8
        kx = np.floor(rho * np.cos(lam) / h).astype(np.int64)
        ky = np.floor(rho * np.sin(lam) / h).astype(np.int64)
        key = kx * 1000003 + ky
        _, g = np.unique(key, return_inverse=True)
        cnt = np.bincount(g)
        wts = np.bincount(g, weights=wts)
        Pm = np.column_stack([np.bincount(g, weights=P[:, k]) for k in range(3)]) / cnt[:, None]
        P = Pm / np.linalg.norm(Pm, axis=1)[:, None]
    psi0 = phi0 + math.pi / 2
    rho_max = 2 * math.sin(psi0 / 2)
    xs = np.linspace(-rho_max, rho_max, grid_n)
    ys = xs.copy()
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    gx, gy = GX.ravel(), GY.ravel()
    rho = np.sqrt(gx ** 2 + gy ** 2)
    inside = rho <= rho_max
    psi = 2 * np.arcsin(np.minimum(rho / 2, 1))
    U = unitvec(psi - math.pi / 2, np.arctan2(gy, gx))
    nc, nl = 60, 120
    ce = np.linspace(math.cos(psi0), 1, nc + 1)
    cpsi = (ce[1:] + ce[:-1]) / 2
    dc = ce[1] - ce[0]
    le = np.linspace(-math.pi, math.pi, nl + 1)
    lamq = (le[1:] + le[:-1]) / 2
    dl = le[1] - le[0]
    QC, QL = np.meshgrid(cpsi, lamq, indexing="ij")
    QV = unitvec(np.arccos(QC.ravel()) - math.pi / 2, QL.ravel())
    w = np.full(len(QV), dc * dl)
    if covered is not None:
        w = w * covered(QV)
    dens = np.full(len(gx), np.nan)
    idx = np.where(inside)[0]
    for s in range(0, len(idx), 500):
        ii = idx[s:s + 500]
        Ui = U[ii]
        num = K(np.clip(Ui @ P.T, -1, 1)) @ wts if len(P) else np.zeros(len(ii))
        mass = K(np.clip(Ui @ QV.T, -1, 1)) @ w
        with np.errstate(divide="ignore", invalid="ignore"):
            dens[ii] = num / mass / R_mm ** 2
    if covered is not None:
        cov = covered(U).astype(bool)
        dens[~cov] = np.nan
    area = (2 * math.pi * R_mm ** 2 * (math.sin(phi0) + 1)) if covered is None else float(np.sum(w) * R_mm ** 2)
    return dict(x=xs, y=ys, z=dens.reshape(grid_n, grid_n), rho_max=rho_max, area_mm2=area, kind="polar")


def points_in_polygon(x, y, poly):
    from matplotlib.path import Path
    return Path(np.asarray(poly)[:, :2]).contains_points(np.column_stack([x, y]))


class RasterTriFinder:
    """Triangle lookup for any 2-D triangle mesh (overlaps allowed): each cell of an n x n raster holds
    the index of a triangle covering its centre; called like a matplotlib TriFinder, returns -1 outside."""

    def __init__(self, Q, T, n=2048):
        Q = np.asarray(Q, float)
        T = np.asarray(T, int)
        self.x0, self.y0 = Q[:, 0].min(), Q[:, 1].min()
        span = max(Q[:, 0].max() - self.x0, Q[:, 1].max() - self.y0) or 1.0
        self.n, self.px = n, span * (1 + 1e-9) / n
        grid = np.full((n, n), -1, np.int32)
        for k, (i, j, l) in enumerate(T):
            a, b, c = Q[i], Q[j], Q[l]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if det == 0:
                continue
            c0 = max(0, int((min(a[0], b[0], c[0]) - self.x0) / self.px))
            c1 = min(n - 1, int((max(a[0], b[0], c[0]) - self.x0) / self.px))
            r0 = max(0, int((min(a[1], b[1], c[1]) - self.y0) / self.px))
            r1 = min(n - 1, int((max(a[1], b[1], c[1]) - self.y0) / self.px))
            X, Y = np.meshgrid(self.x0 + (np.arange(c0, c1 + 1) + 0.5) * self.px,
                               self.y0 + (np.arange(r0, r1 + 1) + 0.5) * self.px)
            w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
            w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
            inn = (w1 >= -1e-9) & (w2 >= -1e-9) & (w1 + w2 <= 1 + 1e-9)
            sub = grid[r0:r1 + 1, c0:c1 + 1]
            sub[inn & (sub < 0)] = k
        self.grid = grid

    def __call__(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        c = np.floor((x - self.x0) / self.px).astype(int)
        r = np.floor((y - self.y0) / self.px).astype(int)
        ok = (c >= 0) & (c < self.n) & (r >= 0) & (r < self.n)
        out = np.full(x.shape, -1, int)
        out[ok] = self.grid[r[ok], c[ok]]
        return out


class SphereMeshLocator:
    """Find, for unit vectors on the sphere, the reconstructed mesh triangle they fall in and
    their flat-mount position (by projecting the sphere mesh to the equal-area plane)."""

    def __init__(self, rec):
        self.rec = rec
        T = rec.sph_T
        x, y = polar_xy(rec.sph_phi, rec.sph_lam)
        self.Q = np.column_stack([x, y])
        self.T = T
        self.finder = None
        try:
            import matplotlib.tri as mtri
            trg = mtri.Triangulation(x, y, T)
            self.finder = trg.get_trifinder()
        except Exception:
            # matplotlib refuses meshes with a folded (flipped) triangle or stitched duplicate points,
            # which are common after a reconstruction: look triangles up in a fine raster instead
            try:
                self.finder = RasterTriFinder(self.Q, T)
            except Exception:
                self.finder = None

    def locate(self, V):
        phi = np.arcsin(np.clip(V[:, 2], -1, 1))
        lam = np.arctan2(V[:, 1], V[:, 0])
        x, y = polar_xy(phi, lam)
        pts = np.column_stack([x, y])
        idx = np.full(len(V), -1, int)
        from .reconstruct import _brute_locate
        if self.finder is not None:
            idx = np.asarray(self.finder(x, y), int)
            # the fast finder can miss points next to folded (flipped) triangles: check those directly
            miss = np.where((idx < 0) & (phi <= self.rec.phi0 + 1e-9))[0]
            if len(miss):
                idx[miss] = _brute_locate(self.Q, self.T, pts[miss])
        else:
            idx = _brute_locate(self.Q, self.T, pts)
        bary = np.full((len(V), 3), np.nan)
        ok = idx >= 0
        if ok.any():
            Tk = self.T[idx[ok]]
            bary[ok] = _bary(self.Q[Tk[:, 0]], self.Q[Tk[:, 1]], self.Q[Tk[:, 2]], pts[ok])
        return idx, bary, phi


def strain_corrected_map(rec, gi, bw_um, grid_n=160, rim_um=0.0, region=None):
    """rec: SavedReconstruction. Returns the density dict plus the cells used."""
    g = rec.groups[gi]
    R = rec.R
    sc = rec.scale or 1.0
    P = rec.mesh_P
    T = rec.mesh_T
    U = unitvec(rec.mesh_phi, rec.mesh_lam)
    d1 = P[T[:, 1]] - P[T[:, 0]]
    d2 = P[T[:, 2]] - P[T[:, 0]]
    af = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / 2 * sc ** 2
    e1 = (U[T[:, 1]] - U[T[:, 0]]) * R
    e2 = (U[T[:, 2]] - U[T[:, 0]]) * R
    asph = np.linalg.norm(np.cross(e1, e2), axis=1) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.clip(asph / af, 0.2, 5)
    ratio[~np.isfinite(ratio)] = 1.0
    phi0_eff = rec.phi0 - rim_um / R
    # The reconstructed mesh *is* the tissue, so by default no extra polygon test is needed. (Testing
    # against the raw outline wrongly dropped slivers where the outline was simplified for meshing,
    # which showed up as gaps at the rim.) An analysis region (e.g. analysis_region.csv) can still be given.
    reg = region

    def inreg(x, y):
        o = np.zeros(len(x), bool)
        for pg in reg:
            o ^= points_in_polygon(x, y, pg)
        return o

    xy = g["flat"]
    ph, la, tri = g["phi"], g["lam"], np.asarray(g["tri"], int)
    ok = np.isfinite(ph) & (tri >= 0)
    if len(xy) and reg is not None:
        ok &= inreg(xy[:, 0], xy[:, 1])
    ok &= ph <= phi0_eff
    loc = SphereMeshLocator(rec)
    Tflat = rec.mesh_T

    def covered(V):
        idx, bary, phv = loc.locate(V)
        out = idx >= 0
        fx = np.full(len(V), np.nan)
        fy = np.full(len(V), np.nan)
        if out.any():
            Tk = Tflat[idx[out]]
            fx[out] = np.sum(bary[out] * P[Tk, 0], axis=1)
            fy[out] = np.sum(bary[out] * P[Tk, 1], axis=1)
        if reg is None:
            # The reconstruction maps the rim onto the phi0 circle, so the whole cap is tissue. Points that
            # miss the mesh lie in the thin slivers between straight mesh edges and the curved rim.
            return (phv <= phi0_eff).astype(float)
        res = out & (phv <= phi0_eff)
        if res.any():
            rr = res.copy()
            rr[res] = inreg(fx[res], fy[res])
            res = rr
        return res.astype(float)

    dm = density_map(ph[ok], la[ok], phi0_eff, R / 1000, bw_um / 1000, grid_n,
                     pw=ratio[tri[ok]], covered=covered)
    dm.update(n_in=int(ok.sum()), n_total=len(ph), phi=ph[ok], lam=la[ok],
              ratio_q=np.quantile(ratio[tri[ok]], [0.05, 0.5, 0.95]) if ok.any() else None)
    return dm


def sphere_map(rec, gi, bw_um, grid_n=160, rim_um=0.0):
    g = rec.groups[gi]
    phi0_eff = rec.phi0 - rim_um / rec.R
    ph, la = g["phi"], g["lam"]
    ok = np.isfinite(ph) & (ph <= phi0_eff)
    dm = density_map(ph[ok], la[ok], phi0_eff, rec.R / 1000, bw_um / 1000, grid_n)
    dm.update(n_in=int(ok.sum()), n_total=len(ph), phi=ph[ok], lam=la[ok])
    return dm


# --------------------------------------------------------------------------- wholemount (flat) view

def seg_dist(x, y, A, B):
    d = np.full(len(x), np.inf)
    for k in range(len(A)):
        vx, vy = B[k, 0] - A[k, 0], B[k, 1] - A[k, 1]
        L2 = vx * vx + vy * vy
        t = np.clip(((x - A[k, 0]) * vx + (y - A[k, 1]) * vy) / L2, 0, 1) if L2 > 0 else 0
        d = np.minimum(d, np.hypot(x - A[k, 0] - t * vx, y - A[k, 1] - t * vy))
    return d


def flat_outline_um(rec):
    """Outline in boundary order (um, flat frame) and a flag per segment: True if it is a cut (tear) edge."""
    sc = rec.scale or 1.0
    O = rec.tears_P[rec.boundary] * sc
    nb = len(O)
    cut_pts = []
    from .reconstruct import path
    # tear sides: paths V0->VF forward and V0->VB backward along the (stitched) outline
    gf = np.full(len(rec.tears_P), -1, int)
    gb = np.full(len(rec.tears_P), -1, int)
    b = rec.boundary
    gf[b] = np.r_[b[1:], b[:1]]
    gb[np.r_[b[1:], b[:1]]] = b
    h = np.arange(len(rec.tears_P))
    seg_cut = np.zeros(nb, bool)
    pos = -np.ones(len(rec.tears_P), int)
    pos[b] = np.arange(nb)
    for V0, VB, VF in rec.tears:
        for side in (path(V0, VF, gf, h), path(V0, VB, gb, h)):
            for p, q in zip(side[:-1], side[1:]):
                a, c = pos[p], pos[q]
                if a < 0 or c < 0:
                    continue
                k = a if (a + 1) % nb == c else (c if (c + 1) % nb == a else -1)
                if k >= 0:
                    seg_cut[k] = True
    return O, seg_cut


def flat_density_map(rec, gi, bw_um, grid_n=160, rim_um=75.0, rotate=None):
    O, cutseg = flat_outline_um(rec)
    sc = rec.scale or 1.0
    g = rec.groups[gi]
    xy = g["flat"] * sc if len(g["flat"]) else np.zeros((0, 2))
    if rotate is not None:
        O = rotate(O)
        xy = rotate(xy) if len(xy) else xy
    nb = len(O)
    pad = 0.02 * np.ptp(O[:, 0])
    xr = (O[:, 0].min() - pad, O[:, 0].max() + pad)
    yr = (O[:, 1].min() - pad, O[:, 1].max() + pad)
    h = max(xr[1] - xr[0], yr[1] - yr[0]) / grid_n
    xs = np.arange(xr[0] + h / 2, xr[1], h)
    ys = np.arange(yr[0] + h / 2, yr[1], h)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    gx, gy = GX.ravel(), GY.ravel()
    tissue = points_in_polygon(gx, gy, O)
    region = tissue.copy()
    per = ~cutseg
    A = O
    B = np.roll(O, -1, axis=0)
    if rim_um > 0 and per.any():
        dd = np.full(len(gx), np.inf)
        ii = np.where(tissue)[0]
        dd[ii] = seg_dist(gx[ii], gy[ii], A[per], B[per])
        region = tissue & (dd > rim_um)
    M = region.reshape(len(xs), len(ys))
    ix = np.floor((xy[:, 0] - xr[0]) / h).astype(int) if len(xy) else np.zeros(0, int)
    iy = np.floor((xy[:, 1] - yr[0]) / h).astype(int) if len(xy) else np.zeros(0, int)
    okb = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
    ok = okb.copy()
    ok[okb] = M[ix[okb], iy[okb]]
    C = np.zeros((len(xs), len(ys)))
    np.add.at(C, (ix[ok], iy[ok]), 1)
    Kx = np.exp(-np.subtract.outer(xs, xs) ** 2 / (2 * bw_um ** 2))
    Ky = np.exp(-np.subtract.outer(ys, ys) ** 2 / (2 * bw_um ** 2))
    num = Kx @ C @ Ky.T
    mass = Kx @ M.astype(float) @ Ky.T
    with np.errstate(divide="ignore", invalid="ignore"):
        z = num / (mass * h ** 2) * 1e6
    z[~M] = np.nan
    return dict(x=xs, y=ys, z=z, tissue=tissue.reshape(len(xs), len(ys)), region=M, h=h,
                area_mm2=float(M.sum() * h ** 2 / 1e6), n_in=int(ok.sum()), n_total=len(xy),
                pts=xy[ok], outline=O, cutseg=cutseg, kind="flat")


def dorsal_rotation(rec):
    """Rotation (function on Nx2 um arrays) that puts the dorsal margin straight up, plus its angle."""
    sc = rec.scale or 1.0
    O, cutseg = flat_outline_um(rec)
    b = rec.boundary
    # sphere longitude of boundary points; dorsal is at lambda = 90 deg
    lam_b = rec.mesh_lam[b]
    dl = np.abs(np.arctan2(np.sin(lam_b - math.pi / 2), np.cos(lam_b - math.pi / 2)))
    onrim = ~(cutseg | np.roll(cutseg, 1))
    if not onrim.any():
        onrim[:] = True
    k = np.where(onrim)[0][np.argmin(dl[onrim])]
    dorsal = O[k]
    ctr = rec.mesh_P[np.argmin(rec.mesh_phi)] * sc
    v = dorsal - ctr
    if np.hypot(*v) < 1e-9:
        return None, 0.0, dorsal
    th = math.pi / 2 - math.atan2(v[1], v[0])
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

    def rot(Pp):
        Pp = np.asarray(Pp, float)
        return (Pp[:, :2] - ctr) @ Rm.T + ctr

    return rot, th, dorsal


def flat_transform(rec, dorsal_up=True, mirror_lr=False, mirror_dv=False):
    """Affine transform for the wholemount view: optional rotation so dorsal is up, then an optional
    left-right mirror (for images acquired mirrored) or top-bottom mirror (Retistruct DV flip). Once
    dorsal is turned up, either mirror is shown as a left-right mirror (dorsal stays up). Returns (function on Nx2 arrays or None,
    3x3 matrix, dorsal point after the transform)."""
    rot, th, dorsal = dorsal_rotation(rec)
    sc = rec.scale or 1.0
    ctr = rec.mesh_P[np.argmin(rec.mesh_phi)] * sc
    M = np.eye(3)
    if dorsal_up and rot is not None:
        c, s_ = math.cos(th), math.sin(th)
        T1 = np.array([[1, 0, -ctr[0]], [0, 1, -ctr[1]], [0, 0, 1]])
        Rm = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        T2 = np.array([[1, 0, ctr[0]], [0, 1, ctr[1]], [0, 0, 1]])
        M = T2 @ Rm @ T1
    if dorsal_up and rot is not None and mirror_dv:
        mirror_lr, mirror_dv = True, False
    if mirror_lr:
        F = np.array([[-1, 0, 2 * ctr[0]], [0, 1, 0], [0, 0, 1]])
        M = F @ M
    if mirror_dv:
        F = np.array([[1, 0, 0], [0, -1, 2 * ctr[1]], [0, 0, 1]])
        M = F @ M
    if np.allclose(M, np.eye(3)):
        return None, M, dorsal

    def fn(Pp):
        Pp = np.asarray(Pp, float)[:, :2]
        return Pp @ M[:2, :2].T + M[:2, 2]

    return fn, M, (fn(np.array([dorsal]))[0] if dorsal is not None else None)


# --------------------------------------------------------------------------- colour scales and drawing

LUTS = ["inferno", "viridis", "magma", "plasma", "cividis", "turbo", "hot", "YlOrRd", "YlGnBu",
        "Blues", "Greens", "Reds", "Purples", "Spectral", "RdYlBu", "coolwarm", "gray", "jet"]


def get_cmap(name, nlev=100, rev=False):
    import matplotlib
    cm = matplotlib.colormaps[name]
    if rev:
        cm = cm.reversed()
    return cm.resampled(int(nlev))


def resolve_range(z, mode="auto", pmin=0, pmax=99, vmin=None, vmax=None, logscale=False):
    zz = z[np.isfinite(z)]
    if zz.size == 0:
        return (0.0, 1.0)
    if mode == "pct":
        zr = [float(np.percentile(zz, pmin)), float(np.percentile(zz, pmax))]
    elif mode == "manual" and vmin is not None and vmax is not None:
        zr = [float(vmin), float(vmax)]
    else:
        zr = [float(zz.min()), float(zz.max())]
    if logscale:
        zr[0] = max(zr[0], 1e-3 * max(zr[1], 1), 1)
    if not all(np.isfinite(zr)) or zr[1] <= zr[0]:
        zr = [zr[0], zr[0] + max(1, abs(zr[0]) * 0.1)]
    return tuple(zr)


DEFAULT_OPTS = dict(scale_mode="auto", pmin=0, pmax=99, vmin=None, vmax=None, logscale=False,
                    lut="inferno", rev=False, nlev=100, points=True, pt_size=2.0, pt_alpha=0.6, pt_by_density=False, heat_show=True, pt_edge="white",
                    pt_col="white", outline=True, poles=True, grid=False, grid_step=30, grid_col="grey", grid_labels=True,
                    grid_alpha=0.3, label_size=11, sb_len=1.0, sb_lw=3.0, sb_fs=10, seams=False, seam_col="red", seam_lw=2.0, seam_ls="-", seam_apex=True,
                    contours=0, title="Cell density", cb_label="cells/mm²", colorbar=True, bg="white",
                    scalebar=True, rimline=True, underlay=None, underlay_alpha=1.0, heat_alpha=0.85)


def density_at_points(dm, x, y):
    """Density (cells/mm2) of the map dm at plot positions x, y (bilinear; points whose neighbourhood is off
    the map take the nearest valid map value)."""
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    xs, ys, z = np.asarray(dm["x"], float), np.asarray(dm["y"], float), np.asarray(dm["z"], float)
    ok = np.isfinite(z)
    if not ok.any() or len(x) == 0:
        return np.full(len(x), np.nan)
    ii = (np.asarray(x) - xs[0]) / (xs[1] - xs[0])
    jj = (np.asarray(y) - ys[0]) / (ys[1] - ys[0])
    zf = z.copy()
    gi, gj = np.meshgrid(np.arange(len(xs)), np.arange(len(ys)), indexing="ij")
    tree = cKDTree(np.c_[gi[ok], gj[ok]])
    bad = ~ok                                           # fill gaps with the nearest valid value so the
    if bad.any():                                       # interpolation does not drag values to NaN
        zf[bad] = z[ok][tree.query(np.c_[gi[bad], gj[bad]])[1]]
    v = map_coordinates(zf, [ii, jj], order=1, mode="nearest")
    return v


def _draw_points(ax, o, x, y, dm, cmap, norm):
    """Cells as dots: one colour, or coloured by the local density (same colour table as the heatmap)."""
    if o.get("pt_by_density"):
        d = density_at_points(dm, x, y)
        order = np.argsort(np.nan_to_num(d, nan=-1))      # densest cells on top
        ax.scatter(np.asarray(x)[order], np.asarray(y)[order], s=o["pt_size"] ** 2, c=d[order], cmap=cmap, norm=norm,
                   alpha=o["pt_alpha"], linewidths=0.0 if o.get("pt_edge", "white") == "none" else 0.6,
                   edgecolors=o.get("pt_edge", "white") if o.get("pt_edge", "white") != "none" else "none")
    else:
        ax.scatter(x, y, s=o["pt_size"] ** 2, c=o["pt_col"], alpha=o["pt_alpha"], linewidths=0)


def draw_map(fig, dm, rec, o):
    """Draw a polar (sphere) or flat density map into a matplotlib figure. Returns the colour range."""
    from matplotlib.colors import LogNorm, Normalize
    oo = dict(DEFAULT_OPTS)
    oo.update(o or {})
    o = oo
    fig.clear()
    bg = o["bg"]
    fg = "white" if bg == "black" else "black"
    fig.patch.set_facecolor("none" if bg == "transparent" else bg)
    ax = fig.add_axes([0.03, 0.03, 0.74 if o["colorbar"] else 0.94, 0.88 if o["title"] else 0.94])
    ax.set_facecolor("none" if bg == "transparent" else bg)
    ax.set_aspect("equal")
    ax.axis("off")
    zr = resolve_range(dm["z"], o["scale_mode"], o["pmin"], o["pmax"], o["vmin"], o["vmax"], o["logscale"])
    cmap = get_cmap(o["lut"], o["nlev"], o["rev"])
    z = np.clip(dm["z"], zr[0], zr[1])
    norm = LogNorm(vmin=zr[0], vmax=zr[1]) if o["logscale"] else Normalize(vmin=zr[0], vmax=zr[1])
    xs, ys = dm["x"], dm["y"]
    ext = [xs[0] - (xs[1] - xs[0]) / 2, xs[-1] + (xs[1] - xs[0]) / 2,
           ys[0] - (ys[1] - ys[0]) / 2, ys[-1] + (ys[1] - ys[0]) / 2]
    th = np.linspace(0, 2 * math.pi, 400)
    if dm["kind"] == "flat" and o.get("underlay") is not None:
        img, extent, angle = o["underlay"]
        _draw_underlay(ax, img, extent, angle, o["underlay_alpha"])
    elif dm["kind"] == "flat":
        O = dm["outline"]
        ax.fill(O[:, 0], O[:, 1], color=fg, alpha=0.06, lw=0)
    im = ax.imshow(np.ma.masked_invalid(z).T, origin="lower", extent=ext, cmap=cmap, norm=norm,
                   interpolation="nearest",
                   alpha=o["heat_alpha"] if (dm["kind"] == "flat" and o.get("underlay") is not None) else 1)
    if not o.get("heat_show", True):
        im.set_visible(False)                           # dots only (the colour bar still shows the scale)
        if dm["kind"] == "polar":
            ax.fill(1.0 * dm["rho_max"] * np.cos(th), 1.0 * dm["rho_max"] * np.sin(th), color=fg, alpha=0.04, lw=0)
    if o["contours"] and o["contours"] > 0:
        zc = np.log10(z) if o["logscale"] else z
        try:
            ax.contour(xs, ys, np.ma.masked_invalid(zc).T, levels=int(o["contours"]), colors=fg,
                       alpha=0.5, linewidths=0.7)
        except Exception:
            pass
    if dm["kind"] == "polar":
        rm = dm["rho_max"]
        lim = 1.12 * rm
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        if o["outline"]:
            ax.plot(rm * np.cos(th), rm * np.sin(th), color=fg, lw=1.5)
        if o["grid"]:
            step = float(o["grid_step"])
            for ph in np.arange(-90 + step, 90 + 1e-9, step):
                rr = 2 * math.sin((math.radians(ph) + math.pi / 2) / 2)
                if rr < rm * 0.999:
                    ax.plot(rr * np.cos(th), rr * np.sin(th), color=o["grid_col"], alpha=o["grid_alpha"],
                            lw=1.4 if ph % 45 == 0 else 0.6)
            for la in np.arange(0, 360, step):
                a = math.radians(la)
                ax.plot([0, rm * math.cos(a)], [0, rm * math.sin(a)], color=o["grid_col"], alpha=o["grid_alpha"],
                        lw=1.4 if la % 45 == 0 else 0.6)
            if o.get("grid_labels", True):
                polar_grid_labels(ax, rm, step, col=fg, fs=8)
        if o["seams"]:
            for sphi, slam in rec.seams:
                x, y = polar_xy(sphi, slam)
                okk = np.hypot(x, y) <= rm
                ax.plot(x[okk], y[okk], color=o["seam_col"], lw=o["seam_lw"], ls=o["seam_ls"])
                if o["seam_apex"] and okk[0]:
                    ax.plot(x[0], y[0], "o", mfc=o["seam_col"], mec=fg, ms=6)
        if o["points"] and len(dm.get("phi", [])):
            x, y = polar_xy(dm["phi"], dm["lam"])
            _draw_points(ax, o, x, y, dm, cmap, norm)
        if o["poles"]:
            nas = math.pi if rec.side == "Left" else 0.0
            for lab, a in (("N", nas), ("D", math.pi / 2), ("T", nas + math.pi), ("V", 3 * math.pi / 2)):
                ax.text(1.07 * rm * math.cos(a), 1.07 * rm * math.sin(a), lab, color=fg, fontweight="bold",
                        ha="center", va="center", fontsize=o["label_size"])
        if o["scalebar"] and getattr(rec, "scale", None) and rec.R > 0:
            # The equal-area projection keeps true distances at the centre (1 plot unit = R along the surface)
            L = nice_length(0.25 * rm * rec.R * float(o["sb_len"]))
            Lp = L / rec.R
            x1 = 1.10 * rm
            y1 = -1.08 * rm
            ax.plot([x1 - Lp, x1], [y1, y1], color=fg, lw=o["sb_lw"], solid_capstyle="butt", clip_on=False)
            ax.text(x1 - Lp / 2, y1 + 0.03 * rm, scalebar_label(L), color=fg, ha="center", va="bottom",
                    fontsize=o["sb_fs"])
            ax.text(x1 - Lp / 2, y1 - 0.03 * rm, "(true at centre)", color=fg, ha="center", va="top",
                    fontsize=max(5, 0.7 * o["sb_fs"]))
    else:
        O = dm["outline"]
        ax.set_xlim(xs[0] - 2 * dm["h"], xs[-1] + 2 * dm["h"])
        ax.set_ylim(ys[0] - 2 * dm["h"], ys[-1] + 6 * dm["h"])
        if o["rimline"]:
            try:
                ax.contour(xs, ys, dm["region"].T.astype(float), levels=[0.5], colors=fg, alpha=0.7,
                           linestyles="--", linewidths=1)
            except Exception:
                pass
        if o["outline"]:
            ax.plot(np.r_[O[:, 0], O[:1, 0]], np.r_[O[:, 1], O[:1, 1]], color=fg, lw=1.5)
        if o["seams"]:
            B = np.roll(O, -1, axis=0)
            for k in np.where(dm["cutseg"])[0]:
                ax.plot([O[k, 0], B[k, 0]], [O[k, 1], B[k, 1]], color=o["seam_col"], lw=o["seam_lw"], ls=o["seam_ls"])
        if o["points"] and len(dm["pts"]):
            _draw_points(ax, o, dm["pts"][:, 0], dm["pts"][:, 1], dm, cmap, norm)
        if o["poles"] and dm.get("dorsal") is not None:
            d = dm["dorsal"]
            c = O.mean(axis=0)
            v = (d - c) / max(np.hypot(*(d - c)), 1e-9)
            off = 0.04 * np.ptp(xs)
            ax.text(d[0] + v[0] * off, d[1] + v[1] * off, "D", color=fg, fontweight="bold", ha="center", va="center",
                    fontsize=o["label_size"])
        if o["scalebar"]:
            L = nice_length(0.2 * np.ptp(xs) * float(o["sb_len"]))
            x1 = xs[-1] - 0.02 * np.ptp(xs)
            y1 = ys[0] + 0.02 * np.ptp(ys)
            import matplotlib.patheffects as pe
            hc = "black" if fg == "white" else "white"
            ax.plot([x1 - L, x1], [y1, y1], color=fg, lw=o["sb_lw"], solid_capstyle="butt",
                    path_effects=[pe.withStroke(linewidth=o["sb_lw"] + 2, foreground=hc)])
            ax.text(x1 - L / 2, y1 + 0.012 * np.ptp(ys), scalebar_label(L), color=fg, ha="center", va="bottom",
                    fontsize=o["sb_fs"], path_effects=[pe.withStroke(linewidth=3, foreground=hc)])
    if o.get("bino_mask") is not None:
        # binocular zone mapped onto the retina (see visual.py); bino_mask(X, Y) -> 1 inside, 0 outside, NaN off-tissue
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        n = 300
        BX, BY = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        from .visual import draw_zone
        draw_zone(ax, BX, BY, o["bino_mask"](BX, BY), o.get("bino_col", "cyan"), o.get("bino_alpha", 0.3))
    if o["title"]:
        fig.text(0.40 if o["colorbar"] else 0.5, 0.96, o["title"], ha="center", va="top", color=fg,
                 fontsize=14, fontweight="bold")
    if o["colorbar"]:
        cax = fig.add_axes([0.80, 0.15, 0.035, 0.7])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(o["cb_label"], color=fg)
        cb.ax.yaxis.set_tick_params(color=fg, labelcolor=fg)
        cb.outline.set_edgecolor(fg)
    return zr


def _draw_underlay(ax, img, extent, angle, alpha):
    import matplotlib.transforms as mtransforms
    art = ax.imshow(img, extent=extent, origin="upper", alpha=alpha, interpolation="bilinear",
                    cmap="gray" if img.ndim == 2 else None)
    if angle is not None:
        tr_ = mtransforms.Affine2D(np.asarray(angle, float)) + ax.transData
        art.set_transform(tr_)


def nice_length(target):
    if target <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(target))
    for m in (5, 2, 1):
        if m * e <= target:
            return m * e
    return e


def scalebar_label(L_um):
    if L_um >= 1000:
        v = L_um / 1000
        return ("%g mm" % v)
    return "%g µm" % L_um


def density_stats(dm):
    zz = dm["z"][np.isfinite(dm["z"])]
    if zz.size == 0:
        return dict(mean=np.nan, min=np.nan, median=np.nan, max=np.nan)
    return dict(mean=dm["n_in"] / dm["area_mm2"] if dm["area_mm2"] > 0 else np.nan,
                min=float(zz.min()), median=float(np.median(zz)), max=float(zz.max()))


def grid_csv(dm, path):
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        if dm["kind"] == "polar":
            w.writerow(["polar_x", "polar_y", "cells_per_mm2"])
        else:
            w.writerow(["x_um", "y_um", "cells_per_mm2"])
        for i, x in enumerate(dm["x"]):
            for j, y in enumerate(dm["y"]):
                v = dm["z"][i, j]
                if np.isfinite(v):
                    w.writerow(["%.6g" % x, "%.6g" % y, "%.4f" % v])
