"""
Visual-field plots (Sterratt et al. 2013, Figure 6): the reconstructed retina projected into
head-centred visual space.

The transform is Retistruct's:
  1. invert.sphere.to.hemisphere: the retina is inverted through the centre of the eye (the nodal
     point) and its latitudes are stretched so the rim (phi0) lands on the eye's equator, i.e. 90 deg
     from the optic axis. Each eye therefore sees 180 deg, whatever the rim angle.
  2. rotate.axis: the eye's pole is pointed along the optic axis (elevation, azimuth) in the head,
     keeping dorsal "up" (no torsion).
  3. A map projection: orthographic (front view, Fig. 6C/D) or sinusoidal (whole field, Fig. 6E).

Visual-space conventions follow the paper: elevation positive upwards, azimuth positive in the LEFT
visual field. A left eye's optic axis is at +azimuth, a right eye's at -azimuth. As in Retistruct's
projection functions, x increases with azimuth, so by default the left visual field is drawn on the
right (as if facing the animal); `left_on_left` mirrors the plot so it is as seen by the animal.

Aiming by the optic disc (Fig. 6D) finds the optic-axis direction that puts the marked optic disc at
the given (azimuth, elevation), with the same no-torsion rotation.
"""
from __future__ import annotations

import math

import numpy as np

from . import density as D

AXIS_DEFAULT = (64.0, 22.0)   # optic axis: azimuth, elevation (deg), Sterratt et al. 2013 Fig. 6C/E
OD_DEFAULT = (60.0, 35.0)     # optic disc: azimuth, elevation (deg), Fig. 6D

VIS_DEFAULTS = dict(projection="ortho", aim="axis", axis_az=AXIS_DEFAULT[0], axis_el=AXIS_DEFAULT[1],
                    od_az=OD_DEFAULT[0], od_el=OD_DEFAULT[1], centre_el=0.0, show="both",
                    grid=True, grid_step=15.0, grid_labels=True, grid_col="#888888", grid_alpha=0.6, rim=True, tears=True,
                    labels=True, label_size=12, pole=True, od_marker=True, left_on_left=False,
                    side_labels=True, binocular=False, bino_col="cyan", bino_alpha=0.3,
                    pt_size=2.5, pt_alpha=0.85, pt_col=None, colorbar=True,
                    cb_label="cells/mm² (retina)", title="", bg="white", heat_alpha=1.0, res=500,
                    eye2_col="lime", overlap="mean")


# --------------------------------------------------------------------------- sphere helpers

def s2c(phi, lam):
    phi = np.asarray(phi, float)
    lam = np.asarray(lam, float)
    return np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=-1)


def c2s(P):
    P = np.asarray(P, float)
    n = np.linalg.norm(P, axis=-1)
    n = np.where(n > 0, n, 1)
    return np.arcsin(np.clip(P[..., 2] / n, -1, 1)), np.arctan2(P[..., 1], P[..., 0])


def _axis_matrix(ax_el, ax_az):
    """Row-vector matrix M such that rotate.axis(r, axis) = c2s(s2c(r) @ M) (Retistruct geometry.R)."""
    M = np.eye(3)
    if ax_el != math.pi / 2:
        dp = math.pi / 2 - ax_el
        M = M @ np.array([[1, 0, 0], [0, math.cos(dp), math.sin(dp)], [0, -math.sin(dp), math.cos(dp)]])
        dl = ax_az + math.pi / 2
        M = M @ np.array([[math.cos(dl), math.sin(dl), 0], [-math.sin(dl), math.cos(dl), 0], [0, 0, 1]])
    return M


def invert_to_hemisphere(phi, lam, phi0):
    """Retistruct invert.sphere.to.hemisphere: pole -> +90, rim (phi0) -> 0, longitude + 180."""
    phi = np.asarray(phi, float)
    return (-((phi + math.pi / 2) * (math.pi / 2) / (phi0 + math.pi / 2) - math.pi / 2),
            np.mod(np.asarray(lam, float) + math.pi, 2 * math.pi))


def hemisphere_to_retina(p, l, phi0):
    """Inverse of invert_to_hemisphere."""
    p = np.asarray(p, float)
    return ((math.pi / 2 - p) * (phi0 + math.pi / 2) / (math.pi / 2) - math.pi / 2,
            np.mod(np.asarray(l, float) - math.pi, 2 * math.pi))


def retina_to_visual(phi, lam, phi0, ax_el, ax_az):
    """Retinal (phi, lam) -> visual (elevation, azimuth), radians."""
    p, l = invert_to_hemisphere(phi, lam, phi0)
    return c2s(s2c(p, l) @ _axis_matrix(ax_el, ax_az))


def visual_to_retina(el, az, phi0, ax_el, ax_az):
    """Visual (elevation, azimuth) -> retinal (phi, lam), radians."""
    p, l = c2s(s2c(el, az) @ _axis_matrix(ax_el, ax_az).T)
    return hemisphere_to_retina(p, l, phi0)


def vis_phi0(rec):
    """Rim latitude used for the visual-space transform: the whole eye's rim (rec.phi0_full, set from the
    "full eye rim angle" when peripheral retina is missing), else the reconstruction's rim."""
    v = getattr(rec, "phi0_full", None)
    return float(v) if v is not None and np.isfinite(v) else rec.phi0


def eye_sign(side):
    """Azimuth is positive in the left visual field: left eye +, right eye -."""
    return 1.0 if str(side).lower().startswith("l") else -1.0


def mirror_eye(rec):
    """The mirror image of a reconstructed eye across the head's midline: a stand-in for the other eye of
    the same animal (left <-> right, lambda -> pi - lambda). Retinal latitudes, the rim and the density are
    unchanged; in visual space every point lands at the same elevation and the opposite azimuth."""
    import copy
    r = copy.copy(rec)
    r.side = "Right" if str(rec.side).lower().startswith("l") else "Left"

    def m(l):
        return np.mod(math.pi - np.asarray(l, float), 2 * math.pi)
    r.mesh_lam = m(rec.mesh_lam)
    r.sph_lam = m(rec.sph_lam)
    r.seams = [(sp_, m(sl_)) for sp_, sl_ in rec.seams]
    r.groups = [dict(g, lam=m(g["lam"])) for g in rec.groups]
    r.mirrored_from = getattr(rec, "folder", None)
    return r


def mirror_od(od):
    return None if od is None else (od[0], float(np.mod(math.pi - od[1], 2 * math.pi)))


def mirror_dm(dm):
    """Polar density map of the mirror-image eye (polar x = rho cos(lambda) changes sign)."""
    return None if dm is None else dict(dm, z=dm["z"][::-1, :])


def axis_for_od(od_phi, od_lam, phi0, target_el, target_az):
    """Optic-axis direction (el, az) that puts the optic disc at (target_el, target_az), radians."""
    from scipy.optimize import least_squares
    t = s2c(target_el, target_az)
    # start: the optic disc's offset from the pole, applied in reverse
    best = None
    for de in (-0.3, 0.0, 0.3):
        for da in (-0.3, 0.0, 0.3):
            x0 = [target_el + de, target_az + da]

            def f(x):
                e, a = retina_to_visual(np.array([od_phi]), np.array([od_lam]), phi0, x[0], x[1])
                return s2c(e, a)[0] - t
            r = least_squares(f, x0, bounds=([-math.pi / 2 + 1e-6, -4 * math.pi], [math.pi / 2 - 1e-6, 4 * math.pi]))
            if best is None or r.cost < best.cost:
                best = r
    e, a = best.x
    return float(e), float(math.atan2(math.sin(a), math.cos(a))), float(math.sqrt(2 * best.cost))


def flat_to_sphere(rec, pts):
    """Flat-mount points (the reconstruction's internal frame, y up) -> (phi, lam) on the reconstructed
    retina, by locating each point in the flat mesh and interpolating on the sphere."""
    import matplotlib.tri as mtri
    pts = np.asarray(pts, float).reshape(-1, 2)
    P, T = rec.mesh_P, rec.mesh_T
    U = D.unitvec(rec.mesh_phi, rec.mesh_lam)
    trg = mtri.Triangulation(P[:, 0], P[:, 1], T)
    idx = np.asarray(trg.get_trifinder()(pts[:, 0], pts[:, 1]), int)
    out_phi = np.full(len(pts), np.nan)
    out_lam = np.full(len(pts), np.nan)
    k = np.where(idx >= 0)[0]
    if len(k):
        t = T[idx[k]]
        A, B, C = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
        a11, a12 = A[:, 0] - C[:, 0], B[:, 0] - C[:, 0]
        a21, a22 = A[:, 1] - C[:, 1], B[:, 1] - C[:, 1]
        det = a11 * a22 - a12 * a21
        dx, dy = pts[k, 0] - C[:, 0], pts[k, 1] - C[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            b0 = (a22 * dx - a12 * dy) / det
            b1 = (-a21 * dx + a11 * dy) / det
        v = b0[:, None] * U[t[:, 0]] + b1[:, None] * U[t[:, 1]] + (1 - b0 - b1)[:, None] * U[t[:, 2]]
        out_phi[k], out_lam[k] = c2s(v)
    return out_phi, out_lam


def od_retina(rec, od_pts):
    """Retinal (phi, lam) of the optic disc centre (od_pts: points in the reconstruction's flat frame)."""
    if od_pts is None or len(od_pts) == 0:
        return None
    ph, la = flat_to_sphere(rec, np.mean(np.asarray(od_pts, float).reshape(-1, 2), axis=0))
    if not np.isfinite(ph[0]):
        return None
    return float(ph[0]), float(la[0])


# --------------------------------------------------------------------------- projections

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def project(el, az, o):
    """Visual (el, az) radians -> plot (x, y); NaN where hidden (back of the orthographic view)."""
    el = np.asarray(el, float)
    az = np.asarray(az, float)
    if o["projection"] == "ortho":
        c_el = math.radians(o["centre_el"])
        dl = az  # centre azimuth is straight ahead (0)
        x = np.cos(el) * np.sin(dl)
        y = np.sin(el)
        z = np.cos(el) * np.cos(dl)
        y2 = y * math.cos(c_el) - z * math.sin(c_el)
        z2 = y * math.sin(c_el) + z * math.cos(c_el)
        x = np.where(z2 >= 0, x, np.nan)
        y = np.where(z2 >= 0, y2, np.nan)
    else:
        dl = wrap(az)
        x = dl * np.cos(el)
        y = el
    if o["left_on_left"]:
        x = -x
    return x, y


def unproject(x, y, o):
    """Plot (x, y) -> visual (el, az); NaN outside the projection."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if o["left_on_left"]:
        x = -x
    if o["projection"] == "ortho":
        r2 = x ** 2 + y ** 2
        ok = r2 <= 1
        z2 = np.sqrt(np.clip(1 - r2, 0, 1))
        c_el = math.radians(o["centre_el"])
        yy = y * math.cos(c_el) + z2 * math.sin(c_el)
        zz = -y * math.sin(c_el) + z2 * math.cos(c_el)
        el = np.arcsin(np.clip(yy, -1, 1))
        az = np.arctan2(x, zz)
        el[~ok] = np.nan
        az[~ok] = np.nan
    else:
        el = y.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            az = x / np.cos(el)
        bad = (np.abs(el) > math.pi / 2) | (np.abs(az) > math.pi)
        el[bad] = np.nan
        az[bad] = np.nan
    return el, az


def _line(ax, el, az, o, **kw):
    """Draw a line given in visual coordinates, breaking it at the sinusoidal seam and hidden parts."""
    x, y = project(el, az, o)
    if o["projection"] != "ortho" and len(x) > 1:
        jump = np.abs(np.diff(wrap(np.asarray(az, float)))) > math.pi
        x = np.insert(x, np.where(jump)[0] + 1, np.nan)
        y = np.insert(y, np.where(jump)[0] + 1, np.nan)
    ax.plot(x, y, **kw)


# --------------------------------------------------------------------------- the plot

def eye_axis(rec, o, od=None):
    """Return (axis elevation, axis azimuth, note) in radians for the options (aim by axis or by OD)."""
    sgn = eye_sign(rec.side)
    if o["aim"] == "od":
        if od is None:
            raise ValueError("Mark the optic disc on the Mark up tab (and save the markup) to aim by the "
                             "optic disc.")
        e, a, err = axis_for_od(od[0], od[1], vis_phi0(rec), math.radians(o["od_el"]), sgn * math.radians(o["od_az"]))
        note = "optic disc at %g° azimuth, %g° elevation; optic axis then at %.1f° azimuth, %.1f° elevation" % (
            sgn * o["od_az"], o["od_el"], math.degrees(a), math.degrees(e))
        return e, a, note
    e, a = math.radians(o["axis_el"]), sgn * math.radians(o["axis_az"])
    return e, a, "optic axis at %g° azimuth, %g° elevation" % (math.degrees(a), o["axis_el"])


def binocular_axes(ax_el, ax_az, other=None):
    """Unit vectors of this eye's optic axis and the other eye's. other: the other eye's real axis
    (elevation, azimuth) when a second eye is loaded; otherwise it is assumed to be this eye's mirror image
    across the vertical midline (same elevation, opposite azimuth)."""
    a1 = s2c(ax_el, ax_az)
    a2 = s2c(other[0], other[1]) if other is not None else s2c(ax_el, -ax_az)
    return a1, a2


def in_binocular(el, az, ax_el, ax_az, other=None):
    """True where a visual direction is within 90 deg of both eyes' optic axes (seen by both eyes).
    Each eye sees a hemisphere, because the transform puts the retinal rim 90 deg from the optic axis."""
    a1, a2 = binocular_axes(ax_el, ax_az, other)
    v = s2c(el, az)
    return (v @ a1 >= 0) & (v @ a2 >= 0)


def binocular_width(ax_el, ax_az, el=0.0, other=None):
    """Width (deg) of the binocular zone along the given elevation (radians), straight ahead."""
    az = np.radians(np.linspace(-180, 180, 36001))
    m = in_binocular(np.full_like(az, el), az, ax_el, ax_az, other)
    front = np.abs(az) <= math.pi / 2
    return float(np.sum(m & front) * 0.01)


def draw_zone(ax, X, Y, mask, col, alpha, lw=1.8, zorder=4):
    """Fill a boolean/NaN mask on a regular grid (X, Y from meshgrid) with a colour and outline it."""
    mf = np.asarray(mask, float)
    if not np.any(mf > 0.5):
        return
    if alpha > 0:
        ax.contourf(X, Y, mf, levels=[0.5, 1.5], colors=[col], alpha=float(alpha), zorder=zorder)
    if lw > 0:
        ax.contour(X, Y, np.nan_to_num(mf), levels=[0.5], colors=[col], linewidths=lw, zorder=zorder + 1)


def retina_binocular(phi, lam, phi0, ax_el, ax_az, other=None):
    """True for retinal points whose visual direction is in the binocular zone."""
    e, a = retina_to_visual(phi, lam, phi0, ax_el, ax_az)
    return in_binocular(e, a, ax_el, ax_az, other)


def polar_zone_fn(rec, ax_el, ax_az, other=None):
    """mask(X, Y) for the circle (azimuthal equal-area) retina plots: True inside the binocular zone."""
    rm = 2 * math.sin((rec.phi0 + math.pi / 2) / 2)

    def f(X, Y):
        rho = np.hypot(X, Y)
        phi = 2 * np.arcsin(np.clip(rho / 2, 0, 1)) - math.pi / 2
        lam = np.arctan2(Y, X)
        m = retina_binocular(phi.ravel(), lam.ravel(), vis_phi0(rec), ax_el, ax_az, other).reshape(X.shape).astype(float)
        m[rho > rm] = np.nan
        return m
    return f


def flat_zone_fn(rec, ax_el, ax_az, M=None, scale=None, other=None):
    """mask(X, Y) for the wholemount plots (coordinates in µm, after the optional rotation M)."""
    sc = scale or rec.scale or 1.0
    Mi = np.linalg.inv(M) if M is not None else None

    def f(X, Y):
        x, y = X.ravel(), Y.ravel()
        if Mi is not None:
            q = np.c_[x, y, np.ones_like(x)] @ Mi.T
            x, y = q[:, 0], q[:, 1]
        ph, la = flat_to_sphere(rec, np.c_[x / sc, y / sc])
        m = np.full(len(ph), np.nan)
        ok = np.isfinite(ph)
        m[ok] = retina_binocular(ph[ok], la[ok], vis_phi0(rec), ax_el, ax_az, other)
        return m.reshape(X.shape)
    return f


def cells_visual(rec, gi, o, od=None):
    """Visual (elevation, azimuth) in degrees of the cells of group gi (NaN for cells outside the outline)."""
    e, a, _ = eye_axis(rec, o, od)
    g = rec.groups[gi]
    el, az = retina_to_visual(g["phi"], g["lam"], vis_phi0(rec), e, a)
    return np.degrees(el), np.degrees(az)


def heat_raster(rec, dm, o, ax_el, ax_az):
    """Sample a polar density map (dm from strain_corrected_map / sphere_map) on the plot plane."""
    from scipy.interpolate import RegularGridInterpolator
    n = int(o["res"])
    if o["projection"] == "ortho":
        ext = [-1, 1, -1, 1]
        xs = np.linspace(-1, 1, n)
        ys = np.linspace(-1, 1, n)
    else:
        ext = [-math.pi, math.pi, -math.pi / 2, math.pi / 2]
        xs = np.linspace(-math.pi, math.pi, 2 * n)
        ys = np.linspace(-math.pi / 2, math.pi / 2, n)
    X, Y = np.meshgrid(xs, ys)
    el, az = unproject(X.ravel(), Y.ravel(), o)
    ok = np.isfinite(el)
    z = np.full(X.size, np.nan)
    phi, lam = visual_to_retina(el[ok], az[ok], vis_phi0(rec), ax_el, ax_az)
    rho_max = dm["rho_max"]
    px, py = D.polar_xy(phi, lam)
    inside = np.hypot(px, py) <= rho_max
    f = RegularGridInterpolator((dm["x"], dm["y"]), dm["z"], method="nearest", bounds_error=False,
                                fill_value=np.nan)
    zz = np.full(len(phi), np.nan)
    zz[inside] = f(np.c_[px[inside], py[inside]])
    z[ok] = zz
    return z.reshape(X.shape), ext


def _eye_list(rec, gi, dm, od, colour, eye2, o):
    """[(rec, group index, density map, optic disc, dot colour, axis el, axis az, note)] for one or two eyes."""
    e, a, note = eye_axis(rec, o, od)
    eyes = [dict(rec=rec, gi=gi, dm=dm, od=od, colour=colour, el=e, az=a, note=note)]
    if eye2 is not None:
        r2 = eye2["rec"]
        od2 = eye2.get("od")
        e2, a2, note2 = eye_axis(r2, o, od2)
        eyes.append(dict(rec=r2, gi=eye2.get("gi", 0), dm=eye2.get("dm"), od=od2,
                         colour=eye2.get("colour") or o.get("eye2_col") or "lime", el=e2, az=a2, note=note2,
                         label=eye2.get("label")))
    return eyes


def draw_visual(fig, rec, opts=None, gi=0, dm=None, heat_opts=None, od=None, colour=None, title=None, eye2=None):
    """Draw one eye (or two eyes of one animal) in visual space. dm: polar density map for the heatmap
    (None: dots only). heat_opts: the Heatmap tab's colour options (lut, range...). od: (phi, lam) of the
    optic disc. eye2: optional second eye, dict(rec, gi, dm, od, colour, label); each eye is aimed with the
    same settings (its azimuth sign from its side), and the binocular zone uses the real second axis."""
    from matplotlib.colors import LogNorm, Normalize
    o = dict(VIS_DEFAULTS)
    o.update(opts or {})
    bg = o["bg"]
    fg = "white" if bg == "black" else "black"
    fig.patch.set_facecolor("none" if bg == "transparent" else bg)
    if title is None:
        title = o["title"]
    top = 0.88 if title else 0.95
    eyes = _eye_list(rec, gi, dm, od, colour, eye2, o)
    two = len(eyes) == 2
    heat = o["show"] in ("heat", "both") and dm is not None
    show_cb = o["colorbar"] and heat
    bottom = 0.08 if two else 0.05
    ax = fig.add_axes([0.04, bottom, 0.78 if show_cb else 0.92, top - bottom])
    ax.set_facecolor("none" if bg == "transparent" else bg)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=12, fontweight="bold", color=fg)
    ax_el, ax_az = eyes[0]["el"], eyes[0]["az"]
    other = (eyes[1]["el"], eyes[1]["az"]) if two else None
    ortho = o["projection"] == "ortho"
    # heatmap
    if heat:
        h = dict(D.DEFAULT_OPTS)
        h.update(heat_opts or {})
        zs_all = [E["dm"]["z"] for E in eyes if E["dm"] is not None]
        zall = np.concatenate([np.ravel(z) for z in zs_all])
        zr = D.resolve_range(zall, h["scale_mode"], h["pmin"], h["pmax"], h["vmin"], h["vmax"], h["logscale"])
        cmap = D.get_cmap(h["lut"], h["nlev"], h["rev"])
        norm = LogNorm(vmin=zr[0], vmax=zr[1]) if h["logscale"] else Normalize(vmin=zr[0], vmax=zr[1])
        rasters = []
        for E in eyes:
            if E["dm"] is not None:
                z_, ext = heat_raster(E["rec"], E["dm"], o, E["el"], E["az"])
                rasters.append(z_)
        if len(rasters) == 1:
            z = rasters[0]
        else:
            z1, z2 = rasters
            f1, f2 = np.isfinite(z1), np.isfinite(z2)
            mode = o.get("overlap", "mean")
            if mode == "sum":
                z = np.where(f1 & f2, z1 + z2, np.where(f1, z1, z2))
            elif mode == "first":
                z = np.where(f1, z1, z2)
            else:
                z = np.where(f1 & f2, (z1 + z2) / 2, np.where(f1, z1, z2))
        im = ax.imshow(np.ma.masked_invalid(np.clip(z, zr[0], zr[1])), origin="lower", extent=ext, cmap=cmap,
                       norm=norm, interpolation="nearest", alpha=o["heat_alpha"], zorder=1)
        if show_cb:
            cax = fig.add_axes([0.86, 0.2, 0.025, 0.55])
            cb = fig.colorbar(im, cax=cax)
            cb.set_label(o["cb_label"], color=fg)
            cb.ax.tick_params(colors=fg)
    # grid
    step = float(o["grid_step"])
    gk = dict(color=o["grid_col"], alpha=o["grid_alpha"], zorder=2)
    if o["grid"]:
        azs = np.radians(np.linspace(-180, 180, 721))
        for e_ in np.arange(-90 + step, 90, step):
            _line(ax, np.full_like(azs, math.radians(e_)), azs, o, lw=1.2 if e_ == 0 else 0.5, **gk)
        els = np.radians(np.linspace(-90, 90, 361))
        for a_ in np.arange(-180, 180 + 1e-9, step):
            if not ortho and abs(a_) == 180:
                continue
            _line(ax, els, np.full_like(els, math.radians(a_)), o, lw=1.2 if a_ % 90 == 0 else 0.5, **gk)
    # boundary of the projection
    if ortho:
        th = np.linspace(0, 2 * math.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color=fg, lw=1.2, zorder=3)
        lim = (1.15, 1.15)
    else:
        e_ = np.linspace(-math.pi / 2, math.pi / 2, 200)
        ax.plot(np.r_[math.pi * np.cos(e_), -math.pi * np.cos(e_[::-1]), math.pi * np.cos(e_[:1])],
                np.r_[e_, e_[::-1], e_[:1]], color=fg, lw=1.2, zorder=3)
        lim = (math.pi * 1.08, math.pi / 2 * 1.15)
    ax.set_xlim(-lim[0], lim[0])
    ax.set_ylim(-lim[1], lim[1])
    # axis labels for the grid
    if o["grid"] and o.get("grid_labels", True):
        fs = 8
        if ortho:
            for a_ in (-60, -30, 0, 30, 60):
                x, y = project(np.array([math.radians(-2)]), np.array([math.radians(a_)]), o)
                if np.isfinite(x[0]):
                    ax.text(x[0], y[0], "%d°" % a_, fontsize=fs, color=o["grid_col"], ha="center", va="top", zorder=4)
        else:
            for a_ in range(-180, 181, 45):
                x, y = project(np.array([0.0]), np.array([math.radians(a_ if abs(a_) < 180 else a_ * 0.999)]), o)
                ax.text(x[0], -0.04, "%d°" % a_, fontsize=fs, color=o["grid_col"], ha="center", va="top", zorder=4)
            for e_ in (-45, 45):
                ax.text(-math.pi * math.cos(math.radians(e_)) - 0.08, math.radians(e_), "%d°" % e_, fontsize=fs,
                        color=o["grid_col"], ha="right", va="center", zorder=4)
    if o["side_labels"]:
        xl = -1.0 if o["left_on_left"] else 1.0
        yy = lim[1] * 0.97
        xx = lim[0] * 0.92
        ax.text(xl * xx, yy, "left visual field", ha="right" if xl > 0 else "left", va="top", fontsize=9,
                color=fg, style="italic")
        ax.text(-xl * xx, yy, "right visual field", ha="left" if xl > 0 else "right", va="top", fontsize=9,
                color=fg, style="italic")
    # binocular zone: overlap of the two eyes' fields (the second eye's real axis, else the mirror image)
    if o["binocular"]:
        n = int(o["res"])
        if ortho:
            bx, by = np.linspace(-1, 1, n), np.linspace(-1, 1, n)
        else:
            bx, by = np.linspace(-math.pi, math.pi, 2 * n), np.linspace(-math.pi / 2, math.pi / 2, n)
        BX, BY = np.meshgrid(bx, by)
        be, ba = unproject(BX.ravel(), BY.ravel(), o)
        ok = np.isfinite(be)
        m = np.zeros(BX.size, bool)
        m[ok] = in_binocular(be[ok], ba[ok], ax_el, ax_az, other)
        m = m.reshape(BX.shape)
        mf = m.astype(float)
        mf[~ok.reshape(m.shape)] = np.nan
        draw_zone(ax, BX, BY, mf, o["bino_col"], o["bino_alpha"], lw=2.0)
        if not two:
            # edge of the (assumed) other eye's field: great circle 90 deg from its axis
            _, a2 = binocular_axes(ax_el, ax_az)
            u = np.cross(a2, [0, 0, 1.0])
            u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([1.0, 0, 0])
            w = np.cross(a2, u)
            t = np.linspace(0, 2 * math.pi, 721)
            C = np.outer(np.cos(t), u) + np.outer(np.sin(t), w)
            ce, ca = c2s(C)
            _line(ax, ce, ca, o, color=o["bino_col"], lw=1.4, ls="--", zorder=5)
        wdt = binocular_width(ax_el, ax_az, other=other)
        ax.text(0.99, 0.01, ("binocular zone (both eyes' real axes): %.0f° wide at the horizon" if two else
                             "binocular zone (other eye assumed mirror-symmetric): %.0f° wide at the horizon")
                % wdt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=o["bino_col"])
    from .figures import mplcol
    for k, E in enumerate(eyes):
        r_, e_ax, a_ax = E["rec"], E["el"], E["az"]
        phi0 = vis_phi0(r_)
        # eye: rim and tears
        lam_rim = np.linspace(0, 2 * math.pi, 721)
        if o["rim"]:
            e_, a_ = retina_to_visual(np.full_like(lam_rim, phi0), lam_rim, phi0, e_ax, a_ax)
            _line(ax, e_, a_, o, color=fg if k == 0 else mplcol(E["colour"]), lw=1.3, ls="--", zorder=5)
            if r_.phi0 < phi0 - 1e-6:
                # the tissue stops short of the eye's rim (peripheral retina missing)
                e_, a_ = retina_to_visual(np.full_like(lam_rim, r_.phi0), lam_rim, phi0, e_ax, a_ax)
                _line(ax, e_, a_, o, color="#777777", lw=1.1, ls=":", zorder=5)
        if o["tears"]:
            for sp_, sl_ in r_.seams:
                e_, a_ = retina_to_visual(sp_, sl_, phi0, e_ax, a_ax)
                _line(ax, e_, a_, o, color="#d62728", lw=1.0, zorder=5)
        # cells
        if o["show"] in ("dots", "both") and r_.groups:
            g = r_.groups[min(E["gi"], len(r_.groups) - 1)]
            ok = np.isfinite(g["phi"])
            e_, a_ = retina_to_visual(g["phi"][ok], g["lam"][ok], phi0, e_ax, a_ax)
            x, y = project(e_, a_, o)
            col = E["colour"] if k == 1 else (E["colour"] or o["pt_col"] or g["colour"])
            ax.plot(x, y, ".", color=mplcol(col), ms=o["pt_size"], alpha=o["pt_alpha"], mew=0, zorder=6)
        # optic axis, optic disc and pole labels
        if o["pole"]:
            x, y = project(np.array([e_ax]), np.array([a_ax]), o)
            ax.plot(x, y, "*", color=fg, ms=12, mec="white" if fg == "black" else "black", mew=0.6, zorder=7)
        if o["od_marker"] and E["od"] is not None:
            e_, a_ = retina_to_visual(np.array([E["od"][0]]), np.array([E["od"][1]]), phi0, e_ax, a_ax)
            x, y = project(e_, a_, o)
            ax.plot(x, y, "o", mfc="none", mec="#e000e0", ms=10, mew=2, zorder=7)
            ax.text(x[0], y[0], "  OD", color="#e000e0", fontsize=9, fontweight="bold", va="center", zorder=7)
        if o["labels"]:
            nas = math.pi if r_.side == "Left" else 0.0
            off = math.radians(7)
            for lab, l_ in (("N", nas), ("D", math.pi / 2), ("T", nas + math.pi), ("V", 3 * math.pi / 2)):
                e_, a_ = retina_to_visual(np.array([phi0 + off]), np.array([l_]), phi0, e_ax, a_ax)
                x, y = project(e_, a_, o)
                if np.isfinite(x[0]):
                    ax.text(x[0], y[0], lab, fontweight="bold", ha="center", va="center", fontsize=o["label_size"],
                            color=fg, zorder=8)
        note = E["note"]
        if r_.phi0 < phi0 - 1e-6:
            note += "; tissue reaches %.1f° of the eye's %.1f° rim (dotted line)" % (
                math.degrees(r_.phi0) + 90, math.degrees(phi0) + 90)
        lab = "%s eye" % r_.side
        if k == 1 and E.get("label"):
            lab += " (%s)" % E["label"]
        if heat or o["show"] in ("dots", "both"):
            if r_.groups:
                lab += ", cells: %s" % r_.groups[min(E["gi"], len(r_.groups) - 1)]["name"]
            if o.get("dens_note") and heat:
                lab += ", density: %s" % o["dens_note"]
        fig.text(0.02, 0.01 + 0.03 * (len(eyes) - 1 - k), "%s; %s" % (lab, note), fontsize=7 if two else 8,
                 color=fg if k == 0 else mplcol(E["colour"]), ha="left", va="bottom")
    if two and heat and len([E for E in eyes if E["dm"] is not None]) == 2:
        ax.text(0.01, 0.01, {"sum": "where both eyes see: densities added", "first": "where both eyes see: "
                             "first eye shown"}.get(o.get("overlap"), "where both eyes see: mean of the two eyes"),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=fg)
    return ax


def write_cells_csv(path, rec, o, od=None, eye2=None):
    """All cells with their retinal and visual coordinates (degrees) for the given aim. With a second eye
    (dict(rec, od, label)) an "eye" column is added and the binocular test uses both eyes' real axes."""
    import csv
    e, a, note = eye_axis(rec, o, od)
    eyes = [(rec, e, a, rec.side)]
    other = {}
    if eye2 is not None:
        r2 = eye2["rec"]
        e2, a2, note2 = eye_axis(r2, o, eye2.get("od"))
        eyes.append((r2, e2, a2, r2.side + (" (%s)" % eye2["label"] if eye2.get("label") else "")))
        other = {0: (e2, a2), 1: (e, a)}
        note += "; second eye: " + note2
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow((["eye"] if eye2 is not None else []) +
                   ["group", "retina_phi_deg", "retina_lambda_deg", "elevation_deg", "azimuth_deg", "binocular"])
        for k, (r_, e_, a_, lab) in enumerate(eyes):
            for g in r_.groups:
                el, az = retina_to_visual(g["phi"], g["lam"], vis_phi0(r_), e_, a_)
                bz = in_binocular(el, az, e_, a_, other.get(k))
                for p, l, ee, aa, b in zip(g["phi"], g["lam"], el, az, bz):
                    w.writerow(([lab] if eye2 is not None else []) + [g["name"]] +
                               ["%.4f" % math.degrees(v) if np.isfinite(v) else "NA" for v in (p, l, ee, aa)]
                               + ["TRUE" if (b and np.isfinite(ee)) else "FALSE"])
    return note
