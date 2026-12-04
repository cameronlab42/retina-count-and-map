"""Tab 7 Brightness: every stain's cells coloured by their mean grey, normalised to the brightest cells.

1.0 = a high percentile (default the 99th) of the mean grey of that stain's kept cells, so one very bright
outlier does not set the scale. Cells above it are drawn at 1. Shown on the flat-mount and, when the
image's RetinaMap folder has been reconstructed, on the reconstructed retina (polar plot)."""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

from . import imageio
from .project import _safe, count_dir, count_list, load_channel_names

CMAPS = ("inferno", "magma", "viridis", "plasma", "cividis", "turbo", "jet")


def read_kept_cells(d):
    """x, y (image px) and mean grey of the kept cells saved in a channel folder (cells.npz +
    cells_review.npz). Returns None if the folder has no cells."""
    try:
        z = np.load(os.path.join(d, "cells.npz"))
    except Exception:
        return None
    num = z["num"]
    x, y, mean = list(num[:, 0]), list(num[:, 1]), list(num[:, 5])
    status = [str(v) for v in z["status"]] if "status" in z.files else ["keep"] * len(x)
    try:
        r = np.load(os.path.join(d, "cells_review.npz"))
        if int(r["n_static"]) == len(x):
            for a in r["added"]:
                x.append(a[0]); y.append(a[1]); mean.append(a[3])
            status = [str(v) for v in r["status"]]
    except Exception:
        pass
    k = np.array([s == "keep" for s in status[:len(x)]], bool)
    if not k.any():
        return None
    return np.asarray(x, float)[k], np.asarray(y, float)[k], np.asarray(mean, float)[k]


def stain_name(d, default):
    try:
        with open(os.path.join(d, "project.json")) as f:
            return (json.load(f).get("settings") or {}).get("stain") or default
    except Exception:
        return default


def gather(proj):
    """One entry per count that has kept cells: dict(channel, name, x, y, mean). The count that is
    open is taken from memory (it may have review changes that are not on disk yet). A channel can
    hold more than one count (e.g. large and small TH cells); each is its own entry."""
    out = []
    n = proj.src.info["n_channels"]
    base = imageio.default_project_dir(proj.image_path)
    for cnt in count_list(proj.image_path, n):
        i, nm0 = cnt["channel"], cnt["name"]
        if i == proj.channel and nm0 == proj.channel_name:
            kept = [c for c in proj.cells if c["status"] == "keep"]
            if not kept:
                continue
            nm = proj.model.settings.get("stain") or (proj.channel_name if proj.named else "cells")
            out.append(dict(channel=i, name=nm, x=np.array([c["x"] for c in kept], float),
                            y=np.array([c["y"] for c in kept], float),
                            mean=np.array([c["mean"] for c in kept], float)))
        else:
            d = count_dir(base, nm0, proj.multi, cnt["extra"])
            r = read_kept_cells(d)
            if r is None:
                continue
            out.append(dict(channel=i, name=stain_name(d, nm0), x=r[0], y=r[1], mean=r[2]))
    return out


def normalise(mean, pct=99.0):
    """(normalised values, reference grey). NaN means (cells loaded from a ROI file) stay NaN."""
    ok = np.isfinite(mean)
    if not ok.any():
        return np.full_like(mean, np.nan), float("nan")
    ref = float(np.percentile(mean[ok], pct))
    if ref <= 0:
        ref = float(np.nanmax(mean)) or 1.0
    return mean / ref, ref


# ---------------------------------------------------------------- RetinaMap reconstruction
def retinamap_dir(app_dir_):
    from . import settings as S
    rm = S.get("retinamap_dir") or os.path.join(os.path.dirname(app_dir_), "RetinaMap")
    if not os.path.isdir(os.path.join(rm, "retinamap")) and os.path.isdir(os.path.join(os.path.dirname(app_dir_), "retinamap")):
        rm = os.path.dirname(app_dir_)
    return rm if os.path.isdir(os.path.join(rm, "retinamap")) else None


def import_retinamap(app_dir_):
    rm = retinamap_dir(app_dir_)
    if rm is None:
        raise ImportError("RetinaMap was not found next to CellCount")
    if rm not in sys.path:
        sys.path.insert(0, rm)
    try:
        import triangle  # noqa: F401
    except ImportError:
        import types
        stub = types.ModuleType("triangle")
        stub.triangulate = lambda *a, **k: (_ for _ in ()).throw(ImportError("triangle is not installed"))
        sys.modules["triangle"] = stub    # plotting a saved reconstruction does not use it
    from retinamap import folder as RF, figures as RFig, density as RD
    return RF, RFig, RD


def default_folder(proj):
    return os.path.join(proj.out_dir, "RetinaMap_" + proj.stem_image)


def load_reconstruction(folder, app_dir_):
    RF, _, _ = import_retinamap(app_dir_)
    p = os.path.join(folder, "reconstruction.npz")
    if not os.path.exists(p):
        return None
    return RF.SavedReconstruction.load(p, folder=folder)


def to_sphere(rec, x, y):
    """Image-pixel cell positions -> (phi, lam) on the reconstructed retina, exactly as RetinaMap places
    cells (barycentric position in the flat mesh triangle, carried to the sphere). NaN outside the outline.
    Assumes the folder is at the image's own pixel size (as CellCount makes it)."""
    import matplotlib.tri as mtri
    F = np.column_stack([x, rec.offset - np.asarray(y, float)])
    P, T = rec.mesh_P, rec.mesh_T
    tf = mtri.Triangulation(P[:, 0], P[:, 1], T).get_trifinder()
    t = tf(F[:, 0], F[:, 1])
    phi = np.full(len(F), np.nan)
    lam = np.full(len(F), np.nan)
    ok = t >= 0
    if ok.any():
        Tk = T[t[ok]]
        a, b, c = P[Tk[:, 0]], P[Tk[:, 1]], P[Tk[:, 2]]
        v0, v1, v2 = b - a, c - a, F[ok] - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        w1 = (d11 * d20 - d01 * d21) / den
        w2 = (d00 * d21 - d01 * d20) / den
        w0 = 1 - w1 - w2
        ph, la = rec.mesh_phi, rec.mesh_lam
        X, Y, Z = np.cos(ph) * np.cos(la), np.cos(ph) * np.sin(la), np.sin(ph)
        it = lambda A: w0 * A[Tk[:, 0]] + w1 * A[Tk[:, 1]] + w2 * A[Tk[:, 2]]
        xs, ys, zs = it(X), it(Y), it(Z)
        nn = np.sqrt(xs * xs + ys * ys + zs * zs)
        phi[ok] = np.arcsin(np.clip(zs / nn, -1, 1))
        lam[ok] = np.arctan2(ys, xs)
    return phi, lam


# ---------------------------------------------------------------- drawing
def draw(fig, st, pct, contour=None, um_per_px=None, rec=None, app_dir_=None, cmap="inferno", dot=6.0,
         title=None, grid=True):
    """Flat-mount (and the reconstruction if rec is given) coloured by normalised mean grey."""
    from matplotlib.colors import Normalize
    norm_v, ref = normalise(st["mean"], pct)
    ok = np.isfinite(norm_v)
    val = np.clip(norm_v, 0, 1)
    order = np.argsort(np.where(ok, val, -1))        # brightest drawn last (on top)
    order = order[ok[order]]
    nrm = Normalize(0, 1)
    fig.clf()
    n_above = int((norm_v[ok] > 1).sum())
    head = title or st["name"]
    fig.suptitle("%s: mean grey normalised to the brightest cells\n1.0 = %g%s percentile of mean grey (%.1f); "
                 "%d cells; %d above 1 drawn at 1" % (head, pct, _ord(pct), ref, int(ok.sum()), n_above),
                 fontsize=11)
    sc = None
    if rec is not None:
        _, RFig, RD = import_retinamap(app_dir_)
        sf = fig.subfigures(1, 2, wspace=0.0)
        RFig.draw_recon_flat(sf[0], rec, img=None, grid=grid, cells=False, grid_alpha=0.35, outline_lw=1.2)
        axF = sf[0].axes[0]
        sc = axF.scatter(st["x"][order], rec.offset - st["y"][order], c=val[order], cmap=cmap, norm=nrm,
                         s=dot, linewidths=0, zorder=5)
        RFig.draw_recon_polar(sf[1], rec, grid=grid, cells=False, tears=True, grid_alpha=0.5, tear_lw=1.2,
                              grid_labels=grid)
        axP = sf[1].axes[0]
        phi, lam = st.get("phi"), st.get("lam")
        if phi is None:
            phi, lam = to_sphere(rec, st["x"], st["y"])
            st["phi"], st["lam"] = phi, lam
        o2 = order[np.isfinite(phi[order])]
        x, y = RD.polar_xy(phi[o2], lam[o2])
        axP.scatter(x, y, c=val[o2], cmap=cmap, norm=nrm, s=dot * 1.2, linewidths=0, zorder=5)
        for a in (axF, axP):
            a.set_position([0.02, 0.04, 0.86, 0.80])
        axF.set_title("Flat-mount", fontsize=10)
        axP.set_title("Reconstructed retina", fontsize=10)
        cax = fig.add_axes([0.935, 0.15, 0.011, 0.6])
    else:
        ax = fig.add_axes([0.04, 0.04, 0.84, 0.80])
        ax.set_aspect("equal")
        ax.axis("off")
        if contour is not None and len(contour) > 2:
            C = np.asarray(contour, float)
            ax.plot(np.r_[C[:, 0], C[:1, 0]], np.r_[C[:, 1], C[:1, 1]], color="black", lw=1.2)
        sc = ax.scatter(st["x"][order], st["y"][order], c=val[order], cmap=cmap, norm=nrm, s=dot, linewidths=0)
        ax.invert_yaxis()
        if um_per_px:
            xs = np.r_[st["x"], (np.asarray(contour)[:, 0] if contour is not None and len(contour) else [])]
            ys = np.r_[st["y"], (np.asarray(contour)[:, 1] if contour is not None and len(contour) else [])]
            span = max(np.ptp(xs), np.ptp(ys))
            L = _nice(0.2 * span * um_per_px)
            x1, y1 = xs.max(), ys.max() + 0.04 * span
            ax.plot([x1 - L / um_per_px, x1], [y1, y1], color="black", lw=3, solid_capstyle="butt")
            ax.text(x1 - L / um_per_px / 2, y1 + 0.015 * span, ("%g mm" % (L / 1000)) if L >= 1000 else "%g µm" % L,
                    ha="center", va="top", fontsize=9)
            ax.set_ylim(y1 + 0.06 * span, ys.min() - 0.03 * span)
        ax.set_title("Flat-mount (as imaged)", fontsize=10)
        cax = fig.add_axes([0.90, 0.15, 0.015, 0.6])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Mean grey / %g%s percentile (capped at 1)" % (pct, _ord(pct)))
    return ref


def _ord(p):
    p = int(round(p))
    return "th" if 10 <= p % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(p % 10, "th")


def _nice(v):
    e = 10 ** math.floor(math.log10(max(v, 1e-9)))
    for m in (5, 2, 1):
        if v >= m * e:
            return m * e
    return e


def write_csv(path, stains, pct, um_per_px):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stain", "x_px", "y_px", "x_um", "y_um", "mean_grey", "reference_grey", "percentile",
                    "normalised_grey", "phi_deg", "lambda_deg"])
        for st in stains:
            nv, ref = normalise(st["mean"], pct)
            phi, lam = st.get("phi"), st.get("lam")
            for i in range(len(st["x"])):
                ph = phi[i] if phi is not None else float("nan")
                la = lam[i] if lam is not None else float("nan")
                w.writerow([st["name"], "%.1f" % st["x"][i], "%.1f" % st["y"][i], "%.2f" % (st["x"][i] * um_per_px),
                            "%.2f" % (st["y"][i] * um_per_px), "%.2f" % st["mean"][i], "%.2f" % ref, "%g" % pct,
                            "%.4f" % nv[i], "" if not np.isfinite(ph) else "%.4f" % math.degrees(ph),
                            "" if not np.isfinite(la) else "%.4f" % math.degrees(la)])
