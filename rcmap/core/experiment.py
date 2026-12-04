"""An experiment: many retina folders with group labels (e.g. light pulse vs dark, ND0 to ND7), analysed together.

experiment.json (anywhere; retina folders are stored relative to it when they sit below it):
    {"name": ..., "factor": "group", "retinas": [{"folder", "group", "include", "counts": {exp count: retina count}}],
     "settings": {...}}

Maps are density on the eye (cells/mm² on the reconstructed eye cup) put on one shared polar grid:
x = rho cos(lambda), y = rho sin(lambda), rho = 2 sin(angle from pole / 2) (equal-area, as in every polar view).
Left eyes can be mirrored into the right-eye layout (nasal on the right) so both eyes pool.

Group comparison per grid point: Welch t, with a permutation test of the retinas' group labels that takes the
largest |t| over the map in each permutation, so the p values are corrected for testing every point
(family-wise error; Nichols & Holmes 2002, Hum Brain Mapp 15:1-25). The retina is the unit of replication.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re

import numpy as np

from . import summary as S

VERSION = 1


def _norm(s):
    return re.sub(r"[^a-z0-9+\-]", "", str(s).lower())


class Experiment:
    def __init__(self, path=None):
        self.path = path
        self.name = ""
        self.factor = "group"
        self.retinas = []
        self.settings = {}

    # ------------------------------------------------------------------ files
    @property
    def folder(self):
        return os.path.dirname(os.path.abspath(self.path)) if self.path else os.getcwd()

    def abs_folder(self, r):
        f = r["folder"]
        return f if os.path.isabs(f) else os.path.normpath(os.path.join(self.folder, f))

    def _rel(self, folder):
        folder = os.path.abspath(folder)
        try:
            rel = os.path.relpath(folder, self.folder)
        except ValueError:            # another drive on Windows
            return folder
        return folder if rel.startswith("..") else rel

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        e = cls(path)
        e.name = d.get("name", "")
        e.factor = d.get("factor", "group")
        e.retinas = [dict(folder=r["folder"], group=r.get("group", ""), include=bool(r.get("include", True)),
                          counts=dict(r.get("counts") or {}), flip=bool(r.get("flip", False))) for r in d.get("retinas", [])]
        e.settings = dict(d.get("settings") or {})
        return e

    def save(self, path=None):
        if path:
            old = self.folder
            absf = [r["folder"] if os.path.isabs(r["folder"]) else os.path.normpath(os.path.join(old, r["folder"]))
                    for r in self.retinas]
            self.path = path
            for r, f in zip(self.retinas, absf):
                r["folder"] = self._rel(f)
        from .. import __version__
        d = dict(version=VERSION, app_version=__version__, name=self.name, factor=self.factor,
                 retinas=self.retinas, settings=self.settings)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)
        os.replace(tmp, self.path)

    def add(self, folder, group=""):
        f = self._rel(folder)
        if any(os.path.normpath(self.abs_folder(r)) == os.path.normpath(os.path.abspath(folder)) for r in self.retinas):
            return False
        self.retinas.append(dict(folder=f, group=group, include=True, counts={}, flip=False))
        return True

    def groups(self, included=True):
        out = []
        for r in self.retinas:
            if (r["include"] or not included) and r["group"] not in out:
                out.append(r["group"])
        return out

    # ------------------------------------------------------------------ settings store (for the Controls panel)
    def get(self, key, default=None):
        return self.settings.get(key, default)

    def set(self, key, value, layer=None):
        self.settings[key] = value


def find_retina_folders(top, max_depth=4):
    """Retina folders (with a retina.json) at or below `top`."""
    out = []
    top = os.path.abspath(top)
    base = top.rstrip(os.sep).count(os.sep)
    for d, subs, files in os.walk(top):
        if "retina.json" in files:
            out.append(d)
            subs[:] = []
            continue
        if d.count(os.sep) - base >= max_depth:
            subs[:] = []
        subs[:] = [s for s in subs if not s.startswith(".") and s not in ("counts", "reconstruction", "results")]
    return sorted(out)


def match_count(want, available, chosen=None):
    """The retina's count to use for experiment count `want`: the one chosen, else the same name, else the same
    name ignoring case, spaces and punctuation, else None."""
    if chosen and chosen in available:
        return chosen
    if want in available:
        return want
    w = _norm(want)
    hits = [a for a in available if _norm(a) == w]
    return hits[0] if len(hits) == 1 else None


# ====================================================================================== one retina
STAMP_FILES = ("retina.json", "geometry.json", "cells.csv", "style.json",
               os.path.join("reconstruction", "reconstruction.json"), os.path.join("reconstruction", "reconstruction.npz"))


def folder_stamp(folder):
    """Modification times and sizes of the files a RetinaData reads: changes when the retina is edited."""
    out = []
    for n in STAMP_FILES:
        try:
            st = os.stat(os.path.join(folder, n))
            out.append((n, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((n, None, None))
    return tuple(out)


class RetinaData:
    """A retina opened for the experiment: project, oriented reconstruction (or None) and a short status."""

    def __init__(self, folder):
        from .project import RetinaProject
        from . import recon as RC
        self.folder = folder
        self.stamp = folder_stamp(folder)
        self.project = RetinaProject.load(folder)
        self.recon = RC.Reconstructed.load(folder)
        self.status = ""
        self.rec = None
        if self.recon is None:
            self.status = "not reconstructed"
        else:
            why = self.recon.stale(self.project)
            self.status = "out of date" if why else "ok"
            self.rec = self.recon.oriented(self.project)

    @property
    def name(self):
        return self.project.profile.name or os.path.basename(self.folder)

    @property
    def eye(self):
        return self.project.profile.eye or "Right"

    def counts(self):
        return self.project.cells.counts()


def _cells_key(rd, count):
    t = rd.project.cells
    m = t.select(count)
    xy = t.xy(m)
    h = hashlib.sha1(np.round(xy, 2).tobytes()).hexdigest()[:12]
    return h


def retina_map(rd, count, method="strain", bw=300, rim=75, grid=120, cache_dir=None):
    """Density map of one count of one retina on its own polar grid (cached on disk)."""
    from retinamap import density as D
    rec = rd.rec
    names = [g["name"] for g in rec.groups]
    gi = names.index(count)
    key = "%s_%s_%s_%d_%d_%d_%s_%s" % (_norm(count)[:20], method, rd.recon.meta.get("fingerprint", ""), bw, rim, grid,
                                      _cells_key(rd, count), "%.4f" % rd.recon.rotation(rd.project.profile,
                                                                                         rd.project.geometry))
    f = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        f = os.path.join(cache_dir, "map_%s.npz" % hashlib.sha1(key.encode()).hexdigest()[:20])
        if os.path.exists(f):
            try:
                z = np.load(f)
                return dict(x=z["x"], y=z["y"], z=z["z"], rho_max=float(z["rho_max"]), n_in=int(z["n_in"]))
            except Exception:
                pass
    if method == "strain":
        dm = D.strain_corrected_map(rec, gi, bw, grid, rim)
    else:
        dm = D.sphere_map(rec, gi, bw, grid, rim)
    out = dict(x=dm["x"], y=dm["y"], z=dm["z"], rho_max=float(dm["rho_max"]), n_in=int(dm["n_in"]))
    if f:
        try:
            np.savez_compressed(f, **out)
        except OSError:
            pass
    return out


def common_grid(rho_max, n):
    xs = np.linspace(-rho_max, rho_max, n)
    return xs


def resample(m, xs, mirror=False):
    """A retina's map on the shared grid xs (ij indexing, z[i, j] at (xs[i], xs[j])); NaN where it has no tissue."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((m["x"], m["y"]), m["z"], bounds_error=False, fill_value=np.nan, method="linear")
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    if mirror:
        X = -X
    return f(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)


def rho_of_deg(deg):
    return 2 * np.sin(np.radians(deg) / 2)


def deg_of_rho(rho):
    return np.degrees(2 * np.arcsin(np.clip(rho / 2, 0, 1)))


# ====================================================================================== the analysis
class Result:
    """Maps on the shared grid for one count: per retina, group means, n per point, and what went in."""

    def __init__(self):
        self.xs = None
        self.maps = []          # one dict per retina: name, group, eye, z (shared grid), n_in
        self.skipped = []       # (retina, reason)
        self.settings = {}

    def groups(self):
        out = []
        for m in self.maps:
            if m["group"] not in out:
                out.append(m["group"])
        return out

    def stack(self, group=None):
        ms = [m for m in self.maps if group is None or m["group"] == group]
        if not ms:
            return np.zeros((0,) + (len(self.xs), len(self.xs)))
        return np.stack([m["z"] for m in ms])

    def mean(self, group, min_n=1):
        Z = self.stack(group)
        n = np.sum(np.isfinite(Z), axis=0)
        import warnings
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(Z, axis=0) if len(Z) else np.full((len(self.xs),) * 2, np.nan)
        mu[n < max(1, min_n)] = np.nan
        return mu, n

    def sem(self, group, min_n=2):
        Z = self.stack(group)
        n = np.sum(np.isfinite(Z), axis=0)
        with np.errstate(invalid="ignore"):
            s = np.nanstd(Z, axis=0, ddof=1) / np.sqrt(n)
        s[n < max(2, min_n)] = np.nan
        return s


def analyse(exp, count, retina_data=None, method="strain", bw=300, rim=75, grid=120, relative=False,
            mirror_left=True, progress=None, should_stop=None):
    """Maps of `count` for every included retina of the experiment, on one shared grid."""
    progress = progress or (lambda msg, frac: None)
    res = Result()
    res.settings = dict(count=count, method=method, bw=bw, rim=rim, grid=grid, relative=relative,
                        mirror_left=mirror_left)
    cache = os.path.join(exp.folder, "experiment_cache")
    rows = [r for r in exp.retinas if r["include"]]
    own = []
    for i, r in enumerate(rows):
        if should_stop and should_stop():
            raise RuntimeError("Stopped.")
        f = exp.abs_folder(r)
        progress("Map %d of %d: %s" % (i + 1, len(rows), os.path.basename(f)), i / max(1, len(rows)))
        try:
            rd = (retina_data or {}).get(f) or RetinaData(f)
        except Exception as e:
            res.skipped.append((os.path.basename(f), "could not be opened (%s)" % e))
            continue
        if rd.rec is None:
            res.skipped.append((rd.name, "not reconstructed"))
            continue
        c = match_count(count, rd.counts(), r["counts"].get(count))
        if c is None:
            res.skipped.append((rd.name, "has no count matching %s" % count))
            continue
        m = retina_map(rd, c, method, bw, rim, grid, cache)
        own.append((r, rd, c, m))
    if not own:
        return res
    rho = max(m["rho_max"] for *_, m in own)
    res.xs = common_grid(rho, grid)
    for r, rd, c, m in own:
        flip = bool(r.get("flip"))
        mirror = (mirror_left and rd.eye != "Right") != flip
        z = resample(m, res.xs, mirror=mirror)
        # which way round the map now is: "Right" = nasal on the right
        # (a flipped retina is treated as the other eye: its eye label is taken to be wrong)
        right = (rd.eye == "Right") != flip
        layout = "Right" if right != mirror else "Left"
        if relative:
            mu = np.nanmean(z)
            z = 100 * z / mu if mu and np.isfinite(mu) else z * np.nan
        res.maps.append(dict(name=rd.name, folder=rd.folder, group=r["group"], eye=rd.eye, flip=flip, layout=layout,
                             count=c, z=z, mirror=mirror,
                             n_in=m["n_in"], rim_deg=math.degrees(rd.rec.phi0) + 90, status=rd.status))
    progress("Maps done", 1.0)
    return res


def cells_on_panel(rd, count, mirror=False):
    """A retina's cells of `count` on the polar panel (x, y in the units of the shared grid, after the same
    left/right mirror as its map)."""
    from retinamap.density import polar_xy
    names = [g["name"] for g in rd.rec.groups]
    if count not in names:
        return np.zeros(0), np.zeros(0)
    g = rd.rec.groups[names.index(count)]
    ph, la = np.asarray(g["phi"], float), np.asarray(g["lam"], float)
    ok = np.isfinite(ph) & np.isfinite(la)
    x, y = polar_xy(ph[ok], la[ok])
    return (-x if mirror else x), y


def _flat_tf(rd, mirror=False):
    """Transform from the flat frame to the experiment's wholemount panel (dorsal up, nasal on the same side
    as the polar panel, um from the optic pole). Returns (function on Nx2, x sign, dorsal point)."""
    from retinamap import density as D
    rec = rd.rec
    sc = rec.scale or 1.0
    rot, th, dorsal = D.dorsal_rotation(rec)
    ctr = rec.mesh_P[np.argmin(rec.mesh_phi)] * sc
    P = rec.mesh_P * sc
    Pr = rot(P) if rot is not None else P
    px, py = D.polar_xy(rec.mesh_phi, rec.mesh_lam)
    if mirror:
        px = -px
    fx = Pr[:, 0] - ctr[0]
    sgn = 1.0 if np.nansum(fx * px) >= 0 else -1.0

    def tf(Q):
        Q = np.asarray(Q, float)[:, :2]
        Q = rot(Q) if rot is not None else Q
        return np.c_[sgn * (Q[:, 0] - ctr[0]), Q[:, 1] - ctr[1]]

    return tf, sgn, dorsal


def flat_cells(rd, count, mirror=False):
    """A retina's cells of `count` on its wholemount panel (um), or an empty array."""
    rec = rd.rec
    names = [g["name"] for g in rec.groups]
    if count not in names:
        return np.zeros((0, 2))
    xy = rec.groups[names.index(count)]["flat"]
    if not len(xy):
        return np.zeros((0, 2))
    tf, _, _ = _flat_tf(rd, mirror)
    return tf(np.asarray(xy, float) * (rec.scale or 1.0))


def flat_panel(rd, count, mirror=False, bw=300, rim=75, grid=120, cache_dir=None):
    """The wholemount (flat-mount) of one retina for the experiment panels: dorsal turned up, and turned over
    left-right when needed so nasal is on the same side as in its polar panel. Coordinates in um from the
    optic pole, so every retina is drawn at the same scale. Returns the flat density dict (x, y, z, outline,
    cutseg, pts, region) of retinamap.density.flat_density_map, plus 'dorsal'."""
    from retinamap import density as D
    rec = rd.rec
    names = [g["name"] for g in rec.groups]
    gi = names.index(count)
    sc = rec.scale or 1.0
    tf, sgn, dorsal = _flat_tf(rd, mirror)
    key = None
    f = None
    if cache_dir:
        key = "flat_%s_%s_%d_%d_%d_%s_%d" % (_norm(count)[:20], rd.recon.meta.get("fingerprint", ""), bw, rim, grid,
                                            _cells_key(rd, count), int(sgn))
        key += "_%.4f" % rd.recon.rotation(rd.project.profile, rd.project.geometry)
        f = os.path.join(cache_dir, "flat_%s.npz" % hashlib.sha1(key.encode()).hexdigest()[:20])
        if os.path.exists(f):
            try:
                z = np.load(f)
                return {k: z[k] for k in z.files}
            except Exception:
                pass
    dm = D.flat_density_map(rec, gi, bw, grid, rim, rotate=tf)
    out = dict(x=dm["x"], y=dm["y"], z=dm["z"], outline=dm["outline"], cutseg=dm["cutseg"], pts=dm["pts"],
               region=dm["region"], h=np.float64(dm["h"]),
               allpts=(tf(rec.groups[gi]["flat"] * sc) if len(rec.groups[gi]["flat"]) else np.zeros((0, 2))),
               dorsal=(tf(np.array([dorsal]))[0] if dorsal is not None else np.array([np.nan, np.nan])))
    if f:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(f, **out)
        except OSError:
            pass
    return out


def welch_t(A, B):
    """Welch t per grid point for stacks A (nA x ...) and B; NaN where either group has fewer than 2 values."""
    import warnings
    nA, nB = np.sum(np.isfinite(A), 0), np.sum(np.isfinite(B), 0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mA, mB = np.nanmean(A, 0), np.nanmean(B, 0)
        vA, vB = np.nanvar(A, 0, ddof=1), np.nanvar(B, 0, ddof=1)
        t = (mA - mB) / np.sqrt(vA / nA + vB / nB)
    t[(nA < 2) | (nB < 2)] = np.nan
    return t


def group_test(res, ga, gb, n_perm=5000, seed=0, min_n=None):
    """Difference A - B, Welch t and family-wise corrected p per grid point by permuting the retinas' labels.
    Only points where every retina of both groups has tissue are tested (min_n: fewer needed)."""
    A, B = res.stack(ga), res.stack(gb)
    nA, nB = len(A), len(B)
    out = dict(ga=ga, gb=gb, nA=nA, nB=nB)
    import warnings
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["diff"] = np.nanmean(A, 0) - np.nanmean(B, 0) if nA and nB else None
        out["pct"] = 100 * out["diff"] / np.nanmean(B, 0) if nA and nB else None
    if nA < 2 or nB < 2:
        out["note"] = "Each group needs at least 2 retinas for a test (%s: %d, %s: %d)." % (ga, nA, gb, nB)
        return out
    Z = np.concatenate([A, B])
    need = Z.shape[0] if min_n is None else min_n
    cover = np.sum(np.isfinite(Z), 0)
    use = cover >= need
    if min_n is None:
        use &= np.all(np.isfinite(Z), 0)
    Zu = Z[:, use]
    labels = np.r_[np.ones(nA, bool), np.zeros(nB, bool)]
    t_obs = welch_t(Zu[labels], Zu[~labels])
    n = nA + nB
    total = math.comb(n, nA)
    if total <= n_perm:
        perms = [np.isin(np.arange(n), c) for c in itertools.combinations(range(n), nA)]
        exact = True
    else:
        rng = np.random.default_rng(seed)
        perms = [labels] + [rng.permutation(labels) for _ in range(n_perm - 1)]
        exact = False
    mx = np.empty(len(perms))
    for k, lab in enumerate(perms):
        tt = welch_t(Zu[lab], Zu[~lab])
        mx[k] = np.nanmax(np.abs(tt)) if np.isfinite(tt).any() else 0.0
    p = np.full(use.shape, np.nan)
    t_full = np.full(use.shape, np.nan)
    t_full[use] = t_obs
    with np.errstate(invalid="ignore"):
        p[use] = (np.sum(mx[None, :] >= np.abs(t_obs)[:, None] - 1e-12, axis=1)) / len(perms)
    # a labelling and its swap give the same largest |t| when the groups are the same size
    p_min = (2.0 if nA == nB else 1.0) / len(perms)
    out.update(t=t_full, p=p, tested=use, n_perm=len(perms), exact=exact, p_min=p_min,
               max_t=float(np.nanmax(np.abs(t_obs))) if np.isfinite(t_obs).any() else float("nan"))
    sig = np.isfinite(p) & (p < 0.05)
    out["n_sig"] = int(sig.sum())
    out["frac_sig"] = float(sig.sum() / max(1, use.sum()))
    p_glob = float(np.min(p[use])) if use.any() else float("nan")
    out["p_global"] = p_glob
    return out


def ecc_profile(res, z, step=5):
    """Mean density in rings of angle from the pole: (centres in degrees, values)."""
    X, Y = np.meshgrid(res.xs, res.xs, indexing="ij")
    deg = deg_of_rho(np.hypot(X, Y))
    edges = np.arange(0, deg[np.isfinite(z)].max() + step if np.isfinite(z).any() else step, step)
    cen, val = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (deg >= a) & (deg < b) & np.isfinite(z)
        cen.append((a + b) / 2)
        val.append(np.mean(z[m]) if m.sum() >= 3 else np.nan)
    return np.array(cen), np.array(val)


def axis_profile(res, z, axis="dv", half_width_deg=15, step=5):
    """Density along the dorsal-ventral (or nasal-temporal) axis: signed angle from the pole (dorsal/nasal
    positive) against the mean density in a wedge of +-half_width around the axis. Right-eye layout assumed
    for 'nt' (nasal = +x)."""
    X, Y = np.meshgrid(res.xs, res.xs, indexing="ij")
    deg = deg_of_rho(np.hypot(X, Y))
    lam = np.degrees(np.arctan2(Y, X))
    if axis == "dv":
        pos = np.abs(lam - 90) <= half_width_deg
        neg = np.abs(lam + 90) <= half_width_deg
    else:
        pos = np.abs(lam) <= half_width_deg
        neg = np.abs(np.abs(lam) - 180) <= half_width_deg
    s = np.where(pos, deg, np.where(neg, -deg, np.nan))
    lim = np.nanmax(np.abs(s[np.isfinite(z)])) if np.isfinite(z).any() else 90
    edges = np.arange(-math.ceil(lim / step) * step, math.ceil(lim / step) * step + step, step)
    cen, val = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.isfinite(s) & (s >= a) & (s < b) & np.isfinite(z)
        cen.append((a + b) / 2)
        val.append(np.mean(z[m]) if m.sum() >= 2 else np.nan)
    return np.array(cen), np.array(val)


# ====================================================================================== tables
SCALARS = [("eye_density_per_mm2", "Whole eye"), ("dorsal_density_per_mm2", "Dorsal"),
           ("ventral_density_per_mm2", "Ventral"), ("nasal_density_per_mm2", "Nasal"),
           ("temporal_density_per_mm2", "Temporal"), ("ecc_0_30_density_per_mm2", "0-30° from pole"),
           ("ecc_30_60_density_per_mm2", "30-60°"), ("ecc_60_90_density_per_mm2", "60-90°"),
           ("ecc_90_rim_density_per_mm2", "90° to rim")]


def flip_nt(row):
    """Swap the nasal and temporal numbers of a summary row (for a retina whose nasal-temporal is the wrong way
    round, for example because its eye is labelled wrongly)."""
    for a, b in (("nasal_cells", "temporal_cells"), ("nasal_density_per_mm2", "temporal_density_per_mm2")):
        if a in row or b in row:
            row[a], row[b] = row.get(b, float("nan")), row.get(a, float("nan"))
    row["nasal_temporal_flipped"] = "yes"
    return row


def summary_rows(exp, count, retina_data=None):
    """experiment_summary.csv rows: the retina summary for the matched count plus the group label."""
    rows = []
    for r in exp.retinas:
        if not r["include"]:
            continue
        f = exp.abs_folder(r)
        try:
            rd = (retina_data or {}).get(f) or RetinaData(f)
        except Exception:
            continue
        c = match_count(count, rd.counts(), r["counts"].get(count))
        if c is None:
            continue
        for row in S.retina_rows(rd.project, rd.rec, [c]):
            row = dict([(exp.factor or "group", r["group"]), ("experiment_count", count)] + list(row.items()))
            row["reconstruction"] = rd.status
            if r.get("flip"):
                flip_nt(row)
            rows.append(row)
    return rows


def scalar_tests(rows, factor="group"):
    """For each density in SCALARS: mean ± SD per group and a test between groups (Welch t and Mann-Whitney U for
    two groups; one-way ANOVA and Kruskal-Wallis for more). Each retina counts once."""
    from scipy import stats
    groups = []
    for r in rows:
        if r[factor] not in groups:
            groups.append(r[factor])
    out = []
    for key, lab in SCALARS:
        vals = {g: np.array([r.get(key, np.nan) for r in rows if r[factor] == g], float) for g in groups}
        vals = {g: v[np.isfinite(v)] for g, v in vals.items()}
        line = dict(measure=lab, column=key)
        for g in groups:
            v = vals[g]
            line["%s mean" % g] = float(np.mean(v)) if len(v) else np.nan
            line["%s SD" % g] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
            line["%s n" % g] = len(v)
        ok = [v for v in vals.values() if len(v) >= 2]
        if len(groups) == 2 and len(ok) == 2:
            a, b = vals[groups[0]], vals[groups[1]]
            line["test"] = "Welch t / Mann-Whitney"
            line["p (t)"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
            line["p (U)"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            with np.errstate(invalid="ignore", divide="ignore"):
                line["change %"] = float(100 * (np.mean(a) - np.mean(b)) / np.mean(b)) if np.mean(b) else np.nan
        elif len(groups) > 2 and len(ok) == len(groups):
            line["test"] = "ANOVA / Kruskal-Wallis"
            line["p (t)"] = float(stats.f_oneway(*ok).pvalue)
            line["p (U)"] = float(stats.kruskal(*ok).pvalue)
        else:
            line["test"] = "too few retinas"
        out.append(line)
    return out


def cells_rows(exp, count=None, retina_data=None):
    """experiment_cells.csv rows: every cell of every included retina with its position on the eye."""
    out = []
    for r in exp.retinas:
        if not r["include"]:
            continue
        f = exp.abs_folder(r)
        try:
            rd = (retina_data or {}).get(f) or RetinaData(f)
        except Exception:
            continue
        t = rd.project.cells
        want = None
        if count is not None:
            want = match_count(count, rd.counts(), r["counts"].get(count))
            if want is None:
                continue
        groups = {g["name"]: g for g in (rd.rec.groups if rd.rec is not None else [])}
        for name in ([want] if want else rd.counts()):
            rows = np.flatnonzero(t.select(name))
            gr = groups.get(name)
            phi = np.asarray(gr["phi"], float) if gr is not None and len(gr["phi"]) == len(rows) else np.full(len(rows), np.nan)
            lam = np.asarray(gr["lam"], float) if gr is not None and len(gr["lam"]) == len(rows) else np.full(len(rows), np.nan)
            le = S.eye_frame(lam, rd.eye)
            if r.get("flip"):
                le = np.arctan2(np.sin(math.pi - le), np.cos(math.pi - le))
            R = rd.rec.R if rd.rec is not None else np.nan
            for k, i in enumerate(rows):
                out.append({exp.factor or "group": r["group"], "retina": rd.name, "eye": rd.eye,
                            "nt_flipped": "yes" if r.get("flip") else "", "count": name,
                            "x_um": float(t.c["x_um"][i]), "y_um": float(t.c["y_um"][i]),
                            "diameter_um": float(t.c["diameter_um"][i]),
                            "ecc_deg": float(np.degrees(phi[k]) + 90), "ecc_um": float((phi[k] + math.pi / 2) * R),
                            "angle_from_nasal_deg": float(np.degrees(le[k])),
                            "phi_deg": float(np.degrees(phi[k])), "lambda_deg": float(np.degrees(lam[k]))})
    return out
