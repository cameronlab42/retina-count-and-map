"""Mosaic / tiling analysis of cell groups (Voronoi domains, regularity indices, DRP, dendritic coverage).

Standard retinal-mosaic measures (Wässle & Riemann 1978; Cook 1996; Rodieck 1991; Reese & Keeley 2015):

- Voronoi domain: the patch of retina closer to a cell than to any other cell of the same group. Domains cut
  by the tissue edge (margin or a tear) are left out of the statistics.
- NNRI = mean / SD of nearest-neighbour distances; VDRI = mean / SD of Voronoi domain areas. A random
  pattern gives ~1.9 for both; regular mosaics give 3 or more. Each value is compared with random patterns
  of the same number of cells placed uniformly in the same piece of tissue.
- DRP (density recovery profile, Rodieck 1991): density of cells at each distance from every cell, corrected
  for the part of each annulus outside the tissue. A dip near 0 is an exclusion zone; the effective radius
  is the radius of the dip and the packing factor compares it with a perfect hexagonal mosaic (0-1).
- Coverage factor = density x dendritic field area (pi d^2 / 4): how many dendritic fields cover an average
  point. About 1 means the cells tile without overlap; higher means overlap.

Two views: "flat" works on the wholemount in micrometres (picture orientation, Y down); "sphere" works on
the reconstructed retina (spherical Voronoi on the eye, drawn in the equal-area polar view, clipped to the
reconstructed tissue so tear gaps are not counted as retina). The equal-area projection keeps areas true.
"""
import csv
import math
import os

import numpy as np
from scipy.spatial import Voronoi, SphericalVoronoi, cKDTree
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap, to_rgb


# ----------------------------------------------------------------------------- geometry helpers
def _seg_dist(pts, ring):
    """Distance from each point (n,2) to the closed polyline ring (m,2)."""
    pts = np.asarray(pts, float)
    a = ring
    b = np.roll(ring, -1, axis=0)
    out = np.full(len(pts), np.inf)
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    for s in range(0, len(pts), 4000):
        P = pts[s:s + 4000, None, :]
        t = np.clip(((P - a) * ab).sum(2) / L2, 0, 1)
        d = np.sqrt((((a + t[..., None] * ab) - P) ** 2).sum(2)).min(1)
        out[s:s + 4000] = d
    return out


def _shoelace(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _boundary_loop(T):
    """Longest boundary loop (vertex indices) of a triangle mesh."""
    from collections import defaultdict
    cnt = defaultdict(int)
    for t in T:
        for i in range(3):
            e = tuple(sorted((int(t[i]), int(t[(i + 1) % 3]))))
            cnt[e] += 1
    nb = defaultdict(list)
    for (a, b), c in cnt.items():
        if c == 1:
            nb[a].append(b)
            nb[b].append(a)
    seen, loops = set(), []
    for s in list(nb):
        if s in seen:
            continue
        loop, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = [v for v in nb[cur] if v != prev]
            if not nxt or nxt[0] == s:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        loops.append(loop)
    return max(loops, key=len)


def polar_xy(phi, lam):
    rho = 2 * np.sin((np.asarray(phi) + math.pi / 2) / 2)
    return rho * np.cos(lam), rho * np.sin(lam)


def _xyz(phi, lam):
    return np.column_stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])


def _to_polar(P):
    phi = np.arcsin(np.clip(P[:, 2], -1, 1))
    lam = np.arctan2(P[:, 1], P[:, 0])
    return np.column_stack(polar_xy(phi, lam))


def _from_polar(q):
    rho = np.hypot(q[:, 0], q[:, 1])
    phi = 2 * np.arcsin(np.clip(rho / 2, 0, 1)) - math.pi / 2
    return _xyz(phi, np.arctan2(q[:, 1], q[:, 0]))


# ----------------------------------------------------------------------------- domains (flat / sphere)
class FlatDomain:
    """Wholemount in micrometres, picture orientation (Y down)."""
    kind = "flat"

    def __init__(self, rec):
        self.k = rec.scale or 1.0
        self.unit = "µm" if rec.scale else "px"
        self.off = rec.offset
        self.ring = self._img(np.asarray(rec.outline_in, float))
        self.path = Path(self.ring)
        self.area = _shoelace(self.ring)                  # um^2
        self.bounds = (self.ring.min(0), self.ring.max(0))

    def _img(self, P):
        P = np.asarray(P, float)
        return np.c_[P[:, 0] * self.k, (self.off - P[:, 1]) * self.k]

    def cells(self, g):
        ok = np.isfinite(np.asarray(g["phi"], float))
        X = self._img(np.asarray(g["flat"], float)[ok])
        X = np.unique(np.round(X, 6), axis=0)
        return X[self.path.contains_points(X)]

    def plot_xy(self, X):
        return X

    def inside(self, q):
        return self.path.contains_points(q)

    def edge_dist(self, X):
        return _seg_dist(X, self.ring)

    def nnd(self, X):
        return cKDTree(X).query(X, k=2)[0][:, 1]

    def random(self, n, rng):
        lo, hi = self.bounds
        out = np.empty((0, 2))
        while len(out) < n:
            c = rng.uniform(lo, hi, size=(3 * n + 10, 2))
            out = np.vstack([out, c[self.path.contains_points(c)]])
        return out[:n]

    def voronoi(self, X):
        lo, hi = self.bounds
        pad = 4 * float((hi - lo).max())
        far = np.array([[lo[0] - pad, lo[1] - pad], [lo[0] - pad, hi[1] + pad],
                        [hi[0] + pad, lo[1] - pad], [hi[0] + pad, hi[1] + pad]])
        vor = Voronoi(np.vstack([X, far]))
        rings, owner = [], []
        for i in range(len(X)):
            reg = vor.regions[vor.point_region[i]]
            r = vor.vertices[reg] if (reg and -1 not in reg) else None
            rings.append(r)
        area = np.array([_shoelace(r) if r is not None else np.nan for r in rings])
        edge = self._edge_flags(rings)
        return rings, area, edge

    def _edge_flags(self, rings, nsub=6):
        pts, own = [], []
        t = np.linspace(0, 1, nsub, endpoint=False)[:, None]
        for i, r in enumerate(rings):
            if r is None:
                continue
            b = np.roll(r, -1, axis=0)
            p = (r[:, None, :] * (1 - t) + b[:, None, :] * t).reshape(-1, 2)
            pts.append(p)
            own.append(np.full(len(p), i))
        edge = np.array([r is None for r in rings])
        if pts:
            P, O = np.vstack(pts), np.concatenate(own)
            bad = ~self.inside(P)
            edge[np.unique(O[bad])] = True
        return edge

    def ring_fraction(self, X, r, nang=48):
        a = np.linspace(0, 2 * math.pi, nang, endpoint=False)
        P = (X[:, None, :] + r * np.stack([np.cos(a), np.sin(a)], 1)[None]).reshape(-1, 2)
        return self.inside(P).reshape(len(X), nang).mean(1)

    def annulus_area(self, r0, r1):
        return math.pi * (r1 ** 2 - r0 ** 2)

    def pair_dists(self, X, rmax):
        t = cKDTree(X)
        d = t.sparse_distance_matrix(t, rmax, output_type="ndarray")
        return d["v"][d["i"] != d["j"]]

    def grid(self, step):
        lo, hi = self.bounds
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
        return gx, gy

    def count_within(self, X, Q, r):
        return np.array([len(l) for l in cKDTree(X).query_ball_point(Q, r)])

    def grid_points(self, gx, gy):
        return np.column_stack([gx.ravel(), gy.ravel()])


class SphereDomain:
    """Reconstructed retina: unit vectors on the eye; plotted in the equal-area polar view."""
    kind = "sphere"

    def __init__(self, rec):
        self.R = float(rec.R)
        self.unit = "µm" if rec.scale else "px"
        self.phi0 = float(rec.phi0)
        self.rm = 2 * math.sin((self.phi0 + math.pi / 2) / 2)
        tx, ty = polar_xy(np.asarray(rec.sph_phi, float), np.asarray(rec.sph_lam, float))
        self.TP = np.column_stack([tx, ty])
        T = np.asarray(rec.sph_T, int)
        loop = _boundary_loop(T)
        self.ring = self.TP[loop]
        self.path = Path(self.ring)
        self.finder = None
        try:
            import matplotlib.tri as mtri
            self.finder = mtri.Triangulation(tx, ty, T).get_trifinder()
        except Exception:
            self.finder = None
        u, v = self.TP[T[:, 1]] - self.TP[T[:, 0]], self.TP[T[:, 2]] - self.TP[T[:, 0]]
        tri_area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        self.area = float(tri_area.sum()) * self.R ** 2       # equal-area projection: plane area x R^2
        self.bounds = (self.ring.min(0), self.ring.max(0))

    def inside(self, q):
        q = np.asarray(q, float)
        if self.finder is not None:
            return self.finder(q[:, 0], q[:, 1]) >= 0
        return self.path.contains_points(q)

    def cells(self, g):
        phi, lam = np.asarray(g["phi"], float), np.asarray(g["lam"], float)
        ok = np.isfinite(phi) & np.isfinite(lam)
        P = np.unique(np.round(_xyz(phi[ok], lam[ok]), 12), axis=0)
        return P[self.inside(_to_polar(P))]

    def plot_xy(self, P):
        return _to_polar(P)

    def edge_dist(self, P):
        return _seg_dist(_to_polar(P), self.ring) * self.R

    def nnd(self, P):
        d = cKDTree(P).query(P, k=2)[0][:, 1]
        return 2 * np.arcsin(np.clip(d / 2, 0, 1)) * self.R

    def random(self, n, rng):
        lo, hi = self.bounds
        out = np.empty((0, 2))
        while len(out) < n:
            c = rng.uniform(lo, hi, size=(3 * n + 10, 2))
            out = np.vstack([out, c[self.inside(c)]])
        return _from_polar(out[:n])

    def voronoi(self, P, nsub=8):
        sv = SphericalVoronoi(P, radius=1.0)
        sv.sort_vertices_of_regions()
        area = sv.calculate_areas() * self.R ** 2
        zmax = math.sin(min(self.phi0 + 0.15, math.pi / 2))
        rings, pts, own = [], [], []
        t = np.linspace(0, 1, nsub, endpoint=False)[:, None]
        for i, reg in enumerate(sv.regions):
            V = sv.vertices[reg]
            if np.any(V[:, 2] > zmax):               # reaches far past the rim: edge, not drawn
                rings.append(None)
                continue
            B = np.roll(V, -1, axis=0)
            S = (V[:, None, :] * (1 - t) + B[:, None, :] * t).reshape(-1, 3)
            S /= np.linalg.norm(S, axis=1)[:, None]  # great-circle arcs
            q = _to_polar(S)
            rings.append(q)
            pts.append(q)
            own.append(np.full(len(q), i))
        edge = np.array([r is None for r in rings])
        if pts:
            Q, O = np.vstack(pts), np.concatenate(own)
            edge[np.unique(O[~self.inside(Q)])] = True
        return rings, area, edge

    def ring_fraction(self, P, r, nang=48):
        a = r / self.R
        ref = np.where(np.abs(P[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        e1 = np.cross(P, ref)
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(P, e1)
        th = np.linspace(0, 2 * math.pi, nang, endpoint=False)
        S = (math.cos(a) * P[:, None, :] + math.sin(a) * (np.cos(th)[None, :, None] * e1[:, None, :] +
                                                           np.sin(th)[None, :, None] * e2[:, None, :]))
        return self.inside(_to_polar(S.reshape(-1, 3))).reshape(len(P), nang).mean(1)

    def annulus_area(self, r0, r1):
        return 2 * math.pi * self.R ** 2 * (math.cos(r0 / self.R) - math.cos(r1 / self.R))

    def pair_dists(self, P, rmax):
        t = cKDTree(P)
        d = t.sparse_distance_matrix(t, 2 * math.sin(rmax / self.R / 2), output_type="ndarray")
        v = d["v"][d["i"] != d["j"]]
        return 2 * np.arcsin(np.clip(v / 2, 0, 1)) * self.R

    def grid(self, step_um):
        s = step_um / self.R
        lo, hi = self.bounds
        return np.meshgrid(np.arange(lo[0], hi[0], s), np.arange(lo[1], hi[1], s))

    def grid_points(self, gx, gy):
        return np.column_stack([gx.ravel(), gy.ravel()])

    def count_within(self, P, Q, r):
        chord = 2 * math.sin(r / self.R / 2)
        return np.array([len(l) for l in cKDTree(P).query_ball_point(_from_polar(Q), chord)])


def make_domain(rec, view):
    return SphereDomain(rec) if view == "sphere" else FlatDomain(rec)


# ----------------------------------------------------------------------------- statistics
def _indices(dom, X):
    rings, area, edge = dom.voronoi(X)
    nnd = dom.nnd(X)
    bd = dom.edge_dist(X)
    nn_ok = bd > nnd
    a = area[~edge]
    nnri = nnd[nn_ok].mean() / nnd[nn_ok].std(ddof=1) if nn_ok.sum() > 2 else np.nan
    vdri = a.mean() / a.std(ddof=1) if len(a) > 2 else np.nan
    return dict(rings=rings, area=area, edge=edge, nnd=nnd, nn_ok=nn_ok, edge_dist=bd, nnri=nnri, vdri=vdri)


def drp(dom, X, rmax, nbins=50):
    """Density recovery profile with edge correction. Returns bin edges, density per bin, effective radius,
    packing factor and the mean density."""
    edges = np.linspace(0, rmax, nbins + 1)
    d = dom.pair_dists(X, rmax)
    counts = np.histogram(d, bins=edges)[0].astype(float)
    eff = np.zeros(nbins)
    for i in range(nbins):
        f = dom.ring_fraction(X, 0.5 * (edges[i] + edges[i + 1]))
        eff[i] = f.sum() * dom.annulus_area(edges[i], edges[i + 1])
    dens = np.where(eff > 0, counts / np.maximum(eff, 1e-12), np.nan)      # cells per unit^2
    lam = len(X) / dom.area
    ve = 0.0
    for i in range(nbins):
        if not np.isfinite(dens[i]) or dens[i] >= lam:
            break
        ve += (lam - dens[i]) * dom.annulus_area(edges[i], edges[i + 1])
    reff = math.sqrt(ve / (math.pi * lam)) if lam > 0 else float("nan")
    rmax_hex = math.sqrt(2 / (math.sqrt(3) * lam)) if lam > 0 else float("nan")
    return dict(edges=edges, density=dens, lam=lam, reff=reff, packing=(reff / rmax_hex) ** 2 if rmax_hex else np.nan)


def analyse(rec, groups, view="flat", field_um=300.0, n_random=99, seed=1, progress=None, combined=False):
    """groups: list of group dicts from rec.groups. Returns a result dict for draw_* and save_*."""
    dom = make_domain(rec, view)
    rng = np.random.default_rng(seed)
    fr = field_um / 2.0
    farea = math.pi * fr ** 2
    pops = []
    sets = [(g["name"], g["colour"], dom.cells(g)) for g in groups]
    if combined and len(sets) > 1:
        sets.append((" + ".join(s[0] for s in sets), "#444444", np.vstack([s[2] for s in sets])))
    for name, colour, X in sets:
        if len(X) < 5:
            pops.append(dict(name=name, colour=colour, n=len(X), X=X, too_few=True))
            continue
        if progress:
            progress("%s: Voronoi domains..." % name)
        s = _indices(dom, X)
        sims = []
        for k in range(int(n_random)):
            if progress and k % 10 == 0:
                progress("%s: random patterns %d/%d..." % (name, k, n_random))
            r = _indices(dom, dom.random(len(X), rng))
            sims.append((r["nnri"], r["vdri"]))
        sims = np.array(sims).reshape(-1, 2)
        dens = len(X) / dom.area                       # per unit^2
        spacing = 1 / math.sqrt(dens)
        if progress:
            progress("%s: density recovery profile..." % name)
        dp = drp(dom, X, rmax=min(3.5 * spacing, 4 * field_um))
        a = s["area"][~s["edge"]]
        s.update(name=name, colour=colour, n=len(X), X=X, too_few=False, sims=sims,
                 density_mm2=dens * 1e6, mean_area=float(a.mean()), median_area=float(np.median(a)),
                 n_inner=int(len(a)), mean_nnd=float(s["nnd"][s["nn_ok"]].mean()),
                 coverage=dens * farea, d_cov1=2 * math.sqrt(1 / dens / math.pi), drp=dp,
                 p_nnri=float((sims[:, 0] >= s["nnri"]).mean()) if len(sims) else np.nan,
                 p_vdri=float((sims[:, 1] >= s["vdri"]).mean()) if len(sims) else np.nan)
        pops.append(s)
    if progress:
        progress("Dendritic field coverage map...")
    gx, gy = dom.grid(max(field_um / 20.0, 5.0))
    Q = dom.grid_points(gx, gy)
    gin = dom.inside(Q)
    gbd = np.full(len(Q), -1.0)
    gbd[gin] = _seg_dist(Q[gin], dom.ring) * (dom.R if dom.kind == "sphere" else 1.0)
    inner = gbd > fr
    for s in pops:
        if s.get("too_few"):
            continue
        c = np.full(len(Q), np.nan)
        c[gin] = dom.count_within(s["X"], Q[gin], fr)
        s["cov_grid"] = c.reshape(gx.shape)
        ci = c[inner]
        s["cov_median"] = float(np.median(ci)) if len(ci) else np.nan
        s["cov_mean"] = float(np.mean(ci)) if len(ci) else np.nan
        s["uncovered"] = float((ci == 0).mean()) if len(ci) else np.nan
    return dict(view=view, dom=dom, pops=pops, field_um=field_um, n_random=int(n_random), gx=gx, gy=gy,
                area_mm2=dom.area / 1e6, unit=dom.unit, rec=rec)


# ----------------------------------------------------------------------------- text / files
def verdict(s):
    if s.get("too_few"):
        return "too few cells"
    rnd = np.nanmean(s["sims"][:, 0]) if len(s["sims"]) else 1.9
    if s["nnri"] >= 3 or s["vdri"] >= 3:
        reg = "regular mosaic"
    elif s["p_nnri"] < 0.05 and s["nnri"] > rnd:
        reg = "slightly more regular than random"
    else:
        reg = "not different from random"
    cov = s["coverage"]
    tile = ("about one field per point: tiles" if 0.7 <= cov <= 1.5 else
            "fields overlap (~%.1fx)" % cov if cov > 1.5 else "gaps between fields")
    return "%s; %s" % (reg, tile)


def summary_lines(res):
    L = ["%s, %.2f mm², field %g µm" % ("Reconstructed retina" if res["view"] == "sphere"
                                                       else "Wholemount", res["area_mm2"], res["field_um"])]
    for s in res["pops"]:
        if s.get("too_few"):
            L.append("\n%s: only %d cells, skipped" % (s["name"], s["n"]))
            continue
        rn, rv = (np.nanmean(s["sims"][:, 0]), np.nanmean(s["sims"][:, 1])) if len(s["sims"]) else (np.nan, np.nan)
        L += ["", "%s  (n = %d, %.0f /mm²)" % (s["name"], s["n"], s["density_mm2"]),
              "  NNRI %.2f (rnd %.2f), VDRI %.2f (rnd %.2f)" % (s["nnri"], rn, s["vdri"], rv),
              "  DRP Reff %.0f µm, packing %.2f" % (s["drp"]["reff"], s["drp"]["packing"]),
              "  Coverage %.1f (1.0 needs %.0f µm fields)" % (s["coverage"], s["d_cov1"]),
              "  %s" % verdict(s)]
    return L


def summary_rows(res):
    rows = []
    for s in res["pops"]:
        if s.get("too_few"):
            rows.append(dict(group=s["name"], n_cells=s["n"]))
            continue
        sims = s["sims"]
        rows.append(dict(
            group=s["name"], view=res["view"], n_cells=s["n"], area_mm2=round(res["area_mm2"], 3),
            density_per_mm2=round(s["density_mm2"], 1), mean_voronoi_area_um2=round(s["mean_area"]),
            median_voronoi_area_um2=round(s["median_area"]), n_inner_domains=s["n_inner"],
            mean_nnd_um=round(s["mean_nnd"], 1),
            NNRI=round(s["nnri"], 3), NNRI_random_mean=round(float(np.nanmean(sims[:, 0])), 3) if len(sims) else "",
            NNRI_random_sd=round(float(np.nanstd(sims[:, 0], ddof=1)), 3) if len(sims) > 1 else "",
            NNRI_p=round(s["p_nnri"], 3),
            VDRI=round(s["vdri"], 3), VDRI_random_mean=round(float(np.nanmean(sims[:, 1])), 3) if len(sims) else "",
            VDRI_random_sd=round(float(np.nanstd(sims[:, 1], ddof=1)), 3) if len(sims) > 1 else "",
            VDRI_p=round(s["p_vdri"], 3),
            DRP_effective_radius_um=round(s["drp"]["reff"], 1), DRP_packing_factor=round(s["drp"]["packing"], 3),
            dendritic_field_um=res["field_um"], coverage_factor=round(s["coverage"], 2),
            field_diameter_for_coverage_1_um=round(s["d_cov1"]),
            coverage_interior_median=s["cov_median"], coverage_interior_mean=round(s["cov_mean"], 2),
            interior_uncovered_percent=round(100 * s["uncovered"], 2), random_repeats=res["n_random"],
            verdict=verdict(s)))
    return rows


def write_csvs(res, folder, prefix="tiling"):
    os.makedirs(folder, exist_ok=True)
    rows = summary_rows(res)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    p = os.path.join(folder, "%s_summary_%s.csv" % (prefix, res["view"]))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    out = [p]
    for s in res["pops"]:
        if s.get("too_few"):
            continue
        q = os.path.join(folder, "%s_cells_%s_%s.csv" % (prefix, _safe(s["name"]), res["view"]))
        xy = res["dom"].plot_xy(s["X"])
        with open(q, "w", newline="") as f:
            w = csv.writer(f)
            if res["view"] == "flat":
                w.writerow(["x_um", "y_um_down", "voronoi_area_um2", "edge_domain", "nnd_um", "nnd_used",
                            "dist_to_edge_um"])
                cols = [xy[:, 0], xy[:, 1]]
            else:
                P = s["X"]
                w.writerow(["phi_deg", "lambda_deg", "polar_x", "polar_y", "voronoi_area_um2", "edge_domain",
                            "nnd_um", "nnd_used", "dist_to_edge_um"])
                cols = [np.degrees(np.arcsin(P[:, 2])), np.degrees(np.arctan2(P[:, 1], P[:, 0])), xy[:, 0], xy[:, 1]]
            for row in zip(*cols, s["area"], s["edge"], s["nnd"], s["nn_ok"], s["edge_dist"]):
                w.writerow(["%.4f" % v if isinstance(v, (float, np.floating)) else v for v in row])
        out.append(q)
    return out


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_+" else "_" for c in s).strip("_") or "group"


# ----------------------------------------------------------------------------- drawing
INK, MUTED = "#222222", "#777777"


def group_cmap(colour):
    try:
        c = np.array(to_rgb(colour))
    except ValueError:
        c = np.array(to_rgb("#555555"))
    return LinearSegmentedColormap.from_list("g", [0.2 * c + 0.8, c, 0.55 * c])   # pale tint -> colour -> dark


def _base(ax, res, title, scalebar=True):
    dom, rec = res["dom"], res["rec"]
    from matplotlib.patches import Polygon as MPoly, Circle
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fr = res["field_um"] / 2
    if dom.kind == "flat":
        ring = dom.ring
        lo, hi = dom.bounds
        span = float((hi - lo).max())
        ax.set_xlim(lo[0] - 0.03 * span, hi[0] + 0.03 * span)
        ax.set_ylim(hi[1] + 0.13 * span, lo[1] - 0.03 * span)
        if scalebar:
            L = 1000.0 if span > 2500 else 500.0
            x0, y0 = lo[0], hi[1] + 0.08 * span
            ax.plot([x0, x0 + L], [y0, y0], color=INK, lw=2, solid_capstyle="butt")
            ax.text(x0 + L / 2, y0 + 0.02 * span, "%g mm" % (L / 1000), ha="center", va="top", fontsize=8)
            cx = x0 + L + 0.06 * span + fr
            ax.add_patch(Circle((cx, y0), fr, fill=False, ec=INK, lw=0.9, ls="--"))
            ax.text(cx + fr + 0.02 * span, y0, "%g µm dendritic field" % res["field_um"], va="center", fontsize=8)
    else:
        rm, R = dom.rm, dom.R
        th = np.linspace(0, 2 * math.pi, 300)
        for ang in (30, 60, 90):
            rr = 2 * math.sin(math.radians(ang) / 2)
            if rr < rm:
                ax.plot(rr * np.cos(th), rr * np.sin(th), color="#BBBBBB", lw=0.5, zorder=4)
        for la in range(0, 360, 45):
            a = math.radians(la)
            ax.plot([0, rm * math.cos(a)], [0, rm * math.sin(a)], color="#BBBBBB", lw=0.5, zorder=4)
        ax.plot(rm * np.cos(th), rm * np.sin(th), color=MUTED, lw=0.7, ls=":")
        nas = math.pi if getattr(rec, "side", "Left") == "Left" else 0.0
        for lab, a in (("N", nas), ("D", math.pi / 2), ("T", nas + math.pi), ("V", 3 * math.pi / 2)):
            ax.text(1.09 * rm * math.cos(a), 1.09 * rm * math.sin(a), lab, fontweight="bold", ha="center",
                    va="center", fontsize=11)
        ring = dom.ring
        ax.set_xlim(-1.2 * rm, 1.2 * rm)
        ax.set_ylim(-1.38 * rm, 1.18 * rm)
        if scalebar:
            L = 1000 / R
            x0, y0 = -1.12 * rm, -1.28 * rm
            ax.plot([x0, x0 + L], [y0, y0], color=INK, lw=2, solid_capstyle="butt")
            ax.text(x0 + L / 2, y0 - 0.03 * rm, "1 mm (true at centre)", ha="center", va="top", fontsize=7.5)
            cx = x0 + L + 0.1 * rm + fr / R
            ax.add_patch(Circle((cx, y0), fr / R, fill=False, ec=INK, lw=0.9, ls="--"))
            ax.text(cx + fr / R + 0.03 * rm, y0, "%g µm dendritic field" % res["field_um"], va="center", fontsize=8)
    patch = MPoly(ring, closed=True, fill=False, ec=INK, lw=1.0, zorder=5)
    ax.add_patch(patch)
    return patch


def _pops(res):
    return [s for s in res["pops"] if not s.get("too_few")]


def _grid(fig, n, extra_bottom=0.0):
    axs = []
    w = 1.0 / n
    for i in range(n):
        axs.append(fig.add_axes([i * w + 0.005, 0.13 + extra_bottom, w - 0.06, 0.8 - extra_bottom]))
    return axs


def draw_voronoi(fig, res, title=None, show_cells=True):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MPoly
    fig.clf()
    pops = _pops(res)
    if not pops:
        return
    vmax = np.nanpercentile(np.concatenate([s["area"][~s["edge"]] for s in pops]), 98) / 1000
    axs = _grid(fig, len(pops))
    for ax, s in zip(axs, pops):
        clip = _base(ax, res, s["name"])
        inner = [MPoly(r) for r, e in zip(s["rings"], s["edge"]) if r is not None and not e]
        pc = PatchCollection(inner, cmap=group_cmap(s["colour"]), ec="white", lw=0.35, zorder=2)
        pc.set_array(s["area"][~s["edge"]] / 1000)
        pc.set_clim(0, vmax)
        ax.add_collection(pc)
        edges = [MPoly(r) for r, e in zip(s["rings"], s["edge"]) if r is not None and e]
        ec = PatchCollection(edges, fc="#EFEFEF", ec="#C8C8C8", lw=0.35, zorder=1)
        ax.add_collection(ec)
        ec.set_clip_path(clip)
        if show_cells:
            q = res["dom"].plot_xy(s["X"])
            ax.scatter(q[:, 0], q[:, 1], s=2.5, c=INK, lw=0, zorder=6)
        cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.01, shrink=0.8)
        cb.set_label("Domain area (×10³ µm²)", fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
        rn = np.nanmean(s["sims"][:, 1]) if len(s["sims"]) else np.nan
        ax.text(0, -0.02, "n = %d, %.0f /mm², mean domain %.1f×10³ µm²\nVDRI %.2f (random %.2f), NNRI %.2f\n"
                "Coverage factor %.1f at %g µm. Grey = edge domains (excluded)"
                % (s["n"], s["density_mm2"], s["mean_area"] / 1000, s["vdri"], rn, s["nnri"], s["coverage"],
                   res["field_um"]), transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    fig.suptitle(title or "Voronoi domains", fontsize=12, x=0.01, ha="left")


def draw_coverage(fig, res, title=None):
    fig.clf()
    pops = _pops(res)
    if not pops:
        return
    gx, gy = res["gx"], res["gy"]
    cmax = max(np.nanpercentile(s["cov_grid"], 99) for s in pops)
    axs = _grid(fig, len(pops))
    sx = gx[0, 1] - gx[0, 0]
    sy = gy[1, 0] - gy[0, 0]
    for ax, s in zip(axs, pops):
        clip = _base(ax, res, "%s: overlapping %g µm fields" % (s["name"], res["field_um"]))
        ext = (gx.min() - sx / 2, gx.max() + sx / 2, gy.min() - sy / 2, gy.max() + sy / 2)
        im = ax.imshow(s["cov_grid"], extent=ext, origin="lower", cmap=group_cmap(s["colour"]), vmin=0,
                       vmax=cmax, interpolation="nearest", zorder=1)
        im.set_clip_path(clip)
        ax.contour(gx, gy, np.nan_to_num(s["cov_grid"], nan=-1), levels=[0.5], colors=[INK], linewidths=0.6,
                   zorder=3)
        if res["dom"].kind == "flat":
            lo, hi = res["dom"].bounds
            span = float((hi - lo).max())
            ax.set_ylim(hi[1] + 0.13 * span, lo[1] - 0.03 * span)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01, shrink=0.8)
        cb.set_label("Fields covering each point", fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
        ax.text(0, -0.02, "Interior (> %g µm from edge): median %.0f, mean %.1f fields\n%.1f%% of interior "
                "uncovered (black outline = gaps)" % (res["field_um"] / 2, s["cov_median"], s["cov_mean"],
                                                      100 * s["uncovered"]),
                transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    fig.suptitle(title or "Dendritic field coverage", fontsize=12, x=0.01, ha="left")


def draw_stats(fig, res, title=None):
    fig.clf()
    pops = _pops(res)
    if not pops:
        return
    axs = [fig.add_axes([0.07, 0.58, 0.39, 0.33]), fig.add_axes([0.57, 0.58, 0.39, 0.33]),
           fig.add_axes([0.07, 0.09, 0.39, 0.33]), fig.add_axes([0.57, 0.09, 0.39, 0.33])]
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    farea = math.pi * (res["field_um"] / 2) ** 2 / 1000
    amax = max(np.nanpercentile(s["area"][~s["edge"]], 99) for s in pops) / 1000
    bins = np.linspace(0, max(amax, farea) * 1.05, 40)
    ax = axs[0]
    for s in pops:
        ax.hist(s["area"][~s["edge"]] / 1000, bins=bins, histtype="step", lw=1.8, color=s["colour"],
                density=True, label=s["name"])
    ax.axvline(farea, color=INK, ls="--", lw=1)
    ax.text(farea, ax.get_ylim()[1] * 0.97, " %g µm field" % res["field_um"], fontsize=7.5, va="top")
    ax.set_xlabel("Voronoi domain area (×10³ µm²)", fontsize=9)
    ax.set_ylabel("Fraction (density)", fontsize=9)
    ax.set_title("a  Domain areas", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    nmax = max(np.nanpercentile(s["nnd"][s["nn_ok"]], 99) for s in pops)
    b2 = np.linspace(0, nmax * 1.05, 40)
    for s in pops:
        ax.hist(s["nnd"][s["nn_ok"]], bins=b2, histtype="step", lw=1.8, color=s["colour"], density=True,
                label=s["name"])
    ax.set_xlabel("Nearest-neighbour distance (µm)", fontsize=9)
    ax.set_ylabel("Fraction (density)", fontsize=9)
    ax.set_title("b  Nearest-neighbour distances", loc="left", fontsize=10)
    ax = axs[2]
    for s in pops:
        d = s["drp"]
        e = d["edges"]
        ax.step(np.r_[e[:-1], e[-1]], np.r_[d["density"], d["density"][-1]] * 1e6, where="post",
                color=s["colour"], lw=1.6, label="%s (Reff %.0f µm)" % (s["name"], d["reff"]))
        ax.axhline(d["lam"] * 1e6, color=s["colour"], ls=":", lw=1)
    ax.set_xlabel("Distance from each cell (µm)", fontsize=9)
    ax.set_ylabel("Density (cells/mm²)", fontsize=9)
    ax.set_title("c  Density recovery profile (dotted = mean density)", loc="left", fontsize=10)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=7.5)
    ax = axs[3]
    w = 0.8 / max(len(pops), 1)
    for j, s in enumerate(pops):
        for i, (obs, col) in enumerate(((s["nnri"], 0), (s["vdri"], 1))):
            x = i + (j - (len(pops) - 1) / 2) * w
            if len(s["sims"]):
                sv = s["sims"][:, col]
                lo, hi = np.nanpercentile(sv, [2.5, 97.5])
                ax.plot([x + w * 0.18] * 2, [lo, hi], color=MUTED, lw=1.5)
                ax.plot(x + w * 0.18, np.nanmean(sv), "o", color=MUTED, ms=4,
                        label="random, 95% range" if (i == 0 and j == 0) else None)
            ax.plot(x - w * 0.18, obs, "o", color=s["colour"], ms=7, label=s["name"] if i == 0 else None)
    ax.axhline(3, color="#BBBBBB", lw=0.8, ls="--")
    ax.text(1.45, 3, "regular\nmosaic", fontsize=7, color=MUTED, va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["NNRI", "VDRI"])
    ax.set_xlim(-0.6, 1.7)
    ax.set_ylim(1, max(3.4, max(max(s["nnri"], s["vdri"]) for s in pops) + 0.3))
    ax.set_ylabel("Regularity index", fontsize=9)
    ax.set_title("d  Regularity vs random (same n, same tissue)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle(title or "Mosaic statistics", fontsize=12, x=0.01, ha="left")


DRAWERS = {"voronoi": draw_voronoi, "coverage": draw_coverage, "stats": draw_stats}


def save_all(res, folder, title=None):
    """Write the three figures (PNG + PDF), summary and per-cell CSVs and a short text report."""
    from matplotlib.figure import Figure
    os.makedirs(folder, exist_ok=True)
    out = []
    v = res["view"]
    npop = len(_pops(res))
    for key, size in (("voronoi", (6.3 * npop, 7)), ("coverage", (6.3 * npop, 7)), ("stats", (11, 8.5))):
        fig = Figure(figsize=size)
        DRAWERS[key](fig, res, title=(title + " - " + key) if title else None)
        for ext in ("png", "pdf"):
            p = os.path.join(folder, "tiling_%s_%s.%s" % (key, v, ext))
            fig.savefig(p, dpi=250 if ext == "png" else None, facecolor="white", bbox_inches="tight")
            out.append(p)
    out += write_csvs(res, folder)
    p = os.path.join(folder, "tiling_report_%s.txt" % v)
    with open(p, "w") as f:
        f.write("\n".join(summary_lines(res)))
        f.write("\n\nMethods: Voronoi domains per group (%s), edge domains (cut by the tissue edge, margin or tear) "
                "excluded from areas and VDRI; NNRI uses cells further from the edge than their nearest "
                "neighbour. Random = %d uniform random patterns with the same number of cells in the same tissue. "
                "DRP after Rodieck (1991) with annulus edge correction; packing factor = (Reff / hexagonal "
                "spacing)^2. Coverage factor = density x pi x (field diameter / 2)^2.\n"
                % ("spherical Voronoi on the reconstructed eye, equal-area polar view" if v == "sphere"
                   else "flat wholemount, µm", res["n_random"]))
    out.append(p)
    return out
