"""Spatial statistics on the flat-mount, following the approach worked out with Sam Budoff (R / spatstat):

* Study window = the retina outline, optionally cropped by an edge margin (cells near the cut edge are
  dropped and the window shrinks to match). The margin can change the answer, so it is always reported.
* Besag's L-hat (L(r) - r) with a border edge correction, against 999 simulations of complete spatial
  randomness (CSR) in the same window: pointwise envelopes, a global envelope and global tests
  (maximum absolute deviation, MAD; and the Diggle-Cressie-Loosmore-Ford test, DCLF).
  Above the envelope = clustering at that distance; below = regular spacing (cells avoid each other).
* Inhomogeneous L: the same, after dividing out a smooth density (kernel estimate). If the plain L leaves
  the envelope but the inhomogeneous L does not, the pattern is a density GRADIENT, not clustering.
* A log-linear density model (Poisson regression) on position: dorsal-ventral and nasal-temporal position
  and distance from the optic disc, with a likelihood-ratio test against a flat density. Effects are given
  as % change in density per mm.

References: Besag 1977 (L function); Ripley 1977 (K); Baddeley, Rubak & Turner 2015 (Spatial Point
Patterns, spatstat; border correction, Kinhom, envelopes); Myllymaki et al. 2017 (global envelopes);
Diggle 2013 (DCLF test); Baddeley & Turner 2000 (Berman-Turner quadrature for the Poisson model).
All distances are in micrometres in picture orientation.
"""
from __future__ import annotations

import math

import numpy as np


# ------------------------------------------------------------------------------------------ window
def seg_dist(P, A, B, chunk=4000):
    """Distance from each point of P to the nearest of the segments A[k]-B[k]."""
    P = np.asarray(P, float).reshape(-1, 2)
    out = np.empty(len(P))
    AB = B - A
    L2 = np.maximum(np.sum(AB ** 2, axis=1), 1e-12)
    for s in range(0, len(P), chunk):
        Q = P[s:s + chunk, None, :]
        t = np.clip(np.sum((Q - A[None]) * AB[None], axis=2) / L2[None], 0, 1)
        D = Q - (A[None] + t[..., None] * AB[None])
        out[s:s + chunk] = np.sqrt(np.min(np.sum(D ** 2, axis=2), axis=1))
    return out


class Window:
    """The outline polygon (um) shrunk by `margin` um, on a fine raster for areas and random points."""

    def __init__(self, outline, margin=0.0, cells=250_000):
        from matplotlib.path import Path
        self.outline = O = np.asarray(outline, float)
        self.margin = float(margin or 0.0)
        self.A, self.B = O, np.roll(O, -1, axis=0)
        self.path = Path(O)
        lo, hi = O.min(0), O.max(0)
        area = 0.5 * abs(np.dot(O[:, 0], np.roll(O[:, 1], -1)) - np.dot(O[:, 1], np.roll(O[:, 0], -1)))
        self.h = h = math.sqrt(area / cells)
        self.xs = np.arange(lo[0] + h / 2, hi[0], h)
        self.ys = np.arange(lo[1] + h / 2, hi[1], h)
        GX, GY = np.meshgrid(self.xs, self.ys, indexing="ij")
        G = np.c_[GX.ravel(), GY.ravel()]
        inside = self.path.contains_points(G)
        if self.margin > 0:
            ii = np.flatnonzero(inside)
            inside[ii] = seg_dist(G[ii], self.A, self.B) >= self.margin
        self.mask = inside.reshape(len(self.xs), len(self.ys))
        from scipy.ndimage import distance_transform_edt
        poly = self.path.contains_points(G).reshape(self.mask.shape)
        self._edt = distance_transform_edt(np.pad(poly, 1)) [1:-1, 1:-1] * h - h / 2
        self.cells_xy = G[inside]
        self.area = float(inside.sum() * h * h)            # um^2
        self.full_area = float(area)

    def bdist(self, P, exact=False):
        """Distance to the edge of the (shrunk) window (from the raster, to within half a raster cell,
        unless exact)."""
        P = np.asarray(P, float).reshape(-1, 2)
        if exact:
            return seg_dist(P, self.A, self.B) - self.margin
        i = np.clip(((P[:, 0] - self.xs[0]) / self.h + 0.5).astype(int), 0, len(self.xs) - 1)
        j = np.clip(((P[:, 1] - self.ys[0]) / self.h + 0.5).astype(int), 0, len(self.ys) - 1)
        return np.maximum(self._edt[i, j], 0.0) - self.margin

    def contains(self, P):
        P = np.asarray(P, float).reshape(-1, 2)
        ok = self.path.contains_points(P)
        if self.margin > 0 and ok.any():
            ii = np.flatnonzero(ok)
            ok[ii] = seg_dist(P[ii], self.A, self.B) >= self.margin
        return ok

    def sample(self, n, rng, weights=None):
        """n random points in the window (uniform, or with probability proportional to weights per raster cell)."""
        p = None
        if weights is not None:
            p = np.asarray(weights, float)
            p = p / p.sum()
        k = rng.choice(len(self.cells_xy), size=n, replace=True, p=p)
        P = self.cells_xy[k] + (rng.random((n, 2)) - 0.5) * self.h
        bad = ~self.path.contains_points(P)          # jitter can step over the edge: put those back on the cell centre
        P[bad] = self.cells_xy[k[bad]]
        return P


# ------------------------------------------------------------------------------------------ K and L
def k_border(P, bd, area, r, w=None, centres=None):
    """Border-corrected K(r). w: per-point weights 1/lambda (inhomogeneous K), else homogeneous.
    centres: indices of the points used as centres (all by default). For large counts a random subset of
    centres gives the same expected K much faster; data and simulations are treated the same way."""
    P = np.asarray(P, float)
    n = len(P)
    nr = len(r)
    if n < 2:
        return np.full(nr, np.nan)
    from scipy.spatial import cKDTree
    c = np.arange(n) if centres is None else np.asarray(centres, int)
    M = cKDTree(P[c]).sparse_distance_matrix(cKDTree(P), float(r[-1]), output_type="ndarray")
    a, b, d = c[M["i"]], M["j"], M["v"]
    keep = a != b
    a, b, d = a[keep], b[keep], d[keep]
    diff = np.zeros(nr + 1)
    s = np.searchsorted(r, d, "left")
    e = np.searchsorted(r, bd[a], "right")
    ok = s < e
    if w is None:
        diff += np.bincount(s[ok], minlength=nr + 1)[:nr + 1]
        diff -= np.bincount(e[ok], minlength=nr + 1)[:nr + 1]
    else:
        wt = (w[a] * w[b])[ok]
        diff += np.bincount(s[ok], wt, minlength=nr + 1)[:nr + 1]
        diff -= np.bincount(e[ok], wt, minlength=nr + 1)[:nr + 1]
    num = np.cumsum(diff)[:nr]
    bc = bd[c]
    if w is None:
        bs = np.sort(bc)
        elig = len(c) - np.searchsorted(bs, r, "left")
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(elig > 0, num / elig * area / n, np.nan)
    wc = w[c]
    o = np.argsort(bc)
    cw = np.r_[np.cumsum(wc[o][::-1])[::-1], 0.0]           # sum of w over centres with bd >= value
    den = cw[np.searchsorted(bc[o], r, "left")]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def L_minus_r(K, r):
    return np.sqrt(np.maximum(K, 0) / math.pi) - r


# ------------------------------------------------------------------------------------------ density
def kernel_density(win, P, bw):
    """Edge-corrected Gaussian kernel density (cells per um^2) on the window raster, and leave-one-out
    values at the points. Worked out on a coarser grid (bandwidth / 6) for speed."""
    from scipy.ndimage import gaussian_filter
    h0 = win.h
    f = max(1, int(bw / (6 * h0)))
    h = h0 * f
    nx, ny = win.mask.shape
    cx, cy = (nx + f - 1) // f, (ny + f - 1) // f
    key = ("kde", f, bw)
    if getattr(win, "_kde_key", None) != key:
        M = np.zeros((cx * f, cy * f))
        M[:nx, :ny] = win.mask
        Mc = M.reshape(cx, f, cy, f).mean(axis=(1, 3))
        win._kde_mass = gaussian_filter(Mc, bw / h, mode="constant")
        win._kde_key = key
    mass = win._kde_mass
    ix = np.clip(((P[:, 0] - win.xs[0]) / h0 + 0.5).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - win.ys[0]) / h0 + 0.5).astype(int), 0, ny - 1)
    C = np.zeros((cx, cy))
    np.add.at(C, (ix // f, iy // f), 1.0)
    num = gaussian_filter(C, bw / h, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        lamc = num / (np.maximum(mass, 1e-9) * h * h)
    lam = np.repeat(np.repeat(lamc, f, axis=0), f, axis=1)[:nx, :ny].copy()
    lam[~win.mask] = 0.0
    self_w = 1.0 / (2 * math.pi * bw * bw)                    # one cell's own kernel height, per um^2
    m_pts = np.maximum(mass[ix // f, iy // f], 1e-9)
    lam_pts = lam[ix, iy] - self_w / m_pts
    floor = 0.05 * len(P) / win.area
    return lam, np.maximum(lam_pts, floor)


# ------------------------------------------------------------------------------------------ envelopes
def _summary(obs, sims, alpha=0.05):
    sims = np.asarray(sims)
    ok = np.isfinite(obs) & np.all(np.isfinite(sims), axis=0)
    mean = np.nanmean(sims, axis=0)
    lo = np.nanpercentile(sims, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(sims, 100 * (1 - alpha / 2), axis=0)
    nsim = len(sims)
    # leave-one-out mean for each simulation's own deviation (as spatstat does)
    loo = (mean[None] * nsim - sims) / max(nsim - 1, 1)
    dev_obs = np.abs(obs - mean)[ok]
    dev_sim = np.abs(sims - loo)[:, ok]
    mad_obs, mad_sim = float(np.max(dev_obs)), np.max(dev_sim, axis=1)
    dclf_obs, dclf_sim = float(np.sum(dev_obs ** 2)), np.sum(dev_sim ** 2, axis=1)
    p_mad = (1 + np.sum(mad_sim >= mad_obs)) / (nsim + 1)
    p_dclf = (1 + np.sum(dclf_sim >= dclf_obs)) / (nsim + 1)
    k = max(1, int(math.floor(alpha * (nsim + 1))))
    g = np.sort(mad_sim)[::-1][k - 1]                      # global envelope half-width
    above = ok & (obs > hi)
    below = ok & (obs < lo)
    return dict(mean=mean, lo=lo, hi=hi, glo=mean - g, ghi=mean + g, p_mad=float(p_mad), p_dclf=float(p_dclf),
                above=above, below=below, nsim=nsim)


def _ranges(r, mask):
    """Runs of True in mask as (r_from, r_to)."""
    out = []
    start = None
    for k, m in enumerate(mask):
        if m and start is None:
            start = k
        if not m and start is not None:
            out.append((r[start], r[k - 1]))
            start = None
    if start is not None:
        out.append((r[start], r[len(mask) - 1]))
    return out


# ------------------------------------------------------------------------------------------ position model
def position_model(win, P, od=None, dorsal=None, terms=("dv", "nt", "ecc")):
    """Poisson regression of density on position (Berman-Turner quadrature on the window raster).
    Returns coefficients as % change per mm and the likelihood-ratio test against a flat density."""
    from scipy.stats import chi2
    ctr = np.array([od["x"], od["y"]]) if od is not None else win.cells_xy.mean(0)
    if dorsal is not None:
        v = np.asarray(dorsal, float) - ctr
        up = v / max(np.hypot(*v), 1e-9)
    else:
        up = np.array([0.0, -1.0])                                # picture top
    side = np.array([-up[1], up[0]])

    def X(Q):
        d = (Q - ctr) / 1000.0
        cols = {"dv": d @ up, "nt": d @ side, "ecc": np.hypot(d[:, 0], d[:, 1])}
        return np.column_stack([np.ones(len(Q))] + [cols[t] for t in terms])

    h = win.h
    nx, ny = win.mask.shape
    ix = np.clip(((P[:, 0] - win.xs[0]) / h + 0.5).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - win.ys[0]) / h + 0.5).astype(int), 0, ny - 1)
    flat = np.ravel_multi_index((ix, iy), (nx, ny))
    idx = np.flatnonzero(win.mask.ravel())
    # coarsen the raster for speed (about 20 000 quadrature cells)
    f = max(1, int(round(math.sqrt(len(idx) / 20000))))
    cx, cy = np.unravel_index(idx, (nx, ny))
    key = (cx // f) * (ny // f + 1) + (cy // f)
    uk, inv = np.unique(key, return_inverse=True)
    area = np.bincount(inv) * h * h / 1e6                              # mm^2
    Q = np.c_[np.bincount(inv, win.xs[cx]), np.bincount(inv, win.ys[cy])] / np.bincount(inv)[:, None]
    pk = (ix // f) * (ny // f + 1) + (iy // f)
    pos = np.searchsorted(uk, pk)
    ok = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == pk)
    y = np.bincount(pos[ok], minlength=len(uk)).astype(float)
    Xq = X(Q)
    off = np.log(area)
    beta = np.zeros(Xq.shape[1])
    beta[0] = math.log(max(y.sum(), 1) / area.sum())
    for _ in range(50):                                                # IRLS
        eta = Xq @ beta + off
        mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        W = mu
        XtW = Xq.T * W
        nb = np.linalg.solve(XtW @ Xq + 1e-9 * np.eye(len(beta)), XtW @ z)
        if np.max(np.abs(nb - beta)) < 1e-8:
            beta = nb
            break
        beta = nb
    mu = np.exp(Xq @ beta + off)
    cov = np.linalg.inv((Xq.T * mu) @ Xq)
    se = np.sqrt(np.diag(cov))
    ll = float(np.sum(y * np.log(np.maximum(mu, 1e-300)) - mu))
    mu0 = area * y.sum() / area.sum()
    ll0 = float(np.sum(y * np.log(np.maximum(mu0, 1e-300)) - mu0))
    lr = 2 * (ll - ll0)
    df = len(terms)
    names = {"dv": "towards dorsal", "nt": "sideways (nasal/temporal)", "ecc": "away from the optic disc"}
    eff = []
    for k, t in enumerate(terms, start=1):
        b, s = beta[k], se[k]
        p = float(2 * (1 - _norm_cdf(abs(b / s)))) if s > 0 else float("nan")
        eff.append(dict(term=t, label=names[t], pct_per_mm=100 * (math.exp(b) - 1),
                        ci=(100 * (math.exp(b - 1.96 * s) - 1), 100 * (math.exp(b + 1.96 * s) - 1)), p=p))
    return dict(lr=lr, df=df, p=float(chi2.sf(lr, df)), effects=eff, centre=ctr.tolist(), up=up.tolist(),
                base_density=math.exp(beta[0]))


def _norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# ------------------------------------------------------------------------------------------ the analysis
def analyse(outline, P, margin=0.0, rmax=None, nr=60, nsim=999, bw=300.0, od=None, dorsal=None,
            inhom=True, seed=1, progress=None, should_stop=None, max_centres=3000):
    """Everything above for one cell pattern P (n x 2 um). Returns a dict for drawing and reporting."""
    progress = progress or (lambda msg, frac: None)
    rng = np.random.default_rng(seed)
    win = Window(outline, margin)
    P = np.asarray(P, float).reshape(-1, 2)
    keep = win.contains(P)
    X = P[keep]
    n = len(X)
    if n < 10:
        raise ValueError("Only %d cells inside the window: too few for spatial statistics." % n)
    lam_mean = n / win.area
    if rmax is None:
        # spatstat's default rule of thumb: a quarter of the window's shorter side, capped so ~ 60 neighbours
        side = min(np.ptp(win.cells_xy[:, 0]), np.ptp(win.cells_xy[:, 1]))
        rmax = min(0.25 * side, math.sqrt(60 / (math.pi * lam_mean)) * 2.5)
    r = np.linspace(0, rmax, nr + 1)[1:]
    m = min(n, int(max_centres)) if max_centres else n

    def centres(rg, k):
        return None if m >= k else rg.choice(k, m, replace=False)
    bd = win.bdist(X)
    obs = L_minus_r(k_border(X, bd, win.area, r, centres=centres(rng, n)), r)
    lam_grid = None
    if inhom:
        lam_grid, lam_pts = kernel_density(win, X, bw)
        obs_i = L_minus_r(k_border(X, bd, win.area, r, 1.0 / lam_pts, centres=centres(rng, n)), r)
        wts = lam_grid[win.mask]
        wts = wts / wts.sum()

    def one(sd):
        rg = np.random.default_rng([seed, sd])
        Y = win.sample(n, rg)
        out = [L_minus_r(k_border(Y, win.bdist(Y), win.area, r, centres=centres(rg, n)), r)]
        if inhom:
            Z = win.sample(n, rg, wts)
            _, lz = kernel_density(win, Z, bw)            # re-estimated for each pattern, as for the data
            wz = 1.0 / lz
            out.append(L_minus_r(k_border(Z, win.bdist(Z), win.area, r, wz, centres=centres(rg, n)), r))
        return out
    sims = np.empty((nsim, len(r)))
    sims_i = np.empty((nsim, len(r)))
    import os
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, sd) for sd in range(nsim)]
        for k, f in enumerate(futs):
            if should_stop and should_stop():
                for g in futs:
                    g.cancel()
                raise RuntimeError("Stopped")
            o = f.result()
            sims[k] = o[0]
            if inhom:
                sims_i[k] = o[1]
            if k % 5 == 0:
                progress("Simulating random patterns (%d of %d)" % (k + 1, nsim), (k + 1) / nsim)
    res = dict(n=n, n_all=len(P), margin=win.margin, area_mm2=win.area / 1e6, full_area_mm2=win.full_area / 1e6,
               density=lam_mean * 1e6, r=r, obs=obs, env=_summary(obs, sims), nsim=nsim, bw=bw, outline=win.outline,
               X=X, inhom=inhom, centres=m)
    if inhom:
        res["obs_i"] = obs_i
        res["env_i"] = _summary(obs_i, sims_i)
        res["lam_grid"] = lam_grid * 1e6
        res["grid"] = (win.xs, win.ys, win.mask)
    try:
        res["model"] = position_model(win, X, od, dorsal)
    except Exception as e:                                               # never lose the rest
        res["model_error"] = str(e)
    res["verdict"] = verdict(res)
    progress("Done", 1.0)
    return res


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "p = n/a"
    if p < 0.0001:
        return "p < 0.0001"
    return "p = %.2g" % p if p < 0.01 else "p = %.3g" % p


def verdict(res):
    """Plain-language reading of the result."""
    r = res["r"]
    e = res["env"]
    lines = []

    def where(mask):
        rr = _ranges(r, mask)
        return ", ".join(("%.0f µm" % a) if abs(b - a) < 1e-6 else ("%.0f-%.0f µm" % (a, b)) for a, b in rr)
    sig = e["p_mad"] < 0.05
    lines.append("Window: %s (%.2f mm², %d of %d cells; edge margin %.0f µm)." %
                 ("whole outline" if not res["margin"] else "outline cropped by %.0f µm" % res["margin"],
                  res["area_mm2"], res["n"], res["n_all"], res["margin"]))
    if sig:
        kinds = []
        if e["above"].any():
            kinds.append("clustered (closer together than random) at %s" % where(e["above"]))
        if e["below"].any():
            kinds.append("regularly spaced (further apart than random) at %s" % where(e["below"]))
        lines.append("Compared with randomness: the cells are %s (global MAD test %s, DCLF %s, %d simulations)."
                     % (" and ".join(kinds) or "different from random", fmt_p(e["p_mad"]), fmt_p(e["p_dclf"]), e["nsim"]))
    else:
        lines.append("Compared with randomness: no difference (global MAD test %s, DCLF %s, %d simulations)."
                     % (fmt_p(e["p_mad"]), fmt_p(e["p_dclf"]), e["nsim"]))
    if res.get("inhom"):
        ei = res["env_i"]
        sig_i = ei["p_mad"] < 0.05
        if sig and not sig_i:
            lines.append("After allowing for the smooth change in density (%.0f µm smoothing) the pattern is random "
                         "(%s): the departure above is a density GRADIENT, not clustering." % (res["bw"], fmt_p(ei["p_mad"])))
        elif sig_i:
            k = []
            if ei["above"].any():
                k.append("clustering at %s" % where(ei["above"]))
            if ei["below"].any():
                k.append("regular spacing at %s" % where(ei["below"]))
            lines.append("After allowing for the density gradient there is still %s (%s): this is not explained "
                         "by the gradient alone." % (" and ".join(k) or "a departure", fmt_p(ei["p_mad"])))
        else:
            lines.append("After allowing for the density gradient: also random (%s)." % fmt_p(ei["p_mad"]))
    m = res.get("model")
    if m:
        if m["p"] < 0.05:
            bits = ["%+.0f%% per mm %s (%s)" % (x["pct_per_mm"], x["label"], fmt_p(x["p"])) for x in m["effects"] if x["p"] < 0.05]
            lines.append("Density changes with position (likelihood-ratio test %s): %s." % (fmt_p(m["p"]), "; ".join(bits)))
        else:
            lines.append("Density does not change detectably with position (likelihood-ratio test %s)." % fmt_p(m["p"]))
    short = [a for a, b in _ranges(r, e["below"]) if a < 40] + ([a for a, b in _ranges(r, res["env_i"]["below"]) if a < 40]
                                                                 if res.get("inhom") else [])
    if short:
        lines.append("Regular spacing at the shortest distances (below about one cell body, 5-30 µm) only shows that "
                     "cells cannot overlap; it is expected for any cell type.")
    return lines


# ------------------------------------------------------------------------------------------ drawing
def draw(fig, res, title=None):
    """L(r) - r with envelopes (homogeneous and, if run, inhomogeneous), and the density used."""
    fig.clear()
    two = res.get("inhom")
    axs = fig.subplots(1, 2 if two else 1, squeeze=False)[0]
    r = res["r"]
    for ax, key, ek, lab in ((axs[0], "obs", "env", "Compared with randomness (CSR)"),
                             (axs[1] if two else None, "obs_i", "env_i", "Allowing for the density gradient")):
        if ax is None:
            continue
        e = res[ek]
        ax.fill_between(r, e["glo"], e["ghi"], color="#cfe3ea", label="global envelope (95%)")
        ax.fill_between(r, e["lo"], e["hi"], color="#9cc8d4", label="pointwise 2.5-97.5%")
        ax.plot(r, e["mean"], color="#5f6b73", lw=1, ls="--", label="random (mean)")
        ax.plot(r, res[key], color="#c0392b", lw=2, label="observed")
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_xlabel("distance r (µm)")
        ax.set_ylabel("L(r) − r (µm)")
        ax.set_title("%s\nMAD %s   DCLF %s" % (lab, fmt_p(e["p_mad"]), fmt_p(e["p_dclf"])), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle(title or "Spatial statistics (%d cells, edge margin %.0f µm)" % (res["n"], res["margin"]), fontsize=11)
    fig.tight_layout()


def table_rows(res):
    rows = [["r_um", "L_minus_r", "csr_mean", "csr_lo", "csr_hi", "csr_global_lo", "csr_global_hi"]]
    e = res["env"]
    for k, rr in enumerate(res["r"]):
        rows.append([round(float(rr), 3), float(res["obs"][k]), float(e["mean"][k]), float(e["lo"][k]), float(e["hi"][k]),
                     float(e["glo"][k]), float(e["ghi"][k])])
    if res.get("inhom"):
        ei = res["env_i"]
        rows[0] += ["Linhom_minus_r", "inhom_mean", "inhom_lo", "inhom_hi"]
        for k in range(len(res["r"])):
            rows[k + 1] += [float(res["obs_i"][k]), float(ei["mean"][k]), float(ei["lo"][k]), float(ei["hi"][k])]
    return rows
