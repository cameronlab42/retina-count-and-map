"""Regional counting: local brightness correction, the tile map and groups of similar tiles.

The retina is not uniform: background, staining brightness and focus change from centre to
periphery, across folds and from one patch to the next. Three things here deal with that:

* LocalNorm      - brightness is corrected against the local background and noise, so a dim and a
                   bright region look alike to the model.
* tile map       - the area inside the outline is cut into tiles (250 µm by default); each tile gets
                   a fingerprint (background, noise, staining, texture, position).
* groups         - tiles with similar fingerprints are grouped; training tiles are suggested from
                   each group and (later stages) settings are fitted per group.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

GRID_UM = 100.0          # the background / noise fields are measured on a grid of this size
TILE_UM = 250.0
GROUP_COLOURS = [(66, 135, 245), (245, 150, 40), (60, 200, 110), (225, 70, 200), (240, 220, 60),
                 (70, 220, 225), (240, 80, 80), (160, 120, 250)]
FP_NAMES = ["background", "noise", "stain", "bright_area", "texture", "edge_um", "centre_frac", "dorsal_frac"]


# --------------------------------------------------------------------------------------
class LocalNorm:
    """Brightness normalisation that follows the local background and noise.

    lo, sp : coarse grids (one value per `cell` working pixels) of the background level (median) and
             of the noise (robust spread) of the working image.
    g0, gs : the whole-image offset and scale (median and 99.9th percentile - median), as before.
    A pixel v becomes (v - lo) / (gs * clip(sp / median(sp), 0.3, 3)).
    """

    def __init__(self, lo, sp, cell, g0, gs, sp_ref):
        self.lo = np.asarray(lo, np.float32)
        self.sp = np.asarray(sp, np.float32)
        self.cell = float(cell)
        self.g0, self.gs, self.sp_ref = float(g0), float(gs), float(sp_ref)
        self.rel = np.clip(self.sp / max(self.sp_ref, 1e-6), 0.3, 3.0).astype(np.float32)

    def _interp(self, grid, y0, x0, h, w):
        """Bilinear sample of a coarse grid at working pixels y0..y0+h, x0..x0+w."""
        gy, gx = grid.shape
        yy = (np.arange(y0, y0 + h) + 0.5) / self.cell - 0.5
        xx = (np.arange(x0, x0 + w) + 0.5) / self.cell - 0.5
        yy = np.clip(yy, 0, gy - 1)
        xx = np.clip(xx, 0, gx - 1)
        yi = np.minimum(np.floor(yy).astype(int), max(gy - 2, 0))
        xi = np.minimum(np.floor(xx).astype(int), max(gx - 2, 0))
        yj = np.minimum(yi + 1, gy - 1)
        xj = np.minimum(xi + 1, gx - 1)
        wy = (yy - yi).astype(np.float32)[:, None]
        wx = (xx - xi).astype(np.float32)[None, :]
        top = grid[yi][:, xi] * (1 - wx) + grid[yi][:, xj] * wx
        bot = grid[yj][:, xi] * (1 - wx) + grid[yj][:, xj] * wx
        return top * (1 - wy) + bot * wy

    def apply(self, block, y0, x0):
        """Normalise a block of the working image whose top-left corner is (y0, x0)."""
        h, w = block.shape
        lo = self._interp(self.lo, y0, x0, h, w)
        rel = self._interp(self.rel, y0, x0, h, w)
        return ((np.asarray(block, np.float32) - lo) / (self.gs * rel)).astype(np.float32)

    def background(self, y0, x0, h, w):
        return self._interp(self.lo, y0, x0, h, w)

    def save(self, path):
        np.savez(path, lo=self.lo, sp=self.sp, cell=self.cell, g0=self.g0, gs=self.gs, sp_ref=self.sp_ref)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["lo"], d["sp"], float(d["cell"]), float(d["g0"]), float(d["gs"]), float(d["sp_ref"]))


def _fill_smooth(a, sigma=1.0):
    ok = ~np.isnan(a)
    if not ok.any():
        return np.zeros_like(a)
    if not ok.all():
        idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    return ndi.gaussian_filter(a, sigma, mode="nearest")


def make_local_norm(work, mask, work_um, global_norm, grid_um=GRID_UM):
    """Measure the background (median) and noise (1.4826 x MAD) on a grid and smooth them."""
    H, W = work.shape
    cell = max(16, int(round(grid_um / work_um)))
    gy, gx = int(math.ceil(H / cell)), int(math.ceil(W / cell))
    lo = np.full((gy, gx), np.nan, np.float32)
    sp = np.full((gy, gx), np.nan, np.float32)
    for i in range(gy):
        rows = np.asarray(work[i * cell:(i + 1) * cell:2, ::2], dtype=np.float32)
        mrow = None if mask is None else mask[i * cell:(i + 1) * cell:2, ::2]
        c2 = max(1, cell // 2)
        for j in range(gx):
            v = rows[:, j * c2:(j + 1) * c2]
            if mrow is not None:
                m = mrow[:v.shape[0], j * c2:j * c2 + v.shape[1]]
                if m.size == 0 or m.mean() < 0.3:
                    continue
                v = v[m]
            else:
                v = v[v > 0]
                if v.size < 50:
                    continue
            med = float(np.median(v))
            lo[i, j] = med
            sp[i, j] = 1.4826 * float(np.median(np.abs(v - med)))
    ok = ~np.isnan(sp)
    sp_ref = float(np.median(sp[ok])) if ok.any() else 1.0
    lo, sp = _fill_smooth(lo), _fill_smooth(sp)
    sp = np.maximum(sp, 1e-3)
    return LocalNorm(lo, sp, cell, global_norm[0], global_norm[1], max(sp_ref, 1e-3))


# --------------------------------------------------------------------------------------
def tile_grid(mask, shape, work_um, tile_um=TILE_UM, min_inside=0.5):
    """Tiles of `tile_um` covering the outline. Returns an int array (n, 4): y0, x0, y1, x1 (working px)
    and the fraction of each tile that lies inside the outline."""
    H, W = shape
    t = max(8, int(round(tile_um / work_um)))
    if mask is not None and mask.any():
        ys = np.flatnonzero(mask.any(axis=1))
        xs = np.flatnonzero(mask.any(axis=0))
        Y0, Y1, X0, X1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    else:
        Y0, Y1, X0, X1 = 0, H, 0, W
    out, frac = [], []
    for y in range(Y0, Y1, t):
        for x in range(X0, X1, t):
            y1, x1 = min(H, y + t), min(W, x + t)
            if (y1 - y) < t * 0.5 or (x1 - x) < t * 0.5:
                continue
            f = 1.0 if mask is None else float(mask[y:y1:4, x:x1:4].mean())
            if f >= min_inside:
                out.append((y, x, y1, x1))
                frac.append(f)
    return np.array(out, int).reshape(-1, 4), np.array(frac, float)


def fingerprints(work, mask, tiles, lnorm, work_um, onh=None, dorsal=None):
    """One row per tile: FP_NAMES. onh / dorsal are (x, y) in working pixels or None."""
    n = len(tiles)
    fp = np.zeros((n, len(FP_NAMES)), np.float64)
    edge = None
    if mask is not None:
        small = mask[::8, ::8]
        edge = ndi.distance_transform_edt(small) * 8 * work_um
    cen = np.column_stack([(tiles[:, 1] + tiles[:, 3]) / 2.0, (tiles[:, 0] + tiles[:, 2]) / 2.0]) if n else np.zeros((0, 2))
    rmax = 1.0
    if onh is not None and n:
        if mask is not None:
            yy, xx = np.nonzero(mask[::16, ::16])
            rmax = float(np.hypot(xx * 16 - onh[0], yy * 16 - onh[1]).max()) or 1.0
        else:
            rmax = float(np.hypot(cen[:, 0] - onh[0], cen[:, 1] - onh[1]).max()) or 1.0
    for i, (y0, x0, y1, x1) in enumerate(tiles):
        raw = np.asarray(work[y0:y1:2, x0:x1:2], dtype=np.float32)
        m = None if mask is None else mask[y0:y1:2, x0:x1:2]
        h, w = raw.shape
        lo = lnorm._interp(lnorm.lo, y0, x0, y1 - y0, x1 - x0)[::2, ::2][:h, :w]
        sp = lnorm._interp(lnorm.sp, y0, x0, y1 - y0, x1 - x0)[::2, ::2][:h, :w]
        z = (raw - lo) / np.maximum(sp, 1e-3)          # in units of the local noise
        zz = z[m] if m is not None and m.any() else z.ravel()
        fp[i, 0] = math.log(max(float(lo.mean()), 1e-3))
        fp[i, 1] = math.log(max(float(sp.mean()), 1e-3))
        fp[i, 2] = float(np.percentile(zz, 99.8))      # how far the brightest things stand out
        fp[i, 3] = float((zz > 4.0).mean())            # share of the tile that is clearly stained
        g1 = ndi.gaussian_filter(z, 1.0)
        tex = g1 - ndi.gaussian_filter(z, 3.0)
        fp[i, 4] = float(tex[m].std() if m is not None and m.any() else tex.std())
        cy, cx = int(cen[i, 1]), int(cen[i, 0])
        fp[i, 5] = min(600.0, float(edge[min(edge.shape[0] - 1, cy // 8), min(edge.shape[1] - 1, cx // 8)])) if edge is not None else 600.0
        if onh is not None:
            fp[i, 6] = float(np.hypot(cen[i, 0] - onh[0], cen[i, 1] - onh[1])) / rmax
            if dorsal is not None:
                ax = np.array([dorsal[0] - onh[0], dorsal[1] - onh[1]], float)
                na = float(np.hypot(*ax)) or 1.0
                fp[i, 7] = float(((cen[i] - np.array(onh, float)) @ ax) / na) / rmax
    return fp


def _robust_z(fp, use):
    Z = np.zeros((len(fp), int(np.sum(use))), np.float64)
    k = 0
    for j in range(fp.shape[1]):
        if not use[j]:
            continue
        v = fp[:, j]
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        if mad < 1e-9:
            mad = v.std() or 1.0
        Z[:, k] = np.clip((v - med) / mad, -4, 4)
        k += 1
    return Z


def group_tiles(fp, k=None, onh=False, dorsal=False, seed=0):
    """Group tiles by their fingerprints (k-means on robust z-scores). k=None picks 3-6 groups by the
    silhouette score. Position counts for less than what the image looks like. Returns labels (0 = the
    largest group) and the z-scored features used."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    n = len(fp)
    use = np.array([True, True, True, True, True, True, bool(onh), bool(onh and dorsal)])
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5])[use]
    Z = _robust_z(fp, use) * w
    if n < 6:
        return np.zeros(n, int), Z
    best = None
    ks = [int(k)] if k else [3, 4, 5, 6]
    for kk in ks:
        kk = max(1, min(kk, n // 2))
        km = KMeans(kk, n_init=6, random_state=seed).fit(Z)
        lab = km.labels_
        if len(ks) == 1 or kk == 1:
            best = (0, lab)
            break
        try:
            s = silhouette_score(Z, lab) if len(np.unique(lab)) > 1 else -1
        except Exception:
            s = -1
        s -= 0.01 * kk          # prefer fewer groups when it makes little difference
        if best is None or s > best[0]:
            best = (s, lab)
    lab = best[1].copy()
    # groups of fewer than 3 tiles join the nearest larger group (unless the number of groups was chosen)
    if not k:
        sizes = np.bincount(lab)
        bigs = [g for g in range(len(sizes)) if sizes[g] >= 3]
        if bigs:
            cents = {g: Z[lab == g].mean(axis=0) for g in bigs}
            for g in range(len(sizes)):
                if 0 < sizes[g] < 3:
                    for i in np.flatnonzero(lab == g):
                        lab[i] = min(bigs, key=lambda b: float(((Z[i] - cents[b]) ** 2).sum()))
    # renumber: largest group first
    order = np.argsort(-np.bincount(lab, minlength=lab.max() + 1))
    remap = np.zeros(len(order), int)
    remap[order] = np.arange(len(order))
    lab = remap[lab]
    used = np.unique(lab)
    remap2 = {g: i for i, g in enumerate(used)}
    return np.array([remap2[g] for g in lab], int), Z


def typical_order(Z, labels, frac=None):
    """For each group, its tiles from the most to the least typical (nearest the group's centre first).
    Whole tiles (fully inside the outline) come before partial ones."""
    out = {}
    for g in np.unique(labels):
        idx = np.flatnonzero(labels == g)
        c = Z[idx].mean(axis=0)
        d = ((Z[idx] - c) ** 2).sum(axis=1)
        if frac is not None:
            d = d + np.where(frac[idx] >= 0.98, 0.0, 1e6)
        out[int(g)] = [int(i) for i in idx[np.argsort(d)]]
    return out


def describe_group(fp, labels, g):
    """Short plain-language summary of how a group differs from the rest of the retina."""
    i = labels == g
    bg = float(np.exp(fp[i, 0]).mean())
    words = []
    names = [("brighter background", "darker background"), ("noisier", "smoother"),
             ("brighter staining", "fainter staining"), ("more stained area", "less stained area"),
             ("more fine detail", "less fine detail"), (None, "nearer the edge"), ("peripheral", "central"),
             ("dorsal", "ventral")]
    devs = []
    for j, (hi, lo) in enumerate(names):
        v = fp[:, j]
        if not np.any(v != v[0]):
            continue
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med)) or (v.std() or 1.0)
        z = float((np.median(v[i]) - med) / mad)
        w = hi if z > 0 else lo
        if abs(z) >= 0.6 and w:
            devs.append((abs(z), w))
    words = [w for _, w in sorted(devs, reverse=True)[:3]]
    return bg, ", ".join(words) if words else "middle of the range"


# --------------------------------------------------------------------------------------
# Settings per group: a smooth field over the retina, and fitting from checked tiles
def bilinear(grid, y0, x0, h, w, step, oy=0.0, ox=0.0):
    """Sample a coarse grid (one value per `step` working px, first cell centred at oy+step/2, ox+step/2)
    at working pixels y0..y0+h, x0..x0+w."""
    gy, gx = grid.shape
    yy = np.clip((np.arange(y0, y0 + h) + 0.5 - oy) / step - 0.5, 0, gy - 1)
    xx = np.clip((np.arange(x0, x0 + w) + 0.5 - ox) / step - 0.5, 0, gx - 1)
    yi = np.minimum(np.floor(yy).astype(int), max(gy - 2, 0))
    xi = np.minimum(np.floor(xx).astype(int), max(gx - 2, 0))
    yj, xj = np.minimum(yi + 1, gy - 1), np.minimum(xi + 1, gx - 1)
    wy = (yy - yi).astype(np.float32)[:, None]
    wx = (xx - xi).astype(np.float32)[None, :]
    top = grid[yi][:, xi] * (1 - wx) + grid[yi][:, xj] * wx
    bot = grid[yj][:, xi] * (1 - wx) + grid[yj][:, xj] * wx
    return top * (1 - wy) + bot * wy


def group_grid(tiles, groups, shape):
    """The groups as a small image, one cell per tile (tiles form a regular grid). Cells without a tile
    take the nearest tile's group. Returns (grid, oy, ox, step)."""
    if not len(tiles):
        return np.zeros((1, 1), int), 0, 0, max(shape)
    step = int(np.bincount(tiles[:, 2] - tiles[:, 0]).argmax())
    oy, ox = int(tiles[:, 0].min()), int(tiles[:, 1].min())
    gy = int(math.ceil((shape[0] - oy) / step))
    gx = int(math.ceil((shape[1] - ox) / step))
    g = np.full((max(gy, 1), max(gx, 1)), -1, int)
    iy = (tiles[:, 0] - oy) // step
    ix = (tiles[:, 1] - ox) // step
    g[iy, ix] = groups
    if (g < 0).any():
        idx = ndi.distance_transform_edt(g < 0, return_distances=False, return_indices=True)
        g = g[tuple(idx)]
    return g, oy, ox, step


class Field:
    """A value per group, blended smoothly across group borders (over about a third of a tile)."""

    def __init__(self, ggrid, oy, ox, step, values, default):
        k = 8
        v = np.array([values.get(int(i), default) for i in range(int(ggrid.max()) + 1)] or [default], np.float32)
        fine = np.repeat(np.repeat(v[ggrid], k, axis=0), k, axis=1)
        self.grid = ndi.gaussian_filter(fine, k * 0.35, mode="nearest").astype(np.float32)
        self.step = step / float(k)
        self.oy, self.ox = oy, ox
        self.lo = float(self.grid.min())

    def block(self, y0, y1, x0, x1):
        return bilinear(self.grid, y0, x0, y1 - y0, x1 - x0, self.step, self.oy, self.ox)

    def at(self, x, y):
        gy, gx = self.grid.shape
        iy = np.clip(((np.asarray(y) - self.oy) / self.step).astype(int), 0, gy - 1)
        ix = np.clip(((np.asarray(x) - self.ox) / self.step).astype(int), 0, gx - 1)
        return self.grid[iy, ix]


def match(found_xy, truth_xy, radius):
    """Greedy one-to-one matching of found cells to true cells within radius (per true cell).
    Returns the number matched."""
    if not len(found_xy) or not len(truth_xy):
        return 0
    from scipy.spatial import cKDTree
    tr = cKDTree(truth_xy)
    d, j = tr.query(found_xy, k=min(3, len(truth_xy)))
    d = np.atleast_2d(d.T).T if d.ndim == 1 else d
    j = np.atleast_2d(j.T).T if j.ndim == 1 else j
    used = np.zeros(len(truth_xy), bool)
    n = 0
    for i in np.argsort(d[:, 0]):
        for dd, jj in zip(d[i], j[i]):
            if dd <= radius[jj] and not used[jj]:
                used[jj] = True
                n += 1
                break
    return n


def score(found, truth, tp):
    """F1 and the count error (found vs true) of a fit."""
    f1 = 2.0 * tp / max(found + truth, 1)
    err = abs(found - truth) / max(truth, 1)
    return f1, err
