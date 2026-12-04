"""Z-stacks: turning a stack into the flat 2-D picture CellCount counts on.

Three ways (saved per image in <image>_cellcount_regions/stack.json, shared by all channels):

* "max":   brightest value through the whole stack (maximum projection), as before.
* "slices": the same flat picture, and the slices are kept to look through while counting
           (sliceview.py; the Slice list is ready from the start).
* "layer": follow one retinal layer (e.g. the INL) whose depth changes across the flat-mount
           (the tissue is never perfectly flat, and each tile of a tile scan can sit at its own depth).

  1. The stack of one channel (the "guide" channel, in which the layer is clearest) is read once at
     about 1.5 µm per pixel. In every 20 µm block and every slice two scores are kept: brightness
     (mean of the lightly smoothed picture) and sharpness (in-focus detail, Laplacian squared).
  2. Blocks are pooled into regions (default 60 µm). In each region the layer is the slice with the
     best score (sub-slice by a parabola), inside the slices the user allows. Regions with no clear
     peak (no tissue, or nothing stained) and outliers against their neighbours are dropped and filled
     from the neighbours by a smooth (normalised Gaussian) surface.
  3. Each pixel then takes the slices within +/- thickness/2 of (surface + offset), combined by
     maximum (default) or mean. The contour and everything after stays 2-D.

Only one plane (or a band of rows of it) is held in memory at a time: the full-resolution pass reads
each needed slice once, strip by strip, and only the slices the band touches anywhere are read.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from . import formats

DEFAULTS = dict(mode="max", guide=0, method="bright", region_um=60.0, smooth=1.0, z_from=0, z_to=None,
                offset_um=0.0, thick_um=8.0, combine="max", z_um=None, pick=0)
EST_UM = 1.5       # µm per pixel of the depth-finding pass
BLOCK_UM = 20.0    # score block
PREVIEW_MAX = 1400  # preview pictures are at most this many pixels across
STRIP = 1024


def cfg_path(base):
    return os.path.join(base, "stack.json")


def load_cfg(base):
    c = dict(DEFAULTS)
    try:
        with open(cfg_path(base)) as f:
            c.update(json.load(f))
    except Exception:
        pass
    return c


def save_cfg(base, cfg):
    os.makedirs(base, exist_ok=True)
    keep = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    with open(cfg_path(base) + ".tmp", "w") as f:
        json.dump(keep, f, indent=1)
    os.replace(cfg_path(base) + ".tmp", cfg_path(base))


def depth_path(base):
    return os.path.join(base, "stack_depth.npz")


def signature(base, n_z):
    """Short id of how the stack is flattened ('' = maximum projection), for cache stamps."""
    if n_z <= 1:
        return ""
    c = load_cfg(base)
    if c["mode"] != "layer":
        return ""
    h = hashlib.md5(json.dumps({k: c[k] for k in sorted(DEFAULTS)}, sort_keys=True).encode())
    try:
        with open(depth_path(base), "rb") as f:
            h.update(f.read())
    except OSError:
        pass
    return "layer-" + h.hexdigest()[:12]


def z_step(rd, cfg=None):
    """µm between slices: the file's value unless the user typed one (default 1 µm)."""
    v = (cfg or {}).get("z_um") or rd.z_um
    return float(v) if v else 1.0


# ------------------------------------------------------------------ depth-finding pass
def _factor(rd, target_um):
    um = rd.um_per_px or 1.0
    return max(1, int(round(target_um / um)))


def preview_factor(rd):
    return max(1, int(math.ceil(max(rd.H, rd.W) / PREVIEW_MAX)))


def scores_path(base, ch):
    return os.path.join(base, "stack_scores_c%d.npz" % ch)


def preview_path(base, ch):
    return os.path.join(base, "stack_preview_c%d.npy" % ch)


def _scores_plane(a, bpx):
    """Brightness and sharpness sums of one est-resolution plane in bpx-pixel blocks."""
    from scipy import ndimage as ndi
    a = a.astype(np.float32)
    sm = ndi.gaussian_filter(a, 1.0)
    lap = ndi.laplace(sm)
    sh = lap * lap
    h, w = a.shape
    gy, gx = -(-h // bpx), -(-w // bpx)

    def bs(x):
        p = np.zeros((gy * bpx, gx * bpx), np.float32)
        p[:h, :w] = x
        return p.reshape(gy, bpx, gx, bpx).sum(axis=(1, 3))
    cnt = np.zeros((gy * bpx, gx * bpx), np.float32)
    cnt[:h, :w] = 1
    return bs(sm), bs(sh), cnt.reshape(gy, bpx, gx, bpx).sum(axis=(1, 3))


def scan(rd, base, ch, progress=None, cancelled=None):
    """Read one channel's stack once: block scores (for the depth) and a small preview stack.
    Saved in base; returns (scores dict, preview memmap)."""
    say = progress or (lambda *_: None)
    fe = _factor(rd, EST_UM)
    fp = preview_factor(rd)
    bpx = max(2, int(round(BLOCK_UM / ((rd.um_per_px or 1.0) * fe))))
    pv_shape = (rd.n_z, -(-rd.H // fp), -(-rd.W // fp))
    os.makedirs(base, exist_ok=True)
    pp = preview_path(base, ch)
    pv = np.lib.format.open_memmap(pp + ".tmp", mode="w+", dtype=np.float32, shape=pv_shape)
    bright = sharp = cnt = None
    for z in range(rd.n_z):
        if cancelled and cancelled():
            del pv
            os.remove(pp + ".tmp")
            raise RuntimeError("cancelled")
        say("Reading slice %d of %d of the stack..." % (z + 1, rd.n_z), z / rd.n_z)
        est = rd.small(ch, z, fe)
        b, s, n = _scores_plane(est, bpx)
        if bright is None:
            bright = np.zeros((rd.n_z,) + b.shape, np.float32)
            sharp = np.zeros_like(bright)
            cnt = n
        bright[z], sharp[z] = b, s
        # preview from the est picture when it divides evenly, else read again
        if fp % fe == 0:
            p = formats._block_mean(est, fp // fe)
        else:
            p = rd.small(ch, z, fp)
        pv[z, :p.shape[0], :p.shape[1]] = p[:pv_shape[1], :pv_shape[2]]
    pv.flush()
    del pv
    os.replace(pp + ".tmp", pp)
    sc = dict(bright=bright, sharp=sharp, cnt=cnt, block_px=np.array(bpx * fe), H=np.array(rd.H), W=np.array(rd.W))
    np.savez_compressed(scores_path(base, ch), **sc)
    say("", 1.0)
    return sc, np.load(pp, mmap_mode="r")


def preview_stack(rd, base, ch, progress=None):
    """Small stack of a channel for the preview (made the first time)."""
    pp = preview_path(base, ch)
    if os.path.exists(pp):
        a = np.load(pp, mmap_mode="r")
        if a.shape[0] == rd.n_z:
            return a
    os.makedirs(base, exist_ok=True)
    fp = preview_factor(rd)
    shape = (rd.n_z, -(-rd.H // fp), -(-rd.W // fp))
    pv = np.lib.format.open_memmap(pp + ".tmp", mode="w+", dtype=np.float32, shape=shape)
    for z in range(rd.n_z):
        if progress:
            progress("Reading slice %d of %d..." % (z + 1, rd.n_z), z / rd.n_z)
        p = rd.small(ch, z, fp)
        pv[z, :p.shape[0], :p.shape[1]] = p[:shape[1], :shape[2]]
    pv.flush()
    del pv
    os.replace(pp + ".tmp", pp)
    return np.load(pp, mmap_mode="r")


def load_scores(base, ch, rd=None):
    p = scores_path(base, ch)
    if not os.path.exists(p):
        return None
    d = dict(np.load(p))
    if rd is not None and (int(d["H"]) != rd.H or int(d["W"]) != rd.W or d["bright"].shape[0] != rd.n_z):
        return None
    return d


def find_surface(sc, cfg, rd):
    """Depth of the layer (in slices, float) on a grid of regions. Returns dict(depth, conf, used,
    region_px) where region_px is the region size in full-resolution pixels."""
    from scipy import ndimage as ndi
    S = sc["sharp"] if cfg["method"] == "sharp" else sc["bright"]
    cnt = sc["cnt"]
    nz, gy, gx = S.shape
    bpx = int(sc["block_px"])
    k = max(1, int(round(float(cfg["region_um"]) / (bpx * (rd.um_per_px or 1.0)))))
    Gy, Gx = -(-gy // k), -(-gx // k)

    def pool(a):
        p = np.zeros(a.shape[:-2] + (Gy * k, Gx * k), np.float32)
        p[..., :gy, :gx] = a
        return p.reshape(a.shape[:-2] + (Gy, k, Gx, k)).sum(axis=(-3, -1))
    n = pool(cnt)
    R = pool(S) / np.maximum(n, 1)
    z0 = int(max(0, min(nz - 1, cfg.get("z_from") or 0)))
    z1 = cfg.get("z_to")
    z1 = nz - 1 if z1 is None else int(max(z0, min(nz - 1, z1)))
    sub = R[z0:z1 + 1]
    pick = int(cfg.get("pick", 0) or 0)
    has = np.ones(sub.shape[1:], bool)
    if pick == 0 or sub.shape[0] < 3:
        i = np.argmax(sub, axis=0)
    else:   # the k-th clear peak counted from the first slice (k > 0) or from the last (k < 0)
        sm = ndi.gaussian_filter1d(sub, 0.7, axis=0, mode="nearest") if sub.shape[0] >= 4 else sub
        mx, mn = sm.max(axis=0), sm.min(axis=0)
        up = np.concatenate([np.full((1,) + sm.shape[1:], -np.inf), sm[:-1]], 0)
        dn = np.concatenate([sm[1:], np.full((1,) + sm.shape[1:], -np.inf)], 0)
        peak = (sm >= up) & (sm > dn) & ((sm - mn) >= 0.3 * np.maximum(mx - mn, 1e-6))
        order = np.cumsum(peak, axis=0) if pick > 0 else np.cumsum(peak[::-1], axis=0)[::-1]
        want = abs(pick)
        hit = peak & (order == want)
        has = hit.any(axis=0)
        i = np.where(has, np.argmax(hit, axis=0), np.argmax(sub, axis=0))
    zz = i.astype(np.float32) + z0
    # sub-slice peak
    if sub.shape[0] >= 3:
        ii = np.clip(i, 1, sub.shape[0] - 2)
        a = np.take_along_axis(sub, (ii - 1)[None], 0)[0]
        b = np.take_along_axis(sub, ii[None], 0)[0]
        c = np.take_along_axis(sub, (ii + 1)[None], 0)[0]
        den = a - 2 * b + c
        d = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(np.abs(den) > 1e-12, den, 1), 0)
        inner = (i >= 1) & (i <= sub.shape[0] - 2)
        zz = np.where(inner, ii + np.clip(d, -0.5, 0.5) + z0, zz).astype(np.float32)
    pk = np.take_along_axis(sub, i[None], 0)[0]
    med = np.median(sub, axis=0)
    lo = sub.min(axis=0)
    conf = (pk - med) / np.maximum(pk - lo, 1e-6) if sub.shape[0] > 1 else np.ones_like(pk)
    # tissue: regions whose brightness is well above the darkest regions
    br = (sc["bright"] / np.maximum(sc["cnt"], 1)[None]).max(axis=0)
    brR = pool(br * cnt) / np.maximum(n, 1)
    full = n >= 0.5 * n.max()
    vals = brR[full]
    if vals.size:
        bg = np.percentile(vals, 5)
        top = np.percentile(vals, 95)
        tissue = brR > bg + 0.15 * (top - bg)
    else:
        tissue = np.ones_like(brR, bool)
    use = full & tissue & has & (conf > 0.2) & (pk > lo)
    # outliers against the neighbourhood median
    if use.sum() >= 9:
        zm = np.where(use, zz, np.nan)
        med_n = ndi.generic_filter(zm, np.nanmedian, size=5, mode="nearest")
        spread = max(1.0, 0.1 * nz)
        use &= ~(np.abs(zz - np.nan_to_num(med_n, nan=zz)) > 2.5 * spread)
    w = use.astype(np.float32) * np.clip(conf, 0, 1)
    sig = max(0.0, float(cfg.get("smooth", 1.0)))
    if w.sum() == 0:
        depth = np.full(zz.shape, (z0 + z1) / 2.0, np.float32)
    else:
        if sig > 0:
            num = ndi.gaussian_filter(zz * w, sig, mode="nearest")
            den = ndi.gaussian_filter(w, sig, mode="nearest")
            # fill wide gaps with a broad version
            num2 = ndi.gaussian_filter(zz * w, max(4 * sig, 4), mode="nearest")
            den2 = ndi.gaussian_filter(w, max(4 * sig, 4), mode="nearest")
            with np.errstate(invalid="ignore", divide="ignore"):
                d1 = num / den
                d2 = num2 / den2
            fill = np.where(den2 > 1e-6, d2, float(np.average(zz, weights=w)))
            depth = np.where(den > 0.05 * (den.max() if den.size else 1), d1, fill)
        else:
            depth = zz.copy()
            if (~use).any():
                idx = ndi.distance_transform_edt(~use, return_distances=False, return_indices=True)
                depth = zz[tuple(idx)]
        depth = np.clip(depth, z0, z1).astype(np.float32)
    return dict(depth=depth, conf=conf.astype(np.float32), used=use, raw=zz, region_px=np.array(k * bpx))


def save_depth(base, surf):
    np.savez(depth_path(base) + ".tmp.npz", depth=surf["depth"], region_px=surf["region_px"],
             used=surf["used"], raw=surf["raw"])
    os.replace(depth_path(base) + ".tmp.npz", depth_path(base))


def load_depth(base):
    try:
        d = np.load(depth_path(base))
        return dict(depth=d["depth"], region_px=d["region_px"], used=d["used"], raw=d["raw"])
    except Exception:
        return None


# ------------------------------------------------------------------ surface at any pixel
class Surface:
    """Layer centre (slices) at full-resolution pixels, from the region grid (bilinear between
    region centres)."""

    def __init__(self, depth, region_px, H, W):
        self.d = np.asarray(depth, np.float32)
        self.r = float(region_px)
        self.H, self.W = H, W
        gx = self.d.shape[1]
        xs = (np.arange(W) + 0.5) / self.r - 0.5
        self._xi = np.clip(np.floor(xs).astype(int), 0, max(0, gx - 2))
        self._xt = np.clip(xs - self._xi, 0, 1).astype(np.float32) if gx > 1 else np.zeros(W, np.float32)
        if gx > 1:
            self.rowx = self.d[:, self._xi] * (1 - self._xt) + self.d[:, self._xi + 1] * self._xt
        else:
            self.rowx = np.repeat(self.d[:, :1], W, axis=1)

    def rows(self, y0, y1):
        gy = self.d.shape[0]
        ys = (np.arange(y0, y1) + 0.5) / self.r - 0.5
        if gy == 1:
            return np.repeat(self.rowx[:1], y1 - y0, axis=0)
        yi = np.clip(np.floor(ys).astype(int), 0, gy - 2)
        yt = np.clip(ys - yi, 0, 1).astype(np.float32)[:, None]
        return self.rowx[yi] * (1 - yt) + self.rowx[yi + 1] * yt


def band(cfg, rd):
    """(offset in slices, half thickness in slices)."""
    zs = z_step(rd, cfg)
    off = float(cfg.get("offset_um", 0.0)) / zs
    half = max(0.5, float(cfg.get("thick_um", 8.0)) / 2.0 / zs)
    return off, half


def flatten_preview(pv, cfg, rd, depth, region_px):
    """The flattened preview picture of a preview stack (fast, for the dialog)."""
    nz, h, w = pv.shape
    f = preview_factor(rd)
    s = Surface(depth, region_px / f, h, w)
    zc = s.rows(0, h)
    off, half = band(cfg, rd)
    zc = zc + off
    out = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for z in range(nz):
        m = (z >= zc - half) & (z <= zc + half)
        if not m.any():
            continue
        a = np.asarray(pv[z])
        if cfg.get("combine") == "mean":
            out += np.where(m, a, 0)
        else:
            out = np.where(m & ((cnt == 0) | (a > out)), a, out)
        cnt += m
    if cfg.get("combine") == "mean":
        out = out / np.maximum(cnt, 1)
    return out


def needed_slices(cfg, rd, surf):
    off, half = band(cfg, rd)
    d = surf.d
    lo = int(max(0, math.ceil(float(d.min()) + off - half - 1e-6)))
    hi = int(min(rd.n_z - 1, math.floor(float(d.max()) + off + half + 1e-6)))
    return lo, max(lo, hi)


def build_plane(rd, base, ch, out_path, progress=None):
    """Write the flat picture of channel ch at full resolution to out_path (.npy, source dtype)."""
    cfg = load_cfg(base)
    say = progress or (lambda *_: None)
    H, W = rd.H, rd.W
    dt = np.dtype(rd.dtype)
    if dt.kind == "f":
        dt = np.dtype(np.float32)
    out = np.lib.format.open_memmap(out_path + ".tmp", mode="w+", dtype=dt, shape=(H, W))
    if rd.n_z <= 1 or cfg["mode"] != "layer":
        for z in range(rd.n_z):
            for y0 in range(0, H, STRIP):
                y1 = min(H, y0 + STRIP)
                a = rd.rows(ch, z, y0, y1)
                if z == 0:
                    out[y0:y1] = a
                else:
                    np.maximum(out[y0:y1], a, out=out[y0:y1])
            say("Reading the image (first time only): slice %d of %d..." % (z + 1, rd.n_z)
                if rd.n_z > 1 else "Reading the image (first time only)...", (z + 1) / rd.n_z * 0.3)
    else:
        dep = load_depth(base)
        if dep is None:
            raise RuntimeError("The layer has not been found yet for this stack.")
        surf = Surface(dep["depth"], float(dep["region_px"]), H, W)
        off, half = band(cfg, rd)
        z_lo, z_hi = needed_slices(cfg, rd, surf)
        mean = cfg.get("combine") == "mean"
        acc = cnt = None
        if mean:
            acc = np.lib.format.open_memmap(out_path + ".sum.tmp", mode="w+", dtype=np.float32, shape=(H, W))
            cnt = np.lib.format.open_memmap(out_path + ".cnt.tmp", mode="w+", dtype=np.uint16, shape=(H, W))
        else:
            for y0 in range(0, H, STRIP):
                out[y0:min(H, y0 + STRIP)] = 0
        for z in range(z_lo, z_hi + 1):
            say("Following the layer (first time only): slice %d of %d (slices %d to %d are used)..." %
                (z + 1, rd.n_z, z_lo + 1, z_hi + 1), (z - z_lo + 1) / (z_hi - z_lo + 1) * 0.3)
            for y0 in range(0, H, STRIP):
                y1 = min(H, y0 + STRIP)
                zc = surf.rows(y0, y1) + off
                m = (z >= zc - half) & (z <= zc + half)
                if not m.any():
                    continue
                a = rd.rows(ch, z, y0, y1)
                if mean:
                    acc[y0:y1] += np.where(m, a.astype(np.float32), 0)
                    cnt[y0:y1] += m
                else:
                    o = out[y0:y1]
                    np.copyto(o, np.maximum(o, a), where=m)
        if mean:
            for y0 in range(0, H, STRIP):
                y1 = min(H, y0 + STRIP)
                v = acc[y0:y1] / np.maximum(cnt[y0:y1], 1)
                out[y0:y1] = (v + 0.5).astype(dt) if dt.kind in "ui" else v
            del acc, cnt
            for t in (".sum.tmp", ".cnt.tmp"):
                try:
                    os.remove(out_path + t)
                except OSError:
                    pass
    out.flush()
    del out
    os.replace(out_path + ".tmp", out_path)


def side_view(pv, row):
    """x-z section of the preview stack at a preview row: (n_z, w)."""
    row = int(max(0, min(pv.shape[1] - 1, row)))
    return np.asarray(pv[:, row, :], dtype=np.float32)
