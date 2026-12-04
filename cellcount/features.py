"""Pixel features for the fast classifier (the same family Ilastik uses), computed tile by tile.

The model's working image has a fixed pixel size in µm (set from the smallest cell), so a
feature means the same thing on every image whatever its magnification.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

SIGMAS = (1.0, 1.6, 3.5, 5.0, 10.0)   # working pixels
BG_SIGMA = 20.0
HALO = 64
TILE = 512


COARSE = 4                             # the large scales are computed on a 4x reduced copy
COARSE_SIGMAS = (5.0, 10.0)            # = 20 and 40 working pixels
ST_SIGMAS = (1.6, 3.5)                 # structure tensor scales
BIG_HALO = 128


def feature_names():
    n = ["raw"]
    for s in SIGMAS:
        n += ["gauss%g" % s, "log%g" % s, "grad%g" % s, "hess_hi%g" % s, "hess_lo%g" % s]
    n += ["bg%g" % BG_SIGMA, "contrast_small", "contrast_mid", "contrast_large", "zscore_small", "zscore_large"]
    for s in ST_SIGMAS:
        n += ["st_hi%g" % s, "st_lo%g" % s]
    for s in COARSE_SIGMAS:
        n += ["gauss%g" % (s * COARSE), "log%g" % (s * COARSE), "hess_hi%g" % (s * COARSE), "hess_lo%g" % (s * COARSE)]
    n += ["dog10_20", "dog20_40"]
    return n


N_FEATURES = len(feature_names())
N_FINE = 1 + 5 * len(SIGMAS) + 6 + 2 * len(ST_SIGMAS)


def _hess(gs):
    gy = ndi.sobel(gs, 0) / 8.0
    gx = ndi.sobel(gs, 1) / 8.0
    hyy = ndi.sobel(gy, 0) / 8.0
    hxx = ndi.sobel(gx, 1) / 8.0
    hxy = ndi.sobel(gy, 1) / 8.0
    tr = hxx + hyy
    d = np.sqrt(((hxx - hyy) * 0.5) ** 2 + hxy ** 2)
    return gy, gx, tr, d


def compute(img, out=None):
    """Fine-scale features of a float32 image (already brightness-normalised).
    Returns (H, W, N_FINE) float32 (or fills the first N_FINE planes of `out`)."""
    img = np.ascontiguousarray(img, dtype=np.float32)
    if out is None:
        out = np.empty(img.shape + (N_FINE,), np.float32)
    k = 0
    out[..., k] = img; k += 1
    g = {}
    for s in SIGMAS:
        gs = ndi.gaussian_filter(img, s, truncate=3.0)
        g[s] = gs
        gy, gx, tr, d = _hess(gs)
        s2 = s * s
        out[..., k] = gs; k += 1
        out[..., k] = tr * s2; k += 1                      # Laplacian of Gaussian
        out[..., k] = np.hypot(gx, gy) * s; k += 1         # gradient magnitude
        out[..., k] = (tr * 0.5 + d) * s2; k += 1          # Hessian eigenvalues
        out[..., k] = (tr * 0.5 - d) * s2; k += 1
    bg = ndi.gaussian_filter(img, BG_SIGMA, truncate=2.5)
    sq = ndi.gaussian_filter(img * img, BG_SIGMA, truncate=2.5)
    sd = np.sqrt(np.maximum(sq - bg * bg, 0)) + 0.02
    out[..., k] = bg; k += 1
    # brightness relative to the surroundings: lets dim and bright cells look alike
    out[..., k] = g[1.6] - g[5.0]; k += 1
    out[..., k] = g[3.5] - g[10.0]; k += 1
    out[..., k] = g[5.0] - bg; k += 1
    out[..., k] = (g[1.6] - bg) / sd; k += 1
    out[..., k] = (g[5.0] - bg) / sd; k += 1
    # structure tensor eigenvalues: tell lines (dendrites) from blobs (cell bodies)
    for s in ST_SIGMAS:
        gs = g[1.0] if s < 2 else g[1.6]
        gy = ndi.sobel(gs, 0) / 8.0
        gx = ndi.sobel(gs, 1) / 8.0
        jxx = ndi.gaussian_filter(gx * gx, s, truncate=2.5)
        jyy = ndi.gaussian_filter(gy * gy, s, truncate=2.5)
        jxy = ndi.gaussian_filter(gx * gy, s, truncate=2.5)
        tr = (jxx + jyy) * 0.5
        d = np.sqrt(((jxx - jyy) * 0.5) ** 2 + jxy ** 2)
        out[..., k] = np.sqrt(np.maximum(tr + d, 0)); k += 1
        out[..., k] = np.sqrt(np.maximum(tr - d, 0)); k += 1
    return out


def compute_coarse(small):
    """Large-scale features on the 4x reduced image. Returns (h, w, 10) float32."""
    out = np.empty(small.shape + (4 * len(COARSE_SIGMAS) + 2,), np.float32)
    k = 0
    g = {}
    for s in COARSE_SIGMAS:
        gs = ndi.gaussian_filter(small, s, truncate=3.0)
        g[s] = gs
        _, _, tr, d = _hess(gs)
        s2 = s * s
        out[..., k] = gs; k += 1
        out[..., k] = tr * s2; k += 1
        out[..., k] = (tr * 0.5 + d) * s2; k += 1
        out[..., k] = (tr * 0.5 - d) * s2; k += 1
    g25 = ndi.gaussian_filter(small, 2.5, truncate=3.0)
    out[..., k] = g25 - g[5.0]; k += 1
    out[..., k] = g[5.0] - g[10.0]; k += 1
    return out


def tile_features(work, ty, tx, norm):
    """Features of tile (ty, tx) of the working image; `norm` = (offset, scale)."""
    H, W = work.shape
    y0, x0 = ty * TILE, tx * TILE
    y1, x1 = min(H, y0 + TILE), min(W, x0 + TILE)
    # a wide block (aligned to the coarse grid) read once
    B0y, B0x = max(0, y0 - BIG_HALO), max(0, x0 - BIG_HALO)
    B1y, B1x = min(H, y1 + BIG_HALO), min(W, x1 + BIG_HALO)
    raw = np.asarray(work[B0y:B1y, B0x:B1x], dtype=np.float32)
    if hasattr(norm, "apply"):      # regions.LocalNorm: follows the local background and noise
        big = norm.apply(raw, B0y, B0x)
    else:
        big = (raw - norm[0]) / norm[1]
    out = np.empty((y1 - y0, x1 - x0, N_FEATURES), np.float32)
    Y0, X0 = max(0, y0 - HALO), max(0, x0 - HALO)
    Y1, X1 = min(H, y1 + HALO), min(W, x1 + HALO)
    f = compute(big[Y0 - B0y:Y1 - B0y, X0 - B0x:X1 - B0x])
    out[..., :N_FINE] = f[y0 - Y0:y0 - Y0 + (y1 - y0), x0 - X0:x0 - X0 + (x1 - x0)]
    del f
    ph, pw = (-big.shape[0]) % COARSE, (-big.shape[1]) % COARSE
    if ph or pw:
        big = np.pad(big, ((0, ph), (0, pw)), mode="edge")
    small = big.reshape(big.shape[0] // COARSE, COARSE, big.shape[1] // COARSE, COARSE).mean(axis=(1, 3))
    c = compute_coarse(small)
    # sample the coarse planes at the tile's pixel centres (bilinear)
    yy = (np.arange(y0, y1) - B0y + 0.5) / COARSE - 0.5
    xx = (np.arange(x0, x1) - B0x + 0.5) / COARSE - 0.5
    yi = np.clip(np.floor(yy).astype(int), 0, c.shape[0] - 2) if c.shape[0] > 1 else np.zeros(len(yy), int)
    xi = np.clip(np.floor(xx).astype(int), 0, c.shape[1] - 2) if c.shape[1] > 1 else np.zeros(len(xx), int)
    wy = np.clip(yy - yi, 0, 1).astype(np.float32)[:, None, None]
    wx = np.clip(xx - xi, 0, 1).astype(np.float32)[None, :, None]
    yj = np.minimum(yi + 1, c.shape[0] - 1)
    xj = np.minimum(xi + 1, c.shape[1] - 1)
    top = c[yi][:, xi] * (1 - wx) + c[yi][:, xj] * wx
    bot = c[yj][:, xi] * (1 - wx) + c[yj][:, xj] * wx
    out[..., N_FINE:] = top * (1 - wy) + bot * wy
    return out


def brightness_norm(work, mask=None):
    """(offset, scale) so that typical tissue is ~0 and the brightest structures ~1.
    Makes a model usable on a brighter or dimmer staining day."""
    H, W = work.shape
    st = max(1, int(max(H, W) / 1500))
    a = np.asarray(work[::st, ::st], dtype=np.float32)
    if mask is not None:
        m = mask[::st, ::st][:a.shape[0], :a.shape[1]]
        v = a[m]
    else:
        v = a[a > 0]
    if v.size < 1000:
        v = a.ravel()
    lo = float(np.percentile(v, 50))
    hi = float(np.percentile(v, 99.9))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return lo, hi - lo
