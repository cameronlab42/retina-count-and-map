"""From the probability map to cells: threshold, split, measure, filter, outline."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi


def find_objects(prob, raw, um, settings, mask=None, progress=None):
    """Find candidate cells in a uint8 probability map (working resolution).

    prob, raw : 2-D arrays at the working resolution (raw = grey values of the image)
    um        : µm per working pixel
    Returns a list of dicts with centroid (cx, cy), area_um2, diam_um, circ, mean, prob and
    `outline` ((N, 2) x, y polygon), all coordinates in working pixels. No filtering by the
    sliders is done here except a generous size pre-filter, so sliders can be moved afterwards.
    """
    from skimage import measure, segmentation
    thr = int(round(float(settings.get("threshold", 0.5)) * 255))
    field = settings.get("_thr_field")       # regions.Field: a certainty per group, blended at borders
    off = settings.get("_thr_offset", (0, 0))
    if field is not None:
        thr = int(round(min(field.lo, float(settings.get("threshold", 0.5))) * 255))
    dmin, dmax = float(settings["min_diam_um"]), float(settings["max_diam_um"])
    H, W = prob.shape
    out = []
    B = 2048
    elong = bool(settings.get("elongated"))
    trim = float(settings.get("trim_um", 0.0)) / um
    amin = math.pi * (0.4 * dmin / um / 2) ** 2
    amax_um2 = 0.0
    if elong:
        from .model import area_limits
        a0, amax_um2 = area_limits(settings)
        dmax = max(dmax, 3.0 * math.sqrt(amax_um2))
        amin = min(amin, 0.3 * a0 / (um * um))
    ov = int(math.ceil(dmax * 2.0 / um)) + 8
    nby, nbx = math.ceil(H / B), math.ceil(W / B)
    for by in range(nby):
        for bx in range(nbx):
            y0, x0 = by * B, bx * B
            Y0, X0 = max(0, y0 - ov), max(0, x0 - ov)
            Y1, X1 = min(H, y0 + B + ov), min(W, x0 + B + ov)
            p = np.asarray(prob[Y0:Y1, X0:X1])
            if p.max() < thr:
                continue
            ps = ndi.gaussian_filter(p.astype(np.float32), 1.0)
            if field is not None:
                bw = ps >= field.block(Y0 + off[0], Y1 + off[0], X0 + off[1], X1 + off[1]) * 255.0
            else:
                bw = ps >= thr
            if mask is not None:
                bw &= mask[Y0:Y1, X0:X1]
            # round cells: always smooth away bumps smaller than ~1/5 of the smallest cell (a small
            # bright spot stuck to a nucleus, a stub of dendrite) so they do not spoil the roundness
            r_auto = 0.2 * dmin / um if (not elong and settings.get("smooth", True)) else 0.0
            if max(trim, r_auto) >= 0.8:
                r = int(round(max(trim, r_auto)))
                yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
                bw = ndi.binary_opening(bw, structure=(yy * yy + xx * xx) <= r * r)
            bw = ndi.binary_fill_holes(bw)
            if not bw.any():
                continue
            if not elong and settings.get("local_sheets", True):
                bw = _cut_sheets(bw, ps, um, dmin, dmax)
            rawb = np.asarray(raw[Y0:Y1, X0:X1])
            if settings.get("split_touching", True) and not elong:
                lab, first_split = split_touching(bw, rawb, um, dmin, settings)
            else:
                lab, _ = ndi.label(bw)
                first_split = None
            # long shapes: each connected object is one cell unless the user asks to cut the large ones
            cut = elong and bool(settings.get("cut_long", False))
            rs = ndi.gaussian_filter(rawb.astype(np.float32), 1.0) if cut else None
            for rp in measure.regionprops(lab, intensity_image=rawb):
                cy, cx = rp.centroid
                gy, gx = cy + Y0, cx + X0
                # keep each object once: only if its centre lies in this block's core
                if not (y0 <= gy < y0 + B and x0 <= gx < x0 + B):
                    continue
                if rp.area < amin:
                    continue
                pieces = [(rp, 0, 0)]
                if cut and rp.area * um * um > amax_um2:
                    pieces = _split_long(rp, rs, rawb, um, settings) or pieces
                for q, oa, ob in pieces:
                    if q.area < amin:
                        continue
                    o = _measure(q, oa + Y0, ob + X0, ps, oa, ob, um)
                    if o is None:
                        continue
                    if first_split is not None and rp.label >= first_split:
                        # split from a clump: the straight cut edge should not count against roundness,
                        # so a convex piece (a cut circle) counts as round
                        o["circ"] = max(o["circ"], min(1.0, float(q.solidity) ** 1.5))
                        o["split"] = True
                    out.append(o)
        if progress:
            progress("Finding cells...", (by + 1) / nby)
    return out


def _cut_sheets(bw, ps, um, dmin, dmax):
    """At a low certainty, neighbouring cells and the dim gaps between them join into large sheets,
    which no watershed can cut sensibly (it cuts along straight lines through the gaps). Inside any
    object much larger than the largest cell, keep only what is brighter in probability than its
    surroundings (a local threshold over about one cell), which drops the gaps and keeps dim cells."""
    from skimage import measure
    lab, n = ndi.label(bw)
    if n == 0:
        return bw
    amax = 1.5 * math.pi * (0.5 * dmax / um) ** 2
    sizes = np.bincount(lab.ravel())
    big = np.flatnonzero(sizes > amax)
    big = big[big > 0]
    if not len(big):
        return bw
    sig = max(1.5, 0.35 * 0.5 * (dmin + dmax) / um)
    out = bw.copy()
    for rp in measure.regionprops(lab):
        if rp.label not in set(big.tolist()):
            continue
        a0, b0, a1, b1 = rp.bbox
        m = int(math.ceil(3 * sig))
        A0, B0 = max(0, a0 - m), max(0, b0 - m)
        A1, B1 = min(bw.shape[0], a1 + m), min(bw.shape[1], b1 + m)
        sub = ps[A0:A1, B0:B1]
        inside = lab[A0:A1, B0:B1] == rp.label
        loc = ndi.gaussian_filter(np.where(inside, sub, 0.0), sig)
        wgt = ndi.gaussian_filter(inside.astype(np.float32), sig)
        locm = loc / np.maximum(wgt, 1e-3)
        keep = ndi.binary_opening(inside & (sub >= locm))
        keep |= ndi.binary_dilation(keep) & inside & (sub >= 0.8 * locm)   # give back the cell rims
        keep = ndi.binary_fill_holes(keep)
        o = out[A0:A1, B0:B1]
        o[inside] = keep[inside]
    return out


def split_touching(bw, rawb, um, dmin, settings):
    """Split touching round cells, like ImageJ's Watershed but helped by the brightness.

    Seeds are the peaks of the distance to the edge (ultimate eroded points, as in ImageJ) mixed with
    the smoothed brightness, so three overlapping round nuclei give three seeds even when the necks
    between them are wide. A seed must stand out by a small height and be at least ~0.4 of the
    smallest cell diameter from the next one. A split is kept only when it is needed: when the whole
    object is too big, not round enough or clearly not convex, and every piece is still cell-sized.
    """
    from skimage import measure, morphology, segmentation
    rmin = 0.5 * dmin / um                                  # smallest cell radius in px
    dist = ndi.distance_transform_edt(bw)
    ds = ndi.gaussian_filter(dist, max(0.7, 0.08 * dmin / um))
    rs = ndi.gaussian_filter(rawb.astype(np.float32), max(1.0, 0.15 * dmin / um))
    v = rs[bw]
    if v.size:
        lo, hi = np.percentile(v, 5), np.percentile(v, 99)
        rn = np.clip((rs - lo) / max(hi - lo, 1e-6), 0, 1)
    else:
        rn = np.zeros_like(rs)
    elev = ds * (0.55 + 0.45 * rn)                          # distance, raised where the cell is brighter
    # seeds: local maxima of the elevation within ~half the smallest diameter (seeds that end up too
    # close or pieces that are too small are merged back below)
    foot = int(max(3, round(float(settings.get("seed_frac", 0.35)) * dmin / um)))
    pk = (ndi.maximum_filter(elev, size=foot) == elev) & bw & (dist >= 0.3 * rmin)
    pk = ndi.binary_dilation(pk, iterations=1) & bw
    markers, nm = ndi.label(pk, structure=np.ones((3, 3)))
    lab = segmentation.watershed(-elev, markers, mask=bw)
    rest, nr = ndi.label(bw & (lab == 0))
    lab = lab + np.where(rest > 0, rest + nm, 0)
    # keep a split only where it helps
    whole, nw = ndi.label(bw)
    if nw == 0:
        return whole, None
    amin_px = math.pi * (0.8 * rmin) ** 2
    dmax_px = float(settings["max_diam_um"]) / um
    cmin = float(settings.get("min_circ", 0.0))
    out = whole.copy()
    nxt = nw + 1
    for rp in measure.regionprops(whole):
        a0, b0, a1, b1 = rp.bbox
        sub = lab[a0:a1, b0:b1][rp.image]
        ids, cnt = np.unique(sub, return_counts=True)
        if len(ids) < 2:
            continue
        per = measure.perimeter_crofton(np.pad(rp.image, 1), 4)
        circ = 4 * math.pi * rp.area / (per * per) if per > 0 else 0
        d = 2 * math.sqrt(rp.area / math.pi)
        aspect = rp.axis_major_length / max(rp.axis_minor_length, 1.0)
        needed = (d > dmax_px or circ < max(cmin, 0.0) or rp.solidity < 0.9
                  or aspect > float(settings.get("split_aspect", 1.35)))
        if not needed:
            continue
        big = ids[cnt >= amin_px]
        if len(big) < 2:
            continue
        # small pieces join the neighbouring big piece they touch most
        block = lab[a0:a1, b0:b1].copy()
        m = rp.image
        small = [i for i in ids if i not in set(big)]
        for i in small:
            sm = (block == i) & m
            ring = ndi.binary_dilation(sm) & m & ~sm
            nb = block[ring]
            nb = nb[np.isin(nb, big)]
            block[sm] = np.bincount(nb).argmax() if nb.size else big[0]
        for i in big:
            out[a0:a1, b0:b1][(block == i) & m] = nxt
            nxt += 1
    return out, nw + 1


def _length_px(rp):
    """Longest extent (Feret diameter) in pixels."""
    try:
        return max(1.0, float(rp.feret_diameter_max))
    except Exception:
        return max(1.0, float(rp.axis_major_length))


def _measure(rp, Yo, Xo, ps, oa, ob, um):
    """A region (bbox relative to an offset) -> candidate dict in working pixels."""
    from skimage import measure
    a0, b0, a1, b1 = rp.bbox
    m = np.pad(rp.image, 1)
    per = measure.perimeter_crofton(m, 4)
    circ = min(1.0, 4 * math.pi * rp.area / (per * per)) if per > 0 else 0.0
    cs = measure.find_contours(m.astype(np.float32), 0.5)
    if not cs:
        return None
    c = max(cs, key=len)
    poly = np.column_stack([c[:, 1] - 1 + b0 + Xo + 0.5, c[:, 0] - 1 + a0 + Yo + 0.5])
    if len(poly) > 60:
        poly = poly[np.linspace(0, len(poly) - 1, 60).astype(int)]
    pm = float(ps[oa + a0:oa + a1, ob + b0:ob + b1][rp.image].mean()) / 255.0
    cy, cx = rp.centroid
    return dict(cx=cx + Xo + 0.5, cy=cy + Yo + 0.5, area_um2=rp.area * um * um,
                diam_um=2 * math.sqrt(rp.area / math.pi) * um, circ=circ,
                mean=float(rp.intensity_mean), prob=pm, outline=poly,
                major_um=_length_px(rp) * um,                         # length (Feret)
                minor_um=max(float(rp.axis_minor_length), 1.0) * um)  # width (ellipse minor, as ImageJ)


def _split_long(rp, rs, rawb, um, settings):
    """Cut an object that is longer (or wider) than the maximum: first at narrow waists (distance
    transform, like Split touching cells), else at separate bright peaks.
    Returns [(region, row offset, col offset), ...] or None if it cannot be split."""
    from skimage import measure, morphology, segmentation
    a0, b0, a1, b1 = rp.bbox
    sub = np.pad(rp.image, 1)
    rb = np.pad(rawb[a0:a1, b0:b1], 1)
    from .model import area_limits
    wmin = max(0.3, 2.0 * math.sqrt(area_limits(settings)[0] / math.pi))
    dist = ndi.distance_transform_edt(sub)
    ds = ndi.gaussian_filter(dist, 0.7)
    h = max(0.5, 0.25 * wmin / um)
    pk = morphology.h_maxima(ds, h) & sub
    markers, n = ndi.label(ndi.binary_dilation(pk, iterations=1) & sub)
    if n >= 2:
        lab = segmentation.watershed(-ds, markers, mask=sub)
    else:
        v = np.pad(rs[a0:a1, b0:b1], 1)
        vals = v[sub]
        if vals.size < 4:
            return None
        hh = max(1e-3, 0.15 * float(vals.max() - np.percentile(vals, 10)))
        vm = np.where(sub, v, vals.min())
        pk = morphology.h_maxima(vm, hh) & sub
        r = max(1, int(round(0.5 * wmin / um)))
        markers, n = ndi.label(ndi.binary_dilation(pk, iterations=r) & sub)
        if n < 2:
            return None
        lab = segmentation.watershed(-vm, markers, mask=sub)
    return [(q, a0 - 1, b0 - 1) for q in measure.regionprops(lab, intensity_image=rb)]


def passes(o, settings):
    if o["mean"] < settings.get("min_brightness", 0.0):
        return False
    if settings.get("elongated"):
        # larger than the largest area but less than twice it: kept, marked as a possible clump
        from .model import area_limits
        a0, a1 = area_limits(settings)
        return a0 <= o["area_um2"] <= 2 * a1
    return (settings["min_diam_um"] <= o["diam_um"] <= settings["max_diam_um"]
            and o["circ"] >= settings.get("min_circ", 0.0))


def is_clump(o, settings):
    """Long-shape mode: larger than the largest area of a single cell."""
    if not settings.get("elongated"):
        return False
    from .model import area_limits
    return o["area_um2"] > area_limits(settings)[1]


def apply_filters(objs, settings):
    return [o for o in objs if passes(o, settings)]


def circle_outline(cx, cy, r, n=24):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
