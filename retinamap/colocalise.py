"""Co-localisation of two cell groups counted independently.

Two markers in the same cell give two ROIs that are close but not on exactly the same spot. Cells are
paired one-to-one: every A-B pair closer than the tolerance is a candidate, and candidates are taken
shortest first, so a cell is never used twice (dense areas cannot double count). The work is done on
the flat wholemount (where the ROIs were drawn), in micrometres when the folder has a scale.

Chance level: the whole B pattern is moved by a random shift (30-100 um by default, much more than the
tolerance but small compared with density changes across the retina), B cells that leave the outline
are dropped, and the matching is repeated many times. The mean number of matches is what the
tolerance would give by coincidence at this cell density.
"""
import csv
import math

import numpy as np
from scipy.spatial import cKDTree
from matplotlib.path import Path


def _inside(g):
    return np.isfinite(np.asarray(g["phi"], float))


def match(a, b, tol):
    """One-to-one pairing of points a (n,2) and b (m,2) closer than tol. Returns (ia, ib, dist)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    sdm = cKDTree(a).sparse_distance_matrix(cKDTree(b), tol, output_type="ndarray")
    if len(sdm) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    sdm = sdm[np.argsort(sdm["v"], kind="stable")]
    used_a = np.zeros(len(a), bool)
    used_b = np.zeros(len(b), bool)
    ia, ib, dd = [], [], []
    for i, j, v in zip(sdm["i"], sdm["j"], sdm["v"]):
        if not used_a[i] and not used_b[j]:
            used_a[i] = used_b[j] = True
            ia.append(i)
            ib.append(j)
            dd.append(v)
    return np.array(ia, int), np.array(ib, int), np.array(dd)


def nearest(a, b):
    """Distance from every a point to its nearest b point."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0)
    return cKDTree(b).query(a)[0]


def colocalise(rec, ga, gb, tol_um=6.0, correct_shift=False, n_chance=200, shift_um=(30.0, 100.0),
               seed=0, hist_max=None):
    """Pair group ga with group gb on the flat wholemount of reconstruction rec.

    Returns a dict with the pairs, counts, chance level and histogram data."""
    k = rec.scale or 1.0                              # um per pixel (1 = pixels when there is no scale)
    unit = "µm" if rec.scale else "px"
    ma, mb = _inside(ga), _inside(gb)
    ia_all, ib_all = np.flatnonzero(ma), np.flatnonzero(mb)
    A = np.asarray(ga["flat"], float)[ma] * k
    B0 = np.asarray(gb["flat"], float)[mb] * k
    shift = np.zeros(2)
    B = B0
    ia, ib, dd = match(A, B, tol_um)
    if correct_shift and len(ia) >= 5:
        for _ in range(3):                            # constant offset between the two ROI sets
            shift = shift + np.median(A[ia] - B[ib], axis=0)
            B = B0 + shift
            ia, ib, dd = match(A, B, tol_um)
    outline = Path(np.asarray(rec.outline_in, float) * k)
    rng = np.random.default_rng(seed)
    hmax = hist_max or max(4 * tol_um, 30.0)
    edges = np.arange(0, hmax + 1e-9, max(hmax / 40.0, 0.25))
    chance_n, chance_hist = [], np.zeros(len(edges) - 1)
    lo, hi = shift_um
    for _ in range(int(n_chance)):
        th = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(lo, hi)
        Bs = B + r * np.array([math.cos(th), math.sin(th)])
        Bs = Bs[outline.contains_points(Bs)]
        chance_n.append(len(match(A, Bs, tol_um)[0]))
        chance_hist += np.histogram(nearest(A, Bs), edges)[0]
    chance_n = np.array(chance_n, float)
    chance_hist = chance_hist / max(len(chance_n), 1)
    nn = nearest(A, B)
    obs_hist = np.histogram(nn, edges)[0]
    # suggested tolerance: where the observed nearest-neighbour count first falls to the chance level
    # after the close-pair peak
    suggest = None
    pk = int(np.argmax(obs_hist)) if obs_hist.sum() else 0
    if obs_hist.sum() and obs_hist[pk] >= 5 and pk < len(obs_hist) // 3 and obs_hist[pk] > 3 * chance_hist[pk]:
        for i in range(pk, len(obs_hist)):
            if obs_hist[i] <= chance_hist[i]:
                suggest = float(edges[i])
                break
    n_pair = len(ia)
    pval = ((1 + int((chance_n >= n_pair).sum())) / (1.0 + len(chance_n))) if len(chance_n) else float("nan")
    cm = float(chance_n.mean()) if len(chance_n) else float("nan")
    cs = float(chance_n.std()) if len(chance_n) else float("nan")
    return dict(nameA=ga["name"], nameB=gb["name"], unit=unit, tol=tol_um, scale=k,
                A=A, B=B, idxA=ia_all, idxB=ib_all, ia=ia, ib=ib, dist=dd, shift=shift,
                nA=len(A), nB=len(B), n_pair=n_pair,
                chance_mean=cm, chance_sd=cs, pval=pval, n_chance=len(chance_n),
                edges=edges, obs_hist=obs_hist, chance_hist=chance_hist, nn=nn, suggest=suggest)


def summary_lines(r):
    a, b, n = r["nA"], r["nB"], r["n_pair"]
    pa = 100.0 * n / a if a else float("nan")
    pb = 100.0 * n / b if b else float("nan")
    L = ["%s + %s: %d cells (tolerance %.3g %s)" % (r["nameA"], r["nameB"], n, r["tol"], r["unit"]),
         "%s only: %d   %s only: %d" % (r["nameA"], a - n, r["nameB"], b - n),
         "%.1f%% of %s are %s+" % (pa, r["nameA"], r["nameB"]),
         "%.1f%% of %s are %s+" % (pb, r["nameB"], r["nameA"])]
    if len(r["dist"]):
        L.append("Pair distance: median %.2f %s, 95th percentile %.2f %s"
                 % (np.median(r["dist"]), r["unit"], np.percentile(r["dist"], 95), r["unit"]))
    if r["n_chance"]:
        fm = 100.0 * r["chance_mean"] / n if n else float("nan")
        L.append("Chance pairs (shifted %s, %d repeats): %.1f ± %.1f  (≈%.1f%% of the pairs)"
                 % (r["nameB"], r["n_chance"], r["chance_mean"], r["chance_sd"], fm))
        z = (n - r["chance_mean"]) / r["chance_sd"] if r["chance_sd"] > 0 else float("inf")
        L.append("Observed vs chance: %.1f SD above the chance mean; p %s (fraction of %d shifted repeats with "
                 "at least as many pairs)" % (z, ("< %.3g" % (1.0 / (1 + r["n_chance"]))) if r["pval"] <= 1.0 / (1 + r["n_chance"])
                                              else ("= %.3g" % r["pval"]), r["n_chance"]))
        if n:
            L.append("Corrected A+B count (observed - chance mean): %.0f" % max(n - r["chance_mean"], 0))
        L.append("Verdict: %s" % verdict(r))
    if np.any(r["shift"]):
        L.append("Shift applied to %s: %.2f, %.2f %s" % (r["nameB"], r["shift"][0], r["shift"][1], r["unit"]))
    if r["suggest"] is not None:
        L.append("Suggested tolerance (observed falls to chance): ≈%.3g %s" % (r["suggest"], r["unit"]))
    return L


def verdict(r):
    """Rule of thumb: real if > 3 SD above chance and false matches < 5% (acceptable to 10%)."""
    n = r["n_pair"]
    if not n or not r["n_chance"]:
        return "no pairs" if not n else "no chance estimate"
    sd = r["chance_sd"]
    z = (n - r["chance_mean"]) / sd if sd > 0 else float("inf")
    fm = 100.0 * r["chance_mean"] / n
    if z < 2:
        return "not distinguishable from chance"
    if z < 3:
        return "borderline (2-3 SD above chance)"
    if fm < 5:
        return "real co-localisation, false matches %.1f%% (< 5%%, fine)" % fm
    if fm <= 10:
        return "real, but %.1f%% false matches (5-10%%): report it or the corrected count" % fm
    return "real, but %.1f%% false matches (> 10%%): lower the tolerance" % fm


def write_roi_zip(r, path, offset, diameter_um=12.0, colours=("#0000ff", "#ff0000"), px_mult=1.0):
    """ImageJ ROI zip of the paired cells: one oval per A cell and one per B cell, named
    NNN_<group>, so each pair sits side by side in the ROI Manager. Coordinates are the folder's image
    pixels times px_mult (use it if the folder picture is a downscaled copy of the original). The flat
    coordinates have Y pointing up (Retistruct convention), so Y is turned back with the image height
    (offset): the ROIs then sit on the original, unflipped picture."""
    import roifile
    from roifile import ImagejRoi, ROI_TYPE

    def col(h):
        h = h.lstrip("#")
        if len(h) != 6:
            h = "00ff00"
        return bytes([255, int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)])
    k = r["scale"]
    A, B = r["A"] / k, (r["B"] - r["shift"]) / k
    A = np.c_[A[:, 0], offset - A[:, 1]] * px_mult
    B = np.c_[B[:, 0], offset - B[:, 1]] * px_mult
    rad = max(diameter_um / k * px_mult / 2.0, 2.0)
    rois = []
    for n, (i, j) in enumerate(zip(r["ia"], r["ib"]), 1):
        for P, nm, c in ((A[i], r["nameA"], colours[0]), (B[j], r["nameB"], colours[1])):
            x, y = float(P[0]), float(P[1])
            rois.append(ImagejRoi(roitype=ROI_TYPE.OVAL, left=int(round(x - rad)), top=int(round(y - rad)),
                                  right=int(round(x + rad)), bottom=int(round(y + rad)),
                                  name="%03d_%s" % (n, nm), stroke_color=col(c), stroke_width=1))
    if not rois:
        raise ValueError("There are no pairs to export.")
    roifile.roiwrite(path, rois, mode="w")
    return len(rois)


def pair_group(r, ga, name=None, colour="#00c853"):
    """A new cell group made of the co-localised A cells (their positions on the reconstruction)."""
    return _subset(ga, r["idxA"][r["ia"]], name or "%s+ %s+" % (r["nameA"], r["nameB"]), colour)


def only_group(r, g, which, name=None, colour=None):
    """Cells of A that have no B partner (which="A", i.e. A+ B-) or of B that have no A partner
    (which="B", i.e. B+ A-)."""
    if which == "A":
        keep = np.ones(r["nA"], bool)
        keep[r["ia"]] = False
        idx, nm, other = r["idxA"][keep], r["nameA"], r["nameB"]
    else:
        keep = np.ones(r["nB"], bool)
        keep[r["ib"]] = False
        idx, nm, other = r["idxB"][keep], r["nameB"], r["nameA"]
    return _subset(g, idx, name or "%s+ %s-" % (nm, other), colour or g.get("colour", "#888888"))


def _subset(g, sel, name, colour):
    sel = np.asarray(sel, int)
    out = dict(name=name, colour=colour, flat=np.asarray(g["flat"])[sel].copy(),
               phi=np.asarray(g["phi"])[sel].copy(), lam=np.asarray(g["lam"])[sel].copy(), derived=True)
    if "tri" in g:
        out["tri"] = np.asarray(g["tri"])[sel].copy()
    return out


def write_csv(r, path, offset):
    """Every cell of both groups with its status; pairs on one row. Y is in ImageJ convention (down)."""
    k = r["scale"]
    A, B = r["A"] / k, (r["B"] - r["shift"]) / k   # back to pixels, without the shift
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["status", "A_group", "A_index", "A_X_px", "A_Y_px_imagej",
                    "B_group", "B_index", "B_X_px", "B_Y_px_imagej", "distance_" + r["unit"]])
        pa, pb = set(r["ia"].tolist()), set(r["ib"].tolist())
        for i, j, d in zip(r["ia"], r["ib"], r["dist"]):
            w.writerow(["A+B", r["nameA"], int(r["idxA"][i]) + 1, "%.2f" % A[i, 0], "%.2f" % (offset - A[i, 1]),
                        r["nameB"], int(r["idxB"][j]) + 1, "%.2f" % B[j, 0], "%.2f" % (offset - B[j, 1]),
                        "%.3f" % d])
        for i in range(len(A)):
            if i not in pa:
                w.writerow(["A only", r["nameA"], int(r["idxA"][i]) + 1, "%.2f" % A[i, 0],
                            "%.2f" % (offset - A[i, 1]), "", "", "", "", ""])
        for j in range(len(B)):
            if j not in pb:
                w.writerow(["B only", "", "", "", "", r["nameB"], int(r["idxB"][j]) + 1, "%.2f" % B[j, 0],
                            "%.2f" % (offset - B[j, 1]), ""])
        w.writerow([])
        for line in summary_lines(r):
            w.writerow(["# " + line])


def draw(fig, r, rec, title=None, colours=("#1f77b4", "#d62728", "#00c853"), size=6):
    """Left: nearest-neighbour distance histogram with chance level. Right: map of the pairs."""
    fig.clf()
    ax1 = fig.add_axes([0.08, 0.58, 0.88, 0.34])
    e = r["edges"]
    c = 0.5 * (e[:-1] + e[1:])
    w = e[1] - e[0]
    ax1.bar(c, r["obs_hist"], width=w * 0.95, color="#888", label="observed (nearest %s)" % r["nameB"])
    ax1.step(c, r["chance_hist"], where="mid", color="#d62728", lw=1.6, label="chance (shifted %s)" % r["nameB"])
    ax1.axvline(r["tol"], color="#00a040", lw=1.6, ls="--", label="tolerance %.3g %s" % (r["tol"], r["unit"]))
    ax1.set_xlim(0, e[-1])
    ax1.set_xlabel("Distance from each %s cell to the nearest %s cell (%s)" % (r["nameA"], r["nameB"], r["unit"]))
    ax1.set_ylabel("cells")
    ax1.legend(fontsize=8, frameon=False)
    ax1.set_title(title or "Co-localisation", fontsize=12)
    ax2 = fig.add_axes([0.03, 0.02, 0.94, 0.48])
    ax2.set_aspect("equal")
    ax2.axis("off")
    k = r["scale"]
    off = rec.offset

    def img(P):                                    # flat (Y up) -> picture orientation (Y down), um
        P = np.asarray(P, float)
        return np.c_[P[:, 0], off * k - P[:, 1]]
    ol = img(np.asarray(rec.outline_in, float) * k)
    ax2.plot(np.r_[ol[:, 0], ol[0, 0]], np.r_[ol[:, 1], ol[0, 1]], color="#444", lw=0.8)
    mA = np.ones(r["nA"], bool)
    mA[r["ia"]] = False
    mB = np.ones(r["nB"], bool)
    mB[r["ib"]] = False
    A, B = img(r["A"]), img(r["B"])
    ax2.scatter(A[mA, 0], A[mA, 1], s=size, c=colours[0], lw=0, label="%s only (%d)" % (r["nameA"], mA.sum()))
    ax2.scatter(B[mB, 0], B[mB, 1], s=size, c=colours[1], lw=0, label="%s only (%d)" % (r["nameB"], mB.sum()))
    ax2.invert_yaxis()
    ax2.scatter(A[r["ia"], 0], A[r["ia"], 1], s=size * 1.6, c=colours[2], lw=0,
                label="%s+%s (%d)" % (r["nameA"], r["nameB"], len(r["ia"])))
    ax2.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), markerscale=2)
