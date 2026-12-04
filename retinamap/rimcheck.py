"""
Rim check: estimate how much peripheral retina is missing from a flat-mount.

A reconstruction alone cannot tell a small complete eye from a larger eye whose periphery was cut
away, because the radius R is fitted from the tissue area and the rim angle you give it:
    A = 2 pi R^2 (1 + sin phi0)          (area of a spherical cap reaching phi0 latitude)
Given an independent eye size (a complete-retina area, or the retina's radius), the tissue area
tells how far the remaining tissue reaches:
    phi_eff = asin(A_tissue / (2 pi R^2) - 1),  rim angle from the pole = 90 + phi_eff
and the missing band is (rim_full - rim_est) * R, averaged round the circumference.

Where the periphery is missing is found from the optic disc: for each stretch of the outline that
is the retinal margin (not a cut edge), the distance from the optic disc through the tissue is
compared with the expected disc-to-margin distance R * rim_full (in radians) and with the other
stretches. Flat-mount distances are close to true distances on the eye.

Published default: complete adult mouse retinal area 16.17 +/- 2.53 mm^2 (mean +/- SD, n = 15;
C57BL/6J background, 13-61 weeks; Shang et al. 2024, Invest Ophthalmol Vis Sci, "Characterization
of the retinal circulation of the mouse"). Eye size varies between animals, so a value measured on
the same eye is better.
"""
from __future__ import annotations

import math

import numpy as np

from . import density as D

PUBLISHED_AREA_MM2 = 16.17
PUBLISHED_AREA_SD = 2.53
PUBLISHED_REF = ("Shang et al. 2024, IOVS (complete adult mouse retina 16.17 ± 2.53 mm², n = 15, "
                 "C57BL/6J background)")
DEFAULT_RIM_FULL = 111.5   # adult mouse, degrees from the optic pole (the app's default)


def radius_from_area(area_mm2, rim_deg):
    """Radius (mm) of a sphere whose cap reaching rim_deg from the pole has this area."""
    return math.sqrt(area_mm2 / (2 * math.pi * (1 + math.sin(math.radians(rim_deg - 90)))))


def area_from_radius(R_mm, rim_deg):
    return 2 * math.pi * R_mm ** 2 * (1 + math.sin(math.radians(rim_deg - 90)))


def rim_from_area(area_mm2, R_mm):
    """Rim angle (deg from the pole) reached by tissue of this area on a sphere of radius R."""
    s = area_mm2 / (2 * math.pi * R_mm ** 2) - 1
    return 90 + math.degrees(math.asin(max(-1.0, min(1.0, s)))), s > 1


def tissue_area_mm2(rec):
    O, _ = D.flat_outline_um(rec)
    x, y = O[:, 0], O[:, 1]
    return abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 1e6


def _mesh_distances(rec, src_um):
    """Distance (µm) through the tissue from src to every flat mesh vertex: straight where the line stays
    inside the outline, otherwise along mesh edges (Dijkstra)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from matplotlib.path import Path
    sc = rec.scale or 1.0
    P = rec.mesh_P * sc
    T = rec.mesh_T
    n = len(P)
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    w = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    # source node n, joined to the vertices of the triangle containing it (or the nearest vertices)
    import matplotlib.tri as mtri
    tf = mtri.Triangulation(P[:, 0], P[:, 1], T).get_trifinder()
    t = int(tf(src_um[0], src_um[1]))
    near = T[t] if t >= 0 else np.argsort(np.linalg.norm(P - src_um, axis=1))[:3]
    ws = np.linalg.norm(P[near] - src_um, axis=1)
    rows = np.r_[e[:, 0], e[:, 1], np.full(len(near), n), near]
    cols = np.r_[e[:, 1], e[:, 0], near, np.full(len(near), n)]
    G = coo_matrix((np.r_[w, w, ws, ws], (rows, cols)), shape=(n + 1, n + 1)).tocsr()
    dist = dijkstra(G, indices=n)[:n]
    O, _ = D.flat_outline_um(rec)
    pth = Path(O)
    straight = np.linalg.norm(P - src_um, axis=1)
    f = np.linspace(0.02, 0.98, 40)
    for i in np.where(straight < dist)[0]:
        seg = src_um + np.outer(f, P[i] - src_um)
        if pth.contains_points(seg, radius=1e-6).all() or pth.contains_points(seg, radius=-1e-6).all():
            dist[i] = straight[i]
    return dist


def _direction_name(lam, side):
    """Name of a retinal direction from its longitude (dorsal = 90 deg; nasal at 0 (right eye) or 180)."""
    nas = math.pi if str(side).lower().startswith("l") else 0.0
    sg = -1.0 if nas else 1.0  # left eye: nasal at 180, so angles run the other way round from nasal to dorsal
    a = math.degrees(math.atan2(sg * math.sin(lam - nas), math.cos(lam - nas))) % 360  # 0 nasal, 90 dorsal
    names = ["nasal", "dorso-nasal", "dorsal", "dorso-temporal", "temporal", "ventro-temporal", "ventral",
             "ventro-nasal"]
    return names[int(((a + 22.5) % 360) // 45)]


def rim_check(rec, od_flat=None, source="published", area_mm2=None, radius_mm=None, rim_full=DEFAULT_RIM_FULL,
              radius_range=None, note=None):
    """Estimate the rim angle the tissue reaches and how much periphery is missing.

    source: "published" (complete-retina area 16.17 mm²), "area" (your complete-retina area, area_mm2) or
    "radius" (your retina's radius in mm, radius_mm) or "measured" (caliper radius x lab factor, passed as
    radius_mm, with radius_range from the factor's SD and note describing it). od_flat: optic disc points in the reconstruction's
    flat frame (pixels) for the petal-by-petal check. Returns a dict."""
    if not rec.scale:
        raise ValueError("The folder needs a scale (µm per pixel) for the rim check.")
    A = tissue_area_mm2(rec)
    if source in ("radius", "measured"):
        R = float(radius_mm)
        A_full = area_from_radius(R, rim_full)
        Rs = tuple(radius_range) if radius_range else (R, R)
    else:
        A_full = float(area_mm2) if source == "area" else PUBLISHED_AREA_MM2
        R = radius_from_area(A_full, rim_full)
        if source == "published":
            Rs = (radius_from_area(A_full - PUBLISHED_AREA_SD, rim_full),
                  radius_from_area(A_full + PUBLISHED_AREA_SD, rim_full))
        else:
            Rs = (R, R)
    rim_est, over = rim_from_area(A, R)
    rng = sorted(rim_from_area(A, r)[0] for r in Rs)
    missing_deg = rim_full - rim_est
    res = dict(area_tissue=A, area_full=A_full, R_mm=R, rim_full=rim_full, rim_est=rim_est, rim_range=rng,
               larger_than_expected=over, missing_deg=missing_deg, missing_um=missing_deg * math.pi / 180 * R * 1000,
               fraction=A / A_full, source=source, petals=[], expected_od_um=None, note=note)
    # petal-by-petal distances from the optic disc
    if od_flat is not None and len(od_flat):
        sc = rec.scale
        src = np.mean(np.asarray(od_flat, float).reshape(-1, 2), axis=0) * sc
        dist = _mesh_distances(rec, src)
        O, cut = D.flat_outline_um(rec)
        # nearest mesh vertex for each outline point
        Pm = rec.mesh_P * sc
        from scipy.spatial import cKDTree
        d_out = dist[cKDTree(Pm).query(O)[1]]
        nb = len(O)
        rim_pt = np.zeros(nb, bool)
        rim_pt[~cut] = True
        rim_pt[(np.where(~cut)[0] + 1) % nb] = True
        # runs of margin points, split where cut segments intervene
        runs, cur = [], []
        start = int(np.argmax(cut)) if cut.any() else 0
        for k in range(nb):
            i = (start + k) % nb
            if not cut[i]:
                cur.append(i)
                cur.append((i + 1) % nb)
            elif cur:
                runs.append(sorted(set(cur), key=lambda j: (j - start) % nb))
                cur = []
        if cur:
            runs.append(sorted(set(cur), key=lambda j: (j - start) % nb))
        expected = R * 1000 * math.radians(rim_full)
        res["expected_od_um"] = expected
        from .visual import flat_to_sphere
        meds = []
        for r in runs:
            pts = O[r]
            seglen = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
            if seglen < 150:  # ignore tiny scraps of margin between cuts
                continue
            dd = d_out[r]
            mid = pts[len(pts) // 2] / sc
            ph, la = flat_to_sphere(rec, mid[None, :])
            if not np.isfinite(la[0]):
                ph, la = flat_to_sphere(rec, (np.mean(pts, axis=0) / sc)[None, :])
            name = _direction_name(la[0], rec.side) if np.isfinite(la[0]) else "?"
            med = float(np.median(dd))
            meds.append(med)
            res["petals"].append(dict(direction=name, length_um=float(seglen), median_um=med, min_um=float(dd.min()),
                                      max_um=float(dd.max()), pct_expected=100 * med / expected, idx=r))
        if meds:
            for k, p in enumerate(res["petals"]):
                others = [m for j, m in enumerate(meds) if j != k] or meds
                p["pct_of_others"] = 100 * p["median_um"] / float(np.median(others))
                p["short"] = p["pct_expected"] < 85 and p["pct_of_others"] < 90
    return res


def report_text(res):
    L = []
    src = {"published": "published average (%s)" % PUBLISHED_REF,
           "area": "your complete-retina area", "radius": "your retina radius",
           "measured": res.get("note") or "your measured eye"}[res["source"]]
    L.append("Eye size from %s: complete retina %.2f mm², radius %.2f mm (rim %.4g° from the pole)."
             % (src, res["area_full"], res["R_mm"], res["rim_full"]))
    L.append("Tissue area %.2f mm² = %.0f%% of a complete retina." % (res["area_tissue"], 100 * res["fraction"]))
    if res["fraction"] < 0.75 and not res["larger_than_expected"]:
        if res["source"] == "published":
            L.append("CAUTION: that is much smaller than expected. Unless a lot of periphery is clearly missing, this "
                     "eye is probably just smaller than the eye size used (the published value is for adults, 13-61 "
                     "weeks). For young animals or other strains, enter a size measured on this eye.")
        else:
            L.append("CAUTION: that is much smaller than expected. Unless a lot of periphery is clearly missing, check "
                     "the eye size, the scale (µm per pixel) and, for a measured eye, that the lab factor comes from "
                     "eyes of the same age and strain.")
    if res["rim_est"] < 60 and not res["larger_than_expected"]:
        L.append("The estimate is below 60° from the pole, which the reconstruction cannot use.")
    if res["larger_than_expected"]:
        L.append("The tissue is larger than the expected complete retina: the eye is bigger than this eye size, "
                 "or the scale is wrong. Nothing appears to be missing.")
    else:
        r0, r1 = res["rim_range"]
        rng = (" (%.1f to %.1f° given the spread of published eye sizes)" % (r0, r1)
               if res["source"] == "published" else
               (" (%.1f to %.1f° given the spread of the lab factor)" % (r0, r1)
                if res["source"] == "measured" and r1 - r0 > 0.05 else ""))
        L.append("Estimated rim angle reached by the tissue: %.1f°%s." % (res["rim_est"], rng))
        if res["missing_deg"] > 0:
            L.append("Missing peripheral band: about %.1f° = %.0f µm on average round the edge."
                     % (res["missing_deg"], res["missing_um"]))
        else:
            L.append("No peripheral tissue appears to be missing.")
    if res["petals"]:
        L.append("")
        L.append("Distance from the optic disc to the retinal margin (expected about %.0f µm if complete):"
                 % res["expected_od_um"])
        for p in res["petals"]:
            L.append("  %-15s median %5.0f µm  (%3.0f%% of expected, %3.0f%% of the other petals)%s"
                     % (p["direction"], p["median_um"], p["pct_expected"], p["pct_of_others"],
                        "   <- looks trimmed" if p["short"] else ""))
        L.append("The optic disc is not exactly at the pole, so distances differ by direction even in a complete "
                 "retina; only large shortfalls are flagged.")
    else:
        L.append("Mark the optic disc (Mark up tab) to see which petals are short.")
    return "\n".join(L)
