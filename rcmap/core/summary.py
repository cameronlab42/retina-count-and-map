"""Numbers per retina and count for the summary table, the Export step and the experiment tables.

Positions on the eye come from the reconstruction turned for the current dorsal mark (recon.oriented):
dorsal at longitude 90°, nasal at 0° for a right eye and 180° for a left eye. Quadrants are 90° wedges centred
on dorsal, ventral, nasal and temporal; eccentricity is the angle from the optic pole (0° = pole).
"""
from __future__ import annotations

import datetime
import math

import numpy as np

ECC_BANDS = [(0, 30), (30, 60), (60, 90), (90, 180)]


def polygon_area_um2(P):
    P = np.asarray(P, float)
    if len(P) < 3:
        return float("nan")
    x, y = P[:, 0], P[:, 1]
    return abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def eye_frame(lam, side):
    """Longitudes turned to 'angle from nasal toward dorsal' (0 = nasal, 90 = dorsal), the same for both eyes."""
    lam = np.asarray(lam, float)
    if (side or "Right") != "Right":
        lam = math.pi - lam
    return np.arctan2(np.sin(lam), np.cos(lam))


def quadrant_of(lam_eye):
    """'N', 'D', 'T' or 'V' for longitudes in the eye frame (radians)."""
    d = np.degrees(np.asarray(lam_eye, float)) % 360
    out = np.full(len(d), "N", dtype=object)
    out[(d >= 45) & (d < 135)] = "D"
    out[(d >= 135) & (d < 225)] = "T"
    out[(d >= 225) & (d < 315)] = "V"
    return out


def cap_area_mm2(R_um, phi0):
    return 2 * math.pi * (R_um / 1000) ** 2 * (1 + math.sin(phi0))


def band_area_mm2(R_um, psi_a, psi_b):
    return 2 * math.pi * (R_um / 1000) ** 2 * (math.cos(psi_a) - math.cos(psi_b))


def retina_rows(project, rec=None, counts=None):
    """One dict per count: cells, densities, quadrants and eccentricity bands. rec = oriented reconstruction."""
    pr, g, t = project.profile, project.geometry, project.cells
    names = counts if counts is not None else t.counts()
    flat_mm2 = polygon_area_um2(g.outline) / 1e6 if len(g.outline) >= 3 else float("nan")
    rows = []
    groups = {gr["name"]: gr for gr in (rec.groups if rec is not None else [])}
    for name in names:
        m = t.select(name)
        n = int(m.sum())
        row = dict(retina=pr.name or "", animal=pr.animal_id or "", strain=pr.strain or "", sex=pr.sex or "",
                   age=pr.age or "", eye=pr.eye or "", count=name, cells=n, flat_area_mm2=flat_mm2,
                   flat_density_per_mm2=(n / flat_mm2) if flat_mm2 and flat_mm2 > 0 else float("nan"))
        gr = groups.get(name)
        if rec is not None and gr is not None:
            phi = np.asarray(gr["phi"], float)
            lam = np.asarray(gr["lam"], float)
            ok = np.isfinite(phi)
            R, phi0 = float(rec.R), float(rec.phi0)
            A = cap_area_mm2(R, phi0)
            row.update(cells_on_eye=int(ok.sum()), eye_radius_um=R, rim_deg=math.degrees(phi0) + 90,
                       eye_area_mm2=A, eye_density_per_mm2=ok.sum() / A)
            le = eye_frame(lam[ok], rec.side)
            q = quadrant_of(le)
            for k, lab in (("D", "dorsal"), ("V", "ventral"), ("N", "nasal"), ("T", "temporal")):
                c = int((q == k).sum())
                row["%s_cells" % lab] = c
                row["%s_density_per_mm2" % lab] = c / (A / 4)
            psi = phi[ok] + math.pi / 2
            rim = phi0 + math.pi / 2
            for a, b in ECC_BANDS:
                pa, pb = math.radians(a), min(math.radians(b), rim)
                key = "ecc_%d_%d" % (a, b) if b < 180 else "ecc_%d_rim" % a
                if pa >= rim:
                    row[key + "_density_per_mm2"] = float("nan")
                    continue
                c = int(((psi >= pa) & (psi < pb)).sum())
                row[key + "_cells"] = c
                row[key + "_density_per_mm2"] = c / band_area_mm2(R, pa, pb)
        rows.append(row)
    return rows


def header_lines(project, extra=()):
    from .. import __version__
    pr = project.profile
    rim, how = pr.rim_angle()
    out = ["Retina Count and Map %s, %s" % (__version__, datetime.datetime.now().strftime("%Y-%m-%d %H:%M")),
           "Retina folder: %s" % project.folder,
           "Scale %s µm/px; rim angle %.1f° from the pole (%s); eye %s%s" % (
               ("%.5g" % pr.um_per_px) if pr.um_per_px else "unknown", rim, how, pr.eye or "?",
               ", mirrored left-right" if pr.mirror_lr else ""),
           "Quadrants are 90° wedges centred on dorsal, ventral, nasal and temporal on the reconstructed eye; "
           "eccentricity bands are angles from the optic pole."]
    return out + list(extra)


def fill_eye_columns(project, rec):
    """Copy each cell's position on the eye (phi, lambda, distance from the pole along the eye) into the cell table."""
    t = project.cells
    for col in ("phi_deg", "lambda_deg", "ecc_um", "azimuth_deg"):
        t.c[col][:] = np.nan
    if rec is None:
        return
    for gr in rec.groups:
        rows = np.flatnonzero(t.select(gr["name"]))
        phi = np.asarray(gr["phi"], float)
        lam = np.asarray(gr["lam"], float)
        if len(rows) != len(phi):
            continue
        t.c["phi_deg"][rows] = np.degrees(phi)
        t.c["lambda_deg"][rows] = np.degrees(lam)
        t.c["ecc_um"][rows] = (phi + math.pi / 2) * rec.R
        t.c["azimuth_deg"][rows] = np.degrees(eye_frame(lam, rec.side))


def write_rows_csv(path, rows, header=()):
    import csv
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for h in header:
            fh.write("# %s\n" % h)
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            out = []
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, float):
                    out.append("" if not np.isfinite(v) else ("%.6g" % v))
                else:
                    out.append(v)
            w.writerow(out)
    return path
