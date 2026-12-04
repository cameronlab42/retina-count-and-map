"""
Eye measurements (calipers) per retina, a lab tally CSV, and the lab correction factor.

Each folder can hold eye.json: two equatorial diameters of the eye (dorsal-ventral and nasal-temporal,
perpendicular to the optic axis), optional axial length, animal details and whether the retina is
complete (no periphery lost). Saving also writes one row per retina into a shared tally CSV.

Calipers measure the outside of the globe, and the flat-mounted retina may shrink or stretch more than
the eye wall, so the measured radius is calibrated against complete retinas:
    factor = R_flat / (mean equatorial diameter / 2)
where R_flat is the radius of the sphere whose cap, reaching the rim angle, has the flat-mount's area
(the radius the reconstruction uses). The rim angle is the folder's Full eye rim angle if set, else its
rim angle, so for complete retinas it should be the whole eye's value (111.5 for adult mouse). For a later eye, the expected retinal radius is
    R = (mean equatorial diameter / 2) * factor
which the Rim check uses ("Measured eye"). The factor absorbs the wall thickness, differential
shrinkage and flattening, as long as every eye is measured and processed the same way.
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import os

import numpy as np

def _default_tally_dir():
    from . import settings as ST
    return ST.local_path("tally_dir")


TALLY_NAME = "eye_measurements_tally.csv"
SETTINGS = os.path.join(os.path.expanduser("~"), ".retinamap_settings.json")

FIELDS = ["retina", "folder", "animal_id", "eye", "strain", "sex", "age", "fixed", "measured_when",
          "diam_dv_mm", "diam_nt_mm", "mean_equatorial_mm", "axial_mm", "complete", "flat_area_mm2",
          "rim_deg", "flat_radius_mm", "ratio", "notes", "updated"]
EYE_KEYS = ["animal_id", "strain", "sex", "age", "fixed", "measured_when", "diam_dv_mm", "diam_nt_mm",
            "axial_mm", "complete", "notes"]


# --------------------------------------------------------------------------- settings
def _load_settings():
    from . import settings as ST
    return ST.load()


def tally_path():
    """The tally CSV: from the settings file, else the lab default folder (if its parent exists), else None."""
    p = _load_settings().get("tally_path")
    if p:
        return p
    d = _default_tally_dir()
    if d and os.path.isdir(os.path.dirname(d)):  # created on first save if missing
        return os.path.join(d, TALLY_NAME)
    return None


def set_tally_path(path):
    from . import settings as ST
    ST.update(tally_path=path)


# --------------------------------------------------------------------------- per folder
def eye_file(folder):
    return os.path.join(folder, "eye.json")


def load_eye(folder):
    try:
        with open(eye_file(folder)) as fh:
            return json.load(fh)
    except Exception:
        return {}


def _f(v):
    try:
        v = float(v)
        return v if np.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


def mean_equatorial(e):
    d = [x for x in (_f(e.get("diam_dv_mm")), _f(e.get("diam_nt_mm"))) if x]
    return float(np.mean(d)) if d else None


def flat_area_mm2(ds):
    """Area of the flat-mount outline (mm²)."""
    if not ds.scale:
        return None
    O = ds.outline_in
    x, y = O[:, 0], O[:, 1]
    return abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) * ds.scale ** 2 / 1e6


def flat_radius_mm(area_mm2, rim_deg):
    return math.sqrt(area_mm2 / (2 * math.pi * (1 + math.sin(math.radians(rim_deg - 90)))))


def row_for(ds, e):
    """Tally row for this folder (ds: Dataset) and its eye measurements e."""
    rim = getattr(ds, "rim_full", None) or (math.degrees(ds.ol.phi0) + 90)  # whole eye's rim if set
    A = flat_area_mm2(ds)
    Rf = flat_radius_mm(A, rim) if A else None
    m = mean_equatorial(e)
    ratio = Rf / (m / 2) if (Rf and m) else None
    r = {k: e.get(k, "") for k in EYE_KEYS}
    r.update(retina=os.path.basename(os.path.normpath(ds.folder)), folder=ds.folder, eye=ds.ol.side,
             mean_equatorial_mm="%.4f" % m if m else "", flat_area_mm2="%.3f" % A if A else "",
             rim_deg="%.4g" % rim, flat_radius_mm="%.4f" % Rf if Rf else "",
             ratio="%.4f" % ratio if ratio else "", updated=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    return r


def save_eye(ds, e, tally=None):
    """Write eye.json in the folder and add/replace this retina's row in the tally CSV.
    Returns (row, tally path or None, error message or None)."""
    e = {k: e.get(k, "") for k in EYE_KEYS}
    with open(eye_file(ds.folder), "w") as fh:
        json.dump(e, fh, indent=1)
    row = row_for(ds, e)
    tally = tally or tally_path()
    if not tally:
        return row, None, "No tally file chosen, so only eye.json in the folder was saved."
    try:
        rows = read_tally(tally)
        rows = [r for r in rows if os.path.normpath(r.get("folder", "")) != os.path.normpath(ds.folder)]
        rows.append(row)
        os.makedirs(os.path.dirname(tally), exist_ok=True)
        with open(tally, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        return row, tally, None
    except Exception as ex:
        return row, None, "Could not write the tally (%s); eye.json in the folder was saved." % ex


def read_tally(tally=None):
    tally = tally or tally_path()
    if not tally or not os.path.exists(tally):
        return []
    with open(tally, newline="") as fh:
        return list(csv.DictReader(fh))


def _is_yes(v):
    return str(v).strip().lower() in ("yes", "y", "true", "1")


def lab_factor(strain=None, age=None, tally=None, exclude_folder=None):
    """Mean ± SD of R_flat / caliper radius over complete retinas in the tally. Rows of the same strain
    (and age, if given) are used when there are at least 3 of them; otherwise all complete retinas.
    Returns dict(factor, sd, n, scope) or None."""
    rows = [r for r in read_tally(tally) if _is_yes(r.get("complete")) and _f(r.get("ratio"))]
    if exclude_folder:
        rows = [r for r in rows if os.path.normpath(r.get("folder", "")) != os.path.normpath(exclude_folder)]
    if not rows:
        return None
    scope = "all complete retinas"
    if strain:
        same = [r for r in rows if r.get("strain", "").strip().lower() == str(strain).strip().lower()]
        if age:
            same_age = [r for r in same if r.get("age", "").strip().lower() == str(age).strip().lower()]
            if len(same_age) >= 3:
                same, scope = same_age, "complete %s retinas aged %s" % (strain, age)
            elif len(same) >= 3:
                scope = "complete %s retinas" % strain
        elif len(same) >= 3:
            scope = "complete %s retinas" % strain
        if len(same) >= 3:
            rows = same
    v = np.array([_f(r["ratio"]) for r in rows])
    return dict(factor=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=len(v), scope=scope)


def tally_summary(tally=None):
    """Text summary of the tally: mean equatorial diameter and factor by strain and age."""
    rows = read_tally(tally)
    if not rows:
        return "The tally is empty."
    groups = {}
    for r in rows:
        groups.setdefault((r.get("strain", "") or "?", r.get("age", "") or "?"), []).append(r)
    L = ["%-14s %-10s %4s  %-22s %-24s" % ("strain", "age", "n", "equatorial diam (mm)", "factor (complete only)")]
    for (s, a), rr in sorted(groups.items()):
        d = np.array([_f(r.get("mean_equatorial_mm")) for r in rr if _f(r.get("mean_equatorial_mm"))])
        f = np.array([_f(r.get("ratio")) for r in rr if _is_yes(r.get("complete")) and _f(r.get("ratio"))])
        ds_ = ("%.3f ± %.3f" % (d.mean(), d.std(ddof=1)) if len(d) > 1 else ("%.3f" % d[0] if len(d) else "-"))
        fs_ = ("%.3f ± %.3f (n=%d)" % (f.mean(), f.std(ddof=1), len(f)) if len(f) > 1
               else ("%.3f (n=1)" % f[0] if len(f) else "-"))
        L.append("%-14s %-10s %4d  %-22s %-24s" % (s[:14], a[:10], len(rr), ds_, fs_))
    return "\n".join(L)


def expected_radius(e, folder=None, factor=None, tally=None):
    """Expected retinal radius (mm) from this eye's calipers and the lab factor (or a factor you give).
    Returns dict(R, range, factor, sd, n, scope, caliper_radius, note) or None if there is no diameter or factor."""
    m = mean_equatorial(e)
    if not m:
        return None
    if factor:
        lf = dict(factor=float(factor), sd=0.0, n=0, scope="the factor you entered")
    else:
        lf = lab_factor(e.get("strain"), e.get("age"), tally, exclude_folder=folder)
        if not lf:
            return None
    rc = m / 2
    R = rc * lf["factor"]
    rng = (rc * (lf["factor"] - lf["sd"]), rc * (lf["factor"] + lf["sd"]))
    if lf["n"]:
        note = ("your calipers (mean equatorial diameter %.2f mm) x lab factor %.3f ± %.3f from %d %s"
                % (m, lf["factor"], lf["sd"], lf["n"], lf["scope"]))
    else:
        note = "your calipers (mean equatorial diameter %.2f mm) x factor %.3f you entered" % (m, lf["factor"])
    return dict(R=R, range=rng, caliper_radius=rc, note=note, **lf)
