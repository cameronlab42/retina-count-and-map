"""Read existing work into a retina project, and write a Retistruct / RetinaMap 1.x folder back out.

Readers (nothing is changed in the source folders):
  from_cellcount(regions_dir)   CellCount 1.x  <image>_cellcount_regions  (contour, marks, every count)
  from_retinamap(folder)        RetinaMap / Retistruct CSV folder (outline, markup, tears, OD, groups,
                                 reconstruction positions); folders without image.png work too
  from_asc(path)                MBF Neurolucida / Stereo Investigator .asc tracing (um, no picture)
  from_svg(path)                MBF trace SVG export (um, Y down, no picture)
  open_any / batch_import       pick the right reader; import many files into project folders
  merge(a, b)                   combine a CellCount and a RetinaMap import of the same retina
Writer:
  to_retistruct(project, out)   a folder that RetinaMap 1.x and Retistruct open unchanged
"""
from __future__ import annotations

import collections
import csv
import glob
import io
import json
import math
import os
import re

import numpy as np

from .cells import CellTable
from .geometry import Geometry, untangle, self_crossings
from .profile import RetinaProfile


class ImportReport(list):
    def note(self, msg):
        self.append(msg)


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        text = fh.read()
    dialect = "excel-tab" if text and "\t" in text.splitlines()[0] else "excel"
    return [r for r in csv.reader(io.StringIO(text), dialect=dialect) if any(c.strip() for c in r)]


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def _xy_csv(path):
    rows = _rows(path)
    start = 1 if rows and any(math.isnan(_f(c)) for c in rows[0][:2]) else 0
    P = [(_f(r[0]), _f(r[1])) for r in rows[start:] if len(r) >= 2]
    return np.array([p for p in P if np.isfinite(p[0]) and np.isfinite(p[1])], float).reshape(-1, 2)


def _png_size(path):
    import struct
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            return im.size
    return struct.unpack(">II", head[16:24])


# ======================================================================================= CellCount
def _cellcount_image(regions_dir):
    d = os.path.dirname(os.path.abspath(regions_dir))
    stem = os.path.basename(os.path.normpath(regions_dir))[:-len("_cellcount_regions")]
    for ext in (".tif", ".tiff", ".czi", ".lif"):
        p = os.path.join(d, stem + ext)
        if os.path.exists(p):
            return p
    return os.path.join(d, stem + ".tif")


def from_cellcount(regions_dir, image_size_px=None):
    """Profile, geometry and cells from a CellCount 1.x folder. image_size_px=(w, h) if known
    (otherwise read from the TIFF header when the image is there)."""
    rep = ImportReport()
    regions_dir = os.path.normpath(regions_dir)
    image_path = _cellcount_image(regions_dir)
    prof = RetinaProfile(name=os.path.splitext(os.path.basename(image_path))[0], image_path=image_path)
    # counts: every sub-folder with a project.json
    count_dirs = sorted(p for p in glob.glob(os.path.join(regions_dir, "*")) if os.path.isfile(os.path.join(p, "project.json")))
    um = None
    for p in count_dirs:
        with open(os.path.join(p, "project.json"), encoding="utf-8") as fh:
            st = json.load(fh)
        if st.get("um_per_px"):
            um = float(st["um_per_px"])
            break
    if um is None:
        raise ValueError("No µm per pixel found in %s" % regions_dir)
    prof.set("um_per_px", um, "CellCount project.json")
    # channel names (and extra counts) from cellcount_channels.json beside the image
    names = []
    cf = os.path.join(os.path.dirname(image_path), "cellcount_channels.json")
    extras = {}
    if os.path.exists(cf):
        with open(cf, encoding="utf-8") as fh:
            d = json.load(fh)
        names = d.get("per_image", {}).get(os.path.basename(image_path)) or d.get("default") or []
        ex = d.get("per_image_extras", {}).get(os.path.basename(image_path))
        extras = {int(k): v for k, v in (ex if ex is not None else d.get("extras", {})).items()}
    prof.set("channels", list(names), "cellcount_channels.json")
    safe = lambda s: "".join(c if c.isalnum() or c in "-_+" else "_" for c in s).strip("_") or "channel"
    by_folder = {}
    for i, n in enumerate(names):
        by_folder[safe(n)] = (n, i)
        for e in extras.get(i, []):
            by_folder[safe(e)] = (e, i)
    # image size
    if image_size_px is None and os.path.exists(image_path) and image_path.lower().endswith((".tif", ".tiff")):
        try:
            import tifffile
            with tifffile.TiffFile(image_path) as tf:
                s = tf.series[0]
                ax = s.axes
                image_size_px = (s.shape[ax.index("X")], s.shape[ax.index("Y")])
        except Exception as e:  # pragma: no cover - depends on the file
            rep.note("Could not read the picture size from %s (%s)" % (os.path.basename(image_path), e))
    # geometry
    with open(os.path.join(regions_dir, "contour.json"), encoding="utf-8") as fh:
        contour = np.array(json.load(fh)["contour"], float)
    g = Geometry(contour * um, (image_size_px[0] * um, image_size_px[1] * um) if image_size_px else None)
    g.sources["outline"] = "CellCount contour.json"
    mf = os.path.join(regions_dir, "marks.json")
    if os.path.exists(mf):
        with open(mf, encoding="utf-8") as fh:
            marks = json.load(fh)
        if marks.get("onh"):
            g.od = {"x": marks["onh"][0] * um, "y": marks["onh"][1] * um, "r": None}
            g.sources["od"] = "CellCount marks.json"
        if marks.get("dorsal"):
            g.dorsal = (marks["dorsal"][0] * um, marks["dorsal"][1] * um)
            g.sources["dorsal"] = "CellCount marks.json"
    # cells
    table = CellTable(0)
    for p in count_dirs:
        folder = os.path.basename(p)
        name, ch = by_folder.get(folder, (folder, None))
        cz = os.path.join(p, "cells.npz")
        if not os.path.exists(cz):
            prof.counts.append({"name": name, "channel": ch})
            rep.note("%s: no saved cells yet" % name)
            continue
        z = np.load(cz)
        num = z["num"]
        if num.shape[1] < 8:
            num = np.column_stack([num, num[:, 3], num[:, 3]])
        src = np.array([str(s) for s in z["src"]], dtype=object)
        status = np.array(["keep"] * len(num), dtype=object)
        added = np.zeros((0, 4))
        rz = os.path.join(p, "cells_review.npz")
        reviewed = False
        if os.path.exists(rz):
            r = np.load(rz)
            if int(r["n_static"]) == len(num):
                added = r["added"].reshape(-1, 4)
                st = np.array([str(v) for v in r["status"]], dtype=object)
                status = st[:len(num)]
                status_added = st[len(num):]
                reviewed = True
            else:
                rep.note("%s: the review file does not match the cells (ignored)" % name)
        review_map = {"keep": "kept", "wrong": "wrong", "removed": "removed"}
        t = CellTable.from_points(name, num[:, :2] * um, source="auto")
        t.c["area_um2"] = num[:, 2].copy()
        t.c["diameter_um"] = num[:, 3].copy()
        t.c["roundness"] = num[:, 4].copy()
        t.c["mean_grey"] = num[:, 5].copy()
        t.c["source"] = np.array([{"detection": "auto", "manual": "manual", "roi": "imported"}.get(s, s or "auto")
                                  for s in src], dtype=object)
        t.c["review"] = np.array([review_map.get(s, s) if reviewed else "unreviewed" for s in status], dtype=object)
        if len(added):
            ta = CellTable.from_points(name, added[:, :2] * um, source="added")
            ta.c["diameter_um"] = added[:, 2].copy()
            ta.c["area_um2"] = math.pi * (added[:, 2] / 2) ** 2
            ta.c["mean_grey"] = added[:, 3].copy()
            ta.c["review"] = np.array([review_map.get(s, s) for s in status_added], dtype=object)
            t = t.concat(ta)
        table = table.concat(t) if len(table) else t
        prof.counts.append({"name": name, "channel": ch})
        k = int(np.sum(t.select(name)))
        rep.note("%s: %d cells kept of %d found, %d added in review" % (name, k, len(num), len(added)))
    table.renumber()
    if len(table) and len(g.outline) >= 3:
        table.c["inside_outline"] = g.contains(table.xy())
    return prof, g, table, rep


# ======================================================================================= RetinaMap
def from_retinamap(folder):
    """Profile, geometry and cells from a RetinaMap / Retistruct CSV folder (image.png optional)."""
    rep = ImportReport()
    prof = RetinaProfile(name=os.path.basename(os.path.normpath(folder)))
    outline_px = _xy_csv(os.path.join(folder, "outline.csv"))
    scale = None
    sf = os.path.join(folder, "scale.csv")
    if os.path.exists(sf):
        rows = _rows(sf)
        if len(rows) >= 2:
            hdr = [h.strip() for h in rows[0]]
            scale = _f(rows[1][hdr.index("XY")] if "XY" in hdr else rows[1][0])
    if not scale or not np.isfinite(scale):
        scale = 1.0
        rep.note("No scale.csv: coordinates taken as micrometres")
    um = float(scale)
    prof.set("um_per_px", um, "scale.csv")
    img = os.path.join(folder, "image.png")
    size_px = _png_size(img) if os.path.exists(img) else None
    if size_px is None:
        rep.note("No picture (image.png): opened without one")
    g = Geometry(outline_px * um, (size_px[0] * um, size_px[1] * um) if size_px else None)
    g.sources["outline"] = "outline.csv"
    offset_px = float(size_px[1]) if size_px else float(np.max(outline_px[:, 1]))
    # optic disc: od.csv holds a small circle in picture coordinates (Y down)
    fod = os.path.join(folder, "od.csv")
    if os.path.exists(fod):
        q = _xy_csv(fod)
        if len(q):
            c = q.mean(axis=0)
            g.od = {"x": c[0] * um, "y": c[1] * um, "r": float(np.mean(np.hypot(*(q - c).T))) * um}
            g.sources["od"] = "od.csv"
    # markup: indices into P.csv, which is the outline with Y flipped (Y up)
    fm = os.path.join(folder, "markup.csv")
    if os.path.exists(fm):
        rows = _rows(fm)
        M = {h.strip(): (rows[1][k] if len(rows) > 1 and k < len(rows[1]) else "") for k, h in enumerate(rows[0])}
        Pf = os.path.join(folder, "P.csv")
        P = _xy_csv(Pf) if os.path.exists(Pf) else np.c_[outline_px[:, 0], offset_px - outline_px[:, 1]]
        if os.path.exists(Pf) and len(P):
            # P.csv was flipped about the picture height used when it was written; find that height from the
            # data itself (P.csv and outline.csv hold the same shape), so a missing or swapped picture is harmless
            from scipy.spatial import cKDTree
            off = float(np.mean(P[:, 1]) + np.mean(outline_px[:, 1]))
            tree = cKDTree(outline_px)
            for _ in range(5):
                j = tree.query(np.c_[P[:, 0], off - P[:, 1]])[1]
                off = float(np.median(P[:, 1] + outline_px[j, 1]))
            if size_px is not None and abs(off - offset_px) > 1:
                rep.note("Markup was saved with a picture %.0f px high, but image.png is %d px high: "
                         "used the markup's own height" % (off, size_px[1]))
            offset_px = off
            g.flip_offset_um = off * um
        Pimg = np.c_[P[:, 0], offset_px - P[:, 1]] * um     # back to picture orientation, um

        def pt(i):
            i = _f(i)
            if not np.isfinite(i) or not 1 <= i <= len(Pimg):
                return None
            return tuple(Pimg[int(i) - 1])
        g.dorsal = pt(M.get("iD"))
        g.nasal = None if g.dorsal else pt(M.get("iN"))
        if g.dorsal or g.nasal:
            g.sources["dorsal" if g.dorsal else "nasal"] = "markup.csv"
        side = M.get("side", "").strip().strip('"')
        if side in ("Left", "Right"):
            prof.set("eye", side, "markup.csv")
        phi0 = _f(M.get("phi0"))
        if np.isfinite(phi0):
            prof.set("rim_deg", round(phi0 if phi0 >= 90 else phi0 + 90, 4), "markup.csv")
        truthy = lambda s: str(s).strip().strip('"').upper() in ("TRUE", "T", "1")
        prof.set("mirror_dv", truthy(M.get("DVflip", "")), "markup.csv")
        prof.set("mirror_lr", truthy(M.get("LRflip", "")), "markup.csv")
        rf = _f(M.get("rimFull"))
        if np.isfinite(rf) and 90 <= rf < 180:
            prof.set("rim_full_deg", rf, "markup.csv")
        ft = os.path.join(folder, "T.csv")
        if os.path.exists(ft):
            for r in _rows(ft)[1:]:
                pts = [pt(c) for c in r[:3]]
                if len(pts) == 3 and all(p is not None for p in pts):
                    g.tears.append({"apex": pts[0], "a": pts[1], "b": pts[2]})
            g.sources["tears"] = "T.csv"
    # eye measurements (age, strain, sex, animal)
    fe = os.path.join(folder, "eye.json")
    if os.path.exists(fe):
        with open(fe, encoding="utf-8") as fh:
            e = json.load(fh)
        for k in ("animal_id", "strain", "sex", "age"):
            if e.get(k):
                prof.set(k, str(e[k]), "eye.json")
    # cells: datapoints.csv, two columns per group (picture coordinates, Y down)
    table = CellTable(0)
    fd = os.path.join(folder, "datapoints.csv")
    colours = {}
    if os.path.exists(fd):
        rows = _rows(fd)
        hdr = rows[0]
        for c in range(0, len(hdr) - 1, 2):
            name = hdr[c].strip() or "cells"
            colours[name] = hdr[c + 1].strip()
            pts = [(_f(r[c]), _f(r[c + 1])) for r in rows[1:] if len(r) > c + 1]
            pts = np.array([p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1])], float).reshape(-1, 2)
            t = CellTable.from_points(name, pts * um, source="imported", review="kept")
            table = table.concat(t) if len(table) else t
            prof.counts.append({"name": name, "channel": None, "colour": colours[name]})
    table.renumber()
    if len(table):
        table.c["inside_outline"] = g.contains(table.xy())
    # positions on the eye from a saved reconstruction (same order as datapoints.csv)
    fs = os.path.join(folder, "cells_spherical.csv")
    if os.path.exists(fs) and len(table):
        sph = _rows(fs)
        h = sph[0]
        ig, ix, iy, ip, il = (h.index(k) for k in ("group", "X_px", "Y_px_imagej", "phi_deg", "lambda_deg"))
        byg = collections.defaultdict(list)
        for r in sph[1:]:
            byg[r[ig]].append((_f(r[ix]), _f(r[iy]), _f(r[ip]), _f(r[il])))
        matched = 0
        for name in table.counts():
            m = np.where(table.c["count"] == name)[0]
            S = np.array(byg.get(name, []), float).reshape(-1, 4)
            if len(S) == len(m) and len(m) and np.allclose(S[:, :2] * um, table.xy(m), atol=0.01 * um + 1e-6):
                table.c["phi_deg"][m] = S[:, 2]
                table.c["lambda_deg"][m] = S[:, 3]
                matched += len(m)
        rep.note("Reconstructed positions read for %d of %d cells" % (matched, len(table)))
    return prof, g, table, rep


# ======================================================================================= MBF .asc
def parse_asc(path):
    """Contours and markers of an MBF .asc file: (contours [(name, pts um Y up)], markers {name: pts})."""
    txt = open(path, errors="replace").read().replace("\r", "")
    ptre = re.compile(r'^\s*\(\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+S\d+\)')
    objs, stack = [], []
    for raw in txt.split("\n"):
        line = raw.split(";")[0]
        m = ptre.match(line)
        if m and stack:
            stack[-1]["pts"].append([float(m.group(i)) for i in (1, 2, 3)])
            continue
        for tok in re.finditer(r'\(|\)|"[^"]*"|[^\s()]+', line):
            t = tok.group(0)
            if t == "(":
                stack.append({"head": None, "name": None, "pts": [], "kids": []})
            elif t == ")":
                if not stack:
                    continue
                n = stack.pop()
                (stack[-1]["kids"] if stack else objs).append(n)
            elif stack:
                cur = stack[-1]
                if cur["head"] is None:
                    cur["head"] = t
                if cur["head"] == "Name" and t != "Name" and len(stack) > 1:
                    stack[-2]["name"] = t.strip('"')
    contours, markers = [], collections.OrderedDict()

    def walk(n):
        if n["pts"]:
            h = n["head"] or ""
            P = np.array(n["pts"])
            if h.startswith('"'):
                contours.append((h.strip('"'), P))
            else:
                markers.setdefault(n["name"] or h, []).extend(P.tolist())
        for k in n["kids"]:
            walk(k)
    for o in objs:
        walk(o)
    return contours, {k: np.array(v) for k, v in markers.items()}


def from_asc(path, rename=None, drop=(), contour=None):
    """Retina project parts from an MBF .asc tracing. Coordinates stay in micrometres; MBF's Y-up is
    turned into picture orientation (X - min X, max Y - Y of the outline), with no left-right flip.
    rename: {marker name in the file: name to use} (remembered by the app between tracings).
    A self-crossing outline is untangled (2-opt), which keeps every point and the area."""
    from .geometry import polygon_area
    rep = ImportReport()
    contours, markers = parse_asc(path)
    contours = [c for c in contours if len(c[1]) >= 3]
    if not contours:
        raise ValueError("No outline in this file (a marker-only export?)")
    if contour:
        contours = [c for c in contours if c[0] == contour] or contours
    cname, C = max(contours, key=lambda c: polygon_area(c[1][:, :2]))
    P = C[:, :2]
    x0, y1 = P[:, 0].min(), P[:, 1].max()
    T = lambda Q: np.c_[Q[:, 0] - x0, y1 - Q[:, 1]]
    O = T(P)
    n_cross = len(self_crossings(O))
    if n_cross:
        O, fixes = untangle(O)
        rep.note("The outline crossed itself %d time(s); untangled without losing any points" % n_cross)
    prof = RetinaProfile(name=os.path.splitext(os.path.basename(path))[0])
    prof.set("um_per_px", 1.0, "MBF .asc (micrometres)")
    g = Geometry(O, None)
    g.sources["outline"] = "MBF .asc contour %s" % cname
    table = CellTable(0)
    rename = rename or {}
    for k, v in markers.items():
        if k in drop:
            continue
        name = rename.get(k, k)
        t = CellTable.from_points(name, T(v[:, :2]), source="imported", review="kept")
        table = table.concat(t) if len(table) else t
        if not any(c["name"] == name for c in prof.counts):
            prof.counts.append({"name": name, "channel": None})
        rep.note("%s: %d markers" % (name, len(v)))
    table.renumber()
    if len(table):
        table.c["inside_outline"] = g.contains(table.xy())
    return prof, g, table, rep


# ======================================================================================= MBF SVG
def parse_svg(path):
    """Outline and markers of an MBF trace SVG export: (outline um Y down, {marker shape: centres}).
    The outline is the polyline named 'Retina' (else the largest polyline); each marker is one polygon
    whose centre is its bounding-box centre (the cross lines of SquareGunSight are polylines, skipped)."""
    from .geometry import polygon_area
    txt = open(path, errors="replace").read()
    els = re.findall(r'<(polygon|polyline)\b([^>]*)>', txt)
    lines, marks = [], collections.OrderedDict()
    for tag, attrs in els:
        nm = re.search(r'name="([^"]*)"', attrs)
        pt = re.search(r'points="([^"]*)"', attrs)
        if not pt:
            continue
        try:
            P = np.array([[float(v) for v in q.split(",")[:2]] for q in pt.group(1).split()])
        except ValueError:
            continue
        name = nm.group(1) if nm else tag
        if tag == "polyline":
            lines.append((name, P))
        elif len(P):
            marks.setdefault(name, []).append((P.min(0) + P.max(0)) / 2)
    named = [l for l in lines if l[0].lower() == "retina" and len(l[1]) >= 3]
    cand = named or [l for l in lines if len(l[1]) >= 10]
    if not cand:
        raise ValueError("No outline in this SVG (expected a polyline named 'Retina')")
    O = max(cand, key=lambda l: polygon_area(l[1]))[1]
    if len(O) > 1 and np.allclose(O[0], O[-1]):
        O = O[:-1]
    return O, {k: np.array(v) for k, v in marks.items()}


def from_svg(path, rename=None, drop=()):
    """Retina project parts from an MBF trace SVG. SVG units are micrometres and Y is already down,
    so positions are only shifted so the outline starts at (0, 0)."""
    rep = ImportReport()
    O, markers = parse_svg(path)
    x0, y0 = O[:, 0].min(), O[:, 1].min()
    T = lambda Q: np.asarray(Q, float).reshape(-1, 2) - [x0, y0]
    O = T(O)
    n_cross = len(self_crossings(O))
    if n_cross:
        O, _ = untangle(O)
        rep.note("The outline crossed itself %d time(s); untangled without losing any points" % n_cross)
    prof = RetinaProfile(name=os.path.splitext(os.path.basename(path))[0])
    prof.set("um_per_px", 1.0, "MBF SVG (micrometres)")
    g = Geometry(O, None)
    g.sources["outline"] = "MBF SVG polyline"
    table = CellTable(0)
    rename = rename or {}
    for k, v in markers.items():
        if k in drop:
            continue
        name = rename.get(k, k)
        t = CellTable.from_points(name, T(v), source="imported", review="kept")
        table = table.concat(t) if len(table) else t
        if not any(c["name"] == name for c in prof.counts):
            prof.counts.append({"name": name, "channel": None})
        rep.note("%s: %d markers" % (name, len(v)))
    table.renumber()
    if len(table):
        table.c["inside_outline"] = g.contains(table.xy())
    return prof, g, table, rep


def marker_names(path):
    """The marker names in an .asc or .svg file, with how many of each (for the naming dialog)."""
    if path.lower().endswith(".svg"):
        return {k: len(v) for k, v in parse_svg(path)[1].items()}
    return {k: len(v) for k, v in parse_asc(path)[1].items()}


class MarkerNaming:
    """Remembered names for MBF markers ({file marker: name to use}, and markers to leave out),
    kept in ~/.rcmap/marker_names.json so a batch of tracings from one lab is named once."""

    def __init__(self, path=None):
        self.path = path or os.path.join(os.path.expanduser("~"), ".rcmap", "marker_names.json")
        self.rename, self.drop = {}, set()
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.rename, self.drop = dict(d.get("rename", {})), set(d.get("drop", []))
        except (OSError, ValueError):
            pass

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump({"rename": self.rename, "drop": sorted(self.drop)}, fh, indent=1)

    def unknown(self, names):
        return [n for n in names if n not in self.rename and n not in self.drop]


def from_tracing(path, naming=None):
    """.asc or .svg, using remembered marker names."""
    naming = naming or MarkerNaming()
    f = from_svg if path.lower().endswith(".svg") else from_asc
    return f(path, rename=naming.rename, drop=naming.drop)


def open_any(path, image_size_px=None):
    """Whatever the user picked: a CellCount regions folder, a RetinaMap/Retistruct folder, an .asc
    or .svg tracing. Returns (kind, parts)."""
    p = os.path.normpath(path)
    if os.path.isdir(p):
        if p.endswith("_cellcount_regions") or glob.glob(os.path.join(p, "*", "project.json")):
            return "cellcount", from_cellcount(p, image_size_px)
        if os.path.exists(os.path.join(p, "outline.csv")):
            return "retinamap", from_retinamap(p)
        raise ValueError("This folder is not a CellCount or RetinaMap folder")
    if p.lower().endswith((".asc", ".svg")):
        return "tracing", from_tracing(p)
    raise ValueError("Not a file type I can import: %s" % os.path.basename(p))


def batch_import(paths, out_dir, naming=None, report=None):
    """Import many tracings/folders into <out_dir>/<name>_retina project folders.
    Returns [(path, project folder or None, notes)]."""
    from .project import RetinaProject
    say = report or (lambda *a: None)
    out = []
    for i, src in enumerate(paths):
        try:
            if src.lower().endswith((".asc", ".svg")):
                parts = from_tracing(src, naming)
            else:
                parts = open_any(src)[1]
            name = parts[0].name or os.path.splitext(os.path.basename(src))[0]
            d = os.path.join(out_dir, name + "_retina")
            if os.path.exists(os.path.join(d, "retina.json")):
                out.append((src, None, ["skipped: %s already exists" % d]))
                continue
            pr = RetinaProject.from_import(d, parts)
            pr.profile.sources.setdefault("imported_from", src)
            pr.save()
            out.append((src, d, list(parts[3])))
        except Exception as e:   # one bad file must not stop the batch
            out.append((src, None, ["failed: %s" % e]))
        say("Imported %d of %d" % (i + 1, len(paths)), (i + 1) / len(paths))
    return out


# ======================================================================================= merge
def merge(cc, rm, tol_um=50.0):
    """CellCount import + RetinaMap import of the same retina. The RetinaMap folder's outline, tears and
    markup are used (its tears index that outline); CellCount's counts and cell details are used.
    Returns (profile, geometry, cells, report) and notes where the two disagree."""
    pc, gc, tc, rc = cc
    pr, gr, tr, rr = rm
    rep = ImportReport(list(rc) + list(rr))
    prof = pc
    for k in ("eye", "mirror_lr", "mirror_dv", "rim_deg", "rim_full_deg", "age", "strain", "sex", "animal_id"):
        if getattr(pr, k) not in ("", None, False) or k in pr.sources:
            prof.set(k, getattr(pr, k), pr.source(k).split(" (")[0] or "RetinaMap folder")
    g = gr if gr.tears else gc
    if g is gr:
        rep.note("Outline and tears taken from the RetinaMap folder")
    for key, label in (("od", "optic disc"), ("dorsal", "dorsal mark")):
        a, b = getattr(gc, key), getattr(gr, key)
        if a is not None and b is not None:
            pa = np.array([a["x"], a["y"]] if key == "od" else a)
            pb = np.array([b["x"], b["y"]] if key == "od" else b)
            d = float(np.hypot(*(pa - pb)))
            rep.note("%s: CellCount and RetinaMap marks are %.0f µm apart%s" %
                     (label.capitalize(), d, " (check which is right)" if d > tol_um else ""))
        if getattr(g, key) is None and (a or b) is not None:
            setattr(g, key, a if a is not None else b)
    return prof, g, tc, rep


# ======================================================================================= writer
def to_retistruct(profile, geometry, cells, out, counts=None, colours=None):
    """Write a Retistruct / RetinaMap 1.x folder (pixels, picture orientation). Refuses to overwrite markup."""
    busy = [f for f in ("T.csv", "markup.csv", "reconstruction.npz") if os.path.exists(os.path.join(out, f))]
    if busy:
        raise FileExistsError("%s already holds %s" % (out, ", ".join(busy)))
    os.makedirs(out, exist_ok=True)
    um = float(profile.um_per_px or 1.0)
    px = lambda Q: np.asarray(Q, float).reshape(-1, 2) / um
    O = px(geometry.outline)
    offset = geometry.flip_y_offset() / um

    def wcsv(name, header, rows, quote_all=False):
        with open(os.path.join(out, name), "w", newline="") as fh:
            w = csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC)
            w.writerow(header)
            for r in rows:
                w.writerow(r)
    wcsv("outline.csv", ["X", "Y"], [[round(float(x), 6), round(float(y), 6)] for x, y in O])
    with open(os.path.join(out, "scale.csv"), "w") as fh:
        fh.write('"XY","Z"\n%s,1\n' % repr(um))
    counts = counts or [c for c in cells.counts()]
    colours = colours or {}
    palette = ["red", "green", "blue", "magenta", "cyan", "orange", "yellow", "purple"]
    groups = []
    for i, name in enumerate(counts):
        m = cells.select(name)
        groups.append((name, colours.get(name, palette[i % len(palette)]), px(cells.xy(m))))
    N = max([len(g[2]) for g in groups] + [0])
    with open(os.path.join(out, "datapoints.csv"), "w", newline="") as fh:
        fh.write(",".join('"%s","%s"' % (n, c) for n, c, _ in groups) + "\n")
        for r in range(N):
            fh.write(",".join(("%s,%s" % (round(float(Q[r][0]), 6), round(float(Q[r][1]), 6))) if r < len(Q) else "," for _, _, Q in groups) + "\n")
    # markup: P.csv = outline with Y flipped; iD / iN and tears index it (1-based)
    P = np.c_[O[:, 0], offset - O[:, 1]]
    wcsv("P.csv", ["X", "Y"], [[float(x), float(y)] for x, y in P])
    idx = lambda p: geometry.snap(p) + 1
    wcsv("T.csv", ["V0", "VB", "VF"], [[a + 1, b + 1, c + 1] for a, b, c in geometry.tear_indices()])
    with open(os.path.join(out, "C.csv"), "w") as fh:
        fh.write('"VF0","VF1","VB1","VB0"\n')
    rim, _ = profile.rim_angle()
    iD = idx(geometry.dorsal) if geometry.dorsal is not None else "NA"
    iN = idx(geometry.nasal) if geometry.dorsal is None and geometry.nasal is not None else "NA"
    with open(os.path.join(out, "markup.csv"), "w") as fh:
        fh.write('"iD","iN","phi0","iOD","DVflip","side","LRflip","rimFull"\n')
        fh.write('%s,%s,%s,NA,%s,"%s",%s,%s\n' % (iD, iN, repr(round(rim - 90, 10)),
                                                    "TRUE" if profile.mirror_dv else "FALSE", profile.eye or "Right",
                                                    "TRUE" if profile.mirror_lr else "FALSE",
                                                    profile.rim_full_deg if profile.rim_full_deg else "NA"))
    if geometry.od is not None:
        r = (geometry.od.get("r") or 100.0) / um
        cx, cy = geometry.od["x"] / um, geometry.od["y"] / um
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        wcsv("od.csv", ["X", "Y"], [[round(cx + r * math.cos(t), 3), round(cy + r * math.sin(t), 3)] for t in a])
    return out
