"""
Build a Retistruct-style folder from ImageJ / Fiji exports.

Accepted inputs
  Contour (tissue outline):
    * an ImageJ ROI file (.roi), e.g. ROI Manager > More > Save with only the contour selected, or
    * a text/CSV file from Analyze > Tools > Save XY Coordinates (tab or comma separated, header optional).
  Cells (one file per cell type / group):
    * a Results table saved as CSV with X and Y columns (Analyze > Measure with "Centroid" ticked), or
    * an ROI set saved from the ROI Manager (.zip) - the centroid of every ROI is used, or
    * a CSV with any two numeric columns (first two are used).
  Image (optional but recommended): PNG / JPEG / TIFF of the flat-mount, ideally the same pixel size
    as the image the ROIs were drawn on.

ROI files are always in pixels. CSV coordinates are in pixels unless the image was spatially
calibrated in ImageJ, in which case they are in micrometres: say so with coords_in_um=True.
"""
from __future__ import annotations

import csv
import io
import math
import os
import zipfile

import numpy as np

from .reconstruct import RetistructError

COLOURS = ["red", "green", "blue", "orange", "magenta", "cyan", "yellow", "purple", "brown", "black"]


def _read_table(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise RetistructError("%s is empty" % os.path.basename(path))
    first = lines[0]
    delim = "\t" if "\t" in first else ("," if "," in first else None)
    if delim is None:
        rows = [ln.split() for ln in lines]
    else:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
    return rows


def _isnum(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _xy_from_rows(rows, prefer=("X", "Y")):
    hdr = None
    if rows and not all(_isnum(c) for c in rows[0][:2] if c.strip()):
        hdr = [c.strip() for c in rows[0]]
        rows = rows[1:]
    xi, yi = None, None
    if hdr:
        for xn, yn in (prefer, ("XM", "YM"), ("x", "y"), ("BX", "BY")):
            if xn in hdr and yn in hdr:
                xi, yi = hdr.index(xn), hdr.index(yn)
                break
    if xi is None:
        # first two numeric columns (skip an index column such as ImageJ's " " column)
        ncols = max(len(r) for r in rows)
        numeric = [c for c in range(ncols)
                   if all(len(r) > c and _isnum(r[c]) for r in rows[: min(len(rows), 20)])]
        if hdr and len(numeric) > 2 and hdr[numeric[0]] in ("", " ", "#", "Index", "index"):
            numeric = numeric[1:]
        if len(numeric) < 2:
            raise RetistructError("Could not find X and Y columns")
        xi, yi = numeric[0], numeric[1]
    pts = []
    for r in rows:
        if len(r) > max(xi, yi) and _isnum(r[xi]) and _isnum(r[yi]):
            pts.append((float(r[xi]), float(r[yi])))
    return np.array(pts, float).reshape(-1, 2)


def _roi_points(roi):
    c = roi.coordinates()
    if c is None or len(c) == 0:
        return None
    return np.asarray(c, float)


def _polygon_centroid(P):
    if len(P) < 3:
        return P.mean(axis=0)
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    if abs(A) < 1e-12:
        return P.mean(axis=0)
    return np.array([((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)])


def read_contour(path):
    """Return the outline as an Nx2 array in the file's units (pixels for .roi)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".roi":
        import roifile
        roi = roifile.ImagejRoi.fromfile(path)
        if isinstance(roi, list):
            roi = max(roi, key=lambda r: abs(_area(_roi_points(r))))
        P = _roi_points(roi)
        if P is None:
            raise RetistructError("The ROI file has no coordinates")
        return P, "px"
    if ext == ".zip":
        import roifile
        rois = roifile.roiread(path)
        rois = rois if isinstance(rois, list) else [rois]
        best = max(rois, key=lambda r: abs(_area(_roi_points(r))) if _roi_points(r) is not None else 0)
        return _roi_points(best), "px"
    return _xy_from_rows(_read_table(path)), None


def _area(P):
    if P is None or len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def read_cells(path):
    """Return cell positions (Nx2) and the units they are known to be in ('px' or None if unknown)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".zip", ".roi"):
        import roifile
        rois = roifile.roiread(path)
        rois = rois if isinstance(rois, list) else [rois]
        pts = []
        for r in rois:
            P = _roi_points(r)
            if P is None:
                continue
            if len(P) == 1:
                pts.append(P[0])
            else:
                pts.append(_polygon_centroid(P))
        return np.array(pts, float).reshape(-1, 2), "px"
    return _xy_from_rows(_read_table(path)), None


def convert_image(src, dst, downscale=1.0):
    """Save src as an 8-bit RGB PNG (dst). Returns (width, height)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(src)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=float)
        lo, hi = np.percentile(a, [0.5, 99.8])
        a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255
        im = Image.fromarray(a.astype(np.uint8), "L")
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    if downscale and downscale > 1:
        im = im.resize((max(1, round(im.width / downscale)), max(1, round(im.height / downscale))), Image.LANCZOS)
    im.save(dst, "PNG")
    return im.size


def build_folder(out_dir, contour_path, cell_files, um_per_px, image_path=None,
                 coords_in_um="auto", image_downscale=1.0, overwrite_markup=False):
    """Write outline.csv, datapoints.csv, scale.csv and image.png into out_dir.

    cell_files: list of (path, group_name, colour)
    um_per_px: micrometres per pixel of the image the ROIs were made on (Image > Properties > Pixel width)
    coords_in_um: "auto" (default: decide per file from which choice puts the cells inside the contour and
        the contour inside the image), True/"um" if CSV coordinates are micrometres, False/"px" if pixels
    image_downscale: if the PNG you provide was made smaller than the original (e.g. 0.25x in ImageJ
        Image > Scale), give the factor (here 4); coordinates are divided by it and the scale adjusted.
    Returns a dict with a summary and any warnings.
    """
    if not um_per_px or um_per_px <= 0:
        raise RetistructError("Please give the micrometres per pixel (Image > Properties > Pixel width)")
    os.makedirs(out_dir, exist_ok=True)
    warnings = []
    O, ou = read_contour(contour_path)
    if len(O) < 10:
        raise RetistructError("The contour has only %d points; draw it with more points" % len(O))
    raw_groups = []
    for path, name, col in cell_files:
        P, u = read_cells(path)
        raw_groups.append((name, col, P, u))
    img_wh = None
    if image_path:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(image_path) as im:
            img_wh = im.size

    # Units of CSV/text inputs: pixels or micrometres. ROI files are always pixels.
    if coords_in_um in (True, "um"):
        mode = "um"
    elif coords_in_um in (False, "px"):
        mode = "px"
    else:
        mode = "auto"
    from matplotlib.path import Path

    def score(fO, fcells):
        Oc = O * fO / image_downscale
        pth = Path(Oc)
        fr = [pth.contains_points(P * fc / image_downscale).mean() for (_, _, P, _), fc in zip(raw_groups, fcells)
              if len(P)]
        s_ = float(np.mean(fr)) if fr else 0.0
        if img_wh is not None:
            W, H = img_wh
            fits = (Oc[:, 0].min() > -0.02 * W and Oc[:, 0].max() < 1.02 * W and
                    Oc[:, 1].min() > -0.02 * H and Oc[:, 1].max() < 1.02 * H)
            s_ += 0.5 if fits else 0.0
        return s_

    um_f = 1.0 / um_per_px
    fixed = lambda u: u == "px"
    if mode == "auto" and abs(um_per_px - 1) > 1e-6:
        oc = [1.0] if fixed(ou) else [1.0, um_f]
        best = None
        import itertools
        gch = [[1.0] if fixed(u) else [1.0, um_f] for (_, _, _, u) in raw_groups]
        for fO in oc:
            for fcs in itertools.product(*gch) if gch else [()]:
                sc_ = score(fO, fcs)
                if best is None or sc_ > best[0] + 1e-9:
                    best = (sc_, fO, fcs)
        fO, fcs = best[1], list(best[2])
        if fO != 1.0 or any(f != 1.0 for f in fcs):
            which = (["contour"] if fO != 1.0 else []) + [g[0] for g, f in zip(raw_groups, fcs) if f != 1.0]
            warnings.append("Coordinates of %s looked like micrometres (calibrated image) and were converted to pixels."
                            % ", ".join(which))
    else:
        f = um_f if mode == "um" else 1.0
        fO = 1.0 if fixed(ou) else f
        fcs = [1.0 if fixed(u) else f for (_, _, _, u) in raw_groups]
    O = O * fO / image_downscale
    groups = [(name, col, P * fc / image_downscale) for (name, col, P, u), fc in zip(raw_groups, fcs)]
    scale = um_per_px * image_downscale
    # image
    wh = None
    if image_path:
        dst = os.path.join(out_dir, "image.png")
        if os.path.abspath(image_path) != os.path.abspath(dst):
            wh = convert_image(image_path, dst, 1.0)
        else:
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(dst) as im:
                wh = im.size
        W, H = wh
        if O[:, 0].max() > W * 1.02 or O[:, 1].max() > H * 1.02:
            f = max(O[:, 0].max() / W, O[:, 1].max() / H)
            warnings.append("The outline reaches beyond the image (by about %.2fx). The image is probably smaller "
                            "than the one the ROIs were drawn on: use the full-size image or set the downscale "
                            "factor to about %.2f." % (f, f))
    # cells outside the outline
    from matplotlib.path import Path
    path_ = Path(O)
    for name, col, P in groups:
        if len(P) == 0:
            warnings.append("Group %s has no cells" % name)
            continue
        inside = path_.contains_points(P)
        if inside.mean() < 0.9:
            warnings.append("Only %d of %d %s cells are inside the outline - check that the cells and contour "
                            "were exported from the same image and in the same units." % (inside.sum(), len(P), name))
    # write files
    with open(os.path.join(out_dir, "outline.csv"), "w", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC)
        w.writerow(["X", "Y"])
        for x, y in O:
            w.writerow([round(float(x), 4), round(float(y), 4)])
    write_datapoints(out_dir, groups)
    write_scale(out_dir, scale)
    w_ = scale_warning(O, scale)
    if w_:
        warnings.append(w_)
    if overwrite_markup:
        for f in ("markup.csv", "T.csv", "P.csv", "C.csv", "reconstruction.npz", "r.Rdata"):
            p = os.path.join(out_dir, f)
            if os.path.exists(p):
                os.remove(p)
    if not os.path.exists(os.path.join(out_dir, "C.csv")):
        with open(os.path.join(out_dir, "C.csv"), "w") as fh:
            fh.write('"VF0","VF1","VB1","VB0"\n')
    return dict(n_outline=len(O), groups=[(g[0], len(g[2])) for g in groups], scale=scale,
                image=wh, warnings=warnings)


# ---------------------------------------------------------------- sanity check of the scale
def scale_warning(O, um_per_px, lo=5.0, hi=30.0):
    """Warn when the outline area at this scale is not plausible for a mouse retina flat-mount (5-30 mm2).

    The usual mistake is ImageJ's Set Scale dialog, which shows PIXELS PER MICRON; the value needed is
    Image > Properties > Pixel width (microns per pixel), its reciprocal."""
    A = abs(_area(np.asarray(O, float)))
    a = A * um_per_px ** 2 / 1e6
    if lo <= a <= hi:
        return None
    msg = ("At %.4g µm per pixel the retina's area would be %.1f mm², which is unusual for an adult mouse "
           "flat-mount (about 12-17 mm²)." % (um_per_px, a))
    inv = 1.0 / um_per_px
    a_inv = A * inv ** 2 / 1e6
    if lo <= a_inv <= hi:
        msg += (" %.4g looks like pixels per micron (what ImageJ's Set Scale shows); the µm per pixel would "
                "then be %.4g (area %.1f mm²). Check Image > Properties > Pixel width." % (um_per_px, inv, a_inv))
    else:
        msg += " Check Image > Properties > Pixel width on the image the contour was drawn on."
    return msg


# ---------------------------------------------------------------- editing an existing folder
STALE_RESULTS = ("reconstruction.npz", "cells_spherical.csv")


def write_datapoints(out_dir, groups):
    """groups: list of (name, colour, Nx2 array in folder pixels)."""
    n = max([len(P) for _, _, P in groups] + [0])
    with open(os.path.join(out_dir, "datapoints.csv"), "w", newline="") as fh:
        hdr = []
        for name, col, _ in groups:
            hdr += ['"%s"' % name, '"%s"' % col]
        fh.write(",".join(hdr) + "\n")
        for i in range(n):
            row = []
            for _, _, P in groups:
                row += (["%.3f" % P[i, 0], "%.3f" % P[i, 1]] if i < len(P) else ["", ""])
            fh.write(",".join(row) + "\n")


def write_scale(out_dir, um_per_px):
    with open(os.path.join(out_dir, "scale.csv"), "w") as fh:
        fh.write('"XY","Z"\n%s,1\n' % repr(round(float(um_per_px), 8)))


def _remove_stale(folder):
    gone = []
    for f in STALE_RESULTS:
        p = os.path.join(folder, f)
        if os.path.exists(p):
            os.remove(p)
            gone.append(f)
    return gone


def set_folder_scale(folder, um_per_px):
    """Change the micrometres per pixel of an existing folder (scale.csv). The saved reconstruction is
    removed because its radius and densities depend on the scale; reconstruct again afterwards."""
    if not um_per_px or um_per_px <= 0:
        raise RetistructError("The micrometres per pixel must be a positive number")
    write_scale(folder, um_per_px)
    return _remove_stale(folder)


def folder_scale_warning(folder, um_per_px):
    from .folder import read_xy_csv
    try:
        return scale_warning(read_xy_csv(os.path.join(folder, "outline.csv")), um_per_px)
    except Exception:
        return None


def add_cell_group(folder, path, name, colour, coords_in_um="auto", image_downscale=1.0, replace=False):
    """Add a set of cells (ROI .zip/.roi or CSV of X,Y) to an existing folder's datapoints.csv.

    CSV coordinates may be in micrometres (calibrated ImageJ image); with "auto" the choice that puts
    more cells inside the outline is used. Returns dict(n, n_inside, warnings, removed)."""
    from .folder import read_datapoints, read_xy_csv, read_scale
    from matplotlib.path import Path
    name = (name or "").strip() or os.path.splitext(os.path.basename(path))[0]
    if '"' in name or "," in name:
        raise RetistructError("The group name cannot contain quotes or commas")
    groups = read_datapoints(folder)
    names = [g[0] for g in groups]
    if name in names and not replace:
        raise RetistructError("There is already a cell group called %s" % name)
    O = read_xy_csv(os.path.join(folder, "outline.csv"))
    pth = Path(O)
    P, u = read_cells(path)
    if len(P) == 0:
        raise RetistructError("No cells found in %s" % os.path.basename(path))
    scale = read_scale(folder) or 1.0
    warnings = []
    ds = float(image_downscale or 1.0)
    if u == "px" or coords_in_um in (False, "px"):
        Q = P / ds
    elif coords_in_um in (True, "um"):
        Q = P / (scale)  # scale already includes any downscale factor
    else:
        cands = [P / ds, P / scale]
        fr = [pth.contains_points(c).mean() for c in cands]
        k = int(np.argmax(fr)) if fr[1] > fr[0] + 1e-9 else 0
        Q = cands[k]
        if k == 1:
            warnings.append("The coordinates looked like micrometres (calibrated image) and were converted to pixels.")
    inside = pth.contains_points(Q)
    if inside.mean() < 0.9:
        warnings.append("Only %d of %d cells are inside the outline - check that they were exported from the same "
                        "image (and size) as the contour." % (inside.sum(), len(Q)))
    if name in names:
        i = names.index(name)
        groups[i] = (name, groups[i][1] if not colour else colour, Q)
    else:
        groups.append((name, colour or COLOURS[len(groups) % len(COLOURS)], Q))
    write_datapoints(folder, groups)
    removed = _remove_stale(folder)
    return dict(n=len(Q), n_inside=int(inside.sum()), warnings=warnings, removed=removed, name=name)
