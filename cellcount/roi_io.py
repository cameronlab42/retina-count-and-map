"""ImageJ ROI files: write cell outlines as a RoiSet .zip, read contours and ROI sets."""
from __future__ import annotations

import io
import os
import zipfile

import numpy as np


def _roi_bytes(points, name):
    import roifile
    pts = np.asarray(points, dtype=np.float32)
    roi = roifile.ImagejRoi.frompoints(pts)
    roi.roitype = roifile.ROI_TYPE.POLYGON
    roi.name = name
    return roi.tobytes()


def write_zip(path, outlines, names=None):
    """Write polygons ((N, 2) x, y in image pixels) as an ImageJ RoiSet zip."""
    tmp = path + ".tmp"
    used = set()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for i, P in enumerate(outlines):
            P = np.asarray(P, float)
            if names is not None:
                nm = names[i]
            else:
                c = P.mean(axis=0)
                nm = "%05d-%05d" % (int(round(c[1])), int(round(c[0])))
            base, k = nm, 1
            while nm in used:
                k += 1
                nm = "%s-%d" % (base, k)
            used.add(nm)
            z.writestr(nm + ".roi", _roi_bytes(P, nm))
    os.replace(tmp, path)


def write_roi(path, points, name="contour"):
    with open(path, "wb") as f:
        f.write(_roi_bytes(points, name))


def _coords(roi):
    try:
        c = roi.coordinates()
    except Exception:
        return None
    if c is None or len(c) == 0:
        return None
    return np.asarray(c, float)


def read_rois(path):
    """List of (name, (N, 2) points) from a .roi or RoiSet .zip."""
    import roifile
    r = roifile.roiread(path)
    r = r if isinstance(r, list) else [r]
    out = []
    for x in r:
        c = _coords(x)
        if c is not None:
            out.append((x.name or "", c))
    return out


def read_contour(path):
    """The largest ROI in the file, as (N, 2) points."""
    rs = read_rois(path)
    if not rs:
        raise ValueError("No outline found in %s" % os.path.basename(path))

    def area(P):
        x, y = P[:, 0], P[:, 1]
        return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    return max((c for _, c in rs), key=area)


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def poly_centroid(P):
    P = np.asarray(P, float)
    if len(P) < 3:
        return P.mean(axis=0)
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    if abs(A) < 1e-9:
        return P.mean(axis=0)
    return np.array([((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)])
