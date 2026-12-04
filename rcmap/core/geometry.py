"""Outline, optic disc, dorsal (or nasal) mark and tears of one retina, all in micrometres.

Coordinates are in picture orientation: X to the right, Y DOWN, origin at the picture's top-left
corner (pixel x um_per_px), exactly as ImageJ shows them. Pixels appear only when a picture is read
or an ImageJ ROI / Retistruct folder is written (see units.py). Saved as geometry.json.

Tears are stored as three points (apex, then the two rim points), not as indices, so they survive
re-sampling of the outline; they are snapped to the nearest outline point when used.
"""
from __future__ import annotations

import json
import os

import numpy as np


def polygon_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _seg_cross(p1, p2, p3, p4):
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def self_crossings(P):
    """List of (i, j) edge pairs that cross; edge k joins P[k] and P[k+1] (closing edge included).
    Vectorised in blocks, so outlines of thousands of points are checked in well under a second."""
    P = np.asarray(P, float)
    n = len(P)
    if n < 4:
        return []
    A, B = P, np.roll(P, -1, axis=0)
    lo, hi = np.minimum(A, B), np.maximum(A, B)

    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    out = []
    step = max(1, 2_000_000 // n)
    for s in range(0, n, step):
        I = np.arange(s, min(n, s + step))
        # bounding boxes first
        ov = ((lo[I, None, 0] <= hi[None, :, 0]) & (hi[I, None, 0] >= lo[None, :, 0]) &
              (lo[I, None, 1] <= hi[None, :, 1]) & (hi[I, None, 1] >= lo[None, :, 1]))
        J = np.arange(n)[None, :]
        ov &= J >= I[:, None] + 2
        ov &= ~((I[:, None] == 0) & (J == n - 1))
        ii, jj = np.nonzero(ov)
        if not len(ii):
            continue
        ii = I[ii]
        a, b, c, d = A[ii], B[ii], A[jj], B[jj]
        d1, d2, d3, d4 = orient(c, d, a), orient(c, d, b), orient(a, b, c), orient(a, b, d)
        hit = (d1 * d2 < 0) & (d3 * d4 < 0)
        out.extend(zip(ii[hit].tolist(), jj[hit].tolist()))
    out.sort()
    return out


def untangle(P, max_iter=200):
    """Remove self-crossings by 2-opt: for crossing edges (i,i+1) and (j,j+1), reverse P[i+1..j].
    Keeps every point (and so the area), unlike dropping a loop. Returns (new P, number of fixes)."""
    P = np.asarray(P, float).copy()
    fixes = 0
    for _ in range(max_iter):
        c = self_crossings(P)
        if not c:
            break
        i, j = c[0]
        P[i + 1:j + 1] = P[i + 1:j + 1][::-1]
        fixes += 1
    return P, fixes


class Geometry:
    def __init__(self, outline_um=None, image_size_um=None):
        self.outline = np.zeros((0, 2)) if outline_um is None else np.asarray(outline_um, float).reshape(-1, 2)
        self.image_size_um = image_size_um      # (width, height) of the picture in um, or None
        self.od = None                          # {"x", "y", "r"} in um
        self.dorsal = None                      # (x, y) um, on or near the outline
        self.nasal = None                       # used only when no dorsal mark (Retistruct iN)
        self.tears = []                         # [{"apex": (x,y), "a": (x,y), "b": (x,y)}]
        self.sources = {}
        self.flip_offset_um = None              # Y that an imported Retistruct folder was flipped about, if known

    # ---- derived
    def area_mm2(self):
        return polygon_area(self.outline) / 1e6 if len(self.outline) >= 3 else 0.0

    def snap(self, pt):
        """Index of the outline point nearest to pt."""
        d = np.sum((self.outline - np.asarray(pt, float)) ** 2, axis=1)
        return int(np.argmin(d))

    def tear_indices(self):
        return [(self.snap(t["apex"]), self.snap(t["a"]), self.snap(t["b"])) for t in self.tears]

    def tear_arc(self, k):
        """Outline indices covered by tear k: the run from one rim point to the other that holds the apex."""
        n = len(self.outline)
        apex, a, b = self.tear_indices()[k]
        fwd = [(a + i) % n for i in range((b - a) % n + 1)]
        return fwd if apex in fwd else [(b + i) % n for i in range((a - b) % n + 1)]

    def tear_problems(self):
        """Retistruct's rules: a tear may sit wholly inside one side of another tear (a tear in a flap),
        but may not otherwise touch the inside of another tear (it may share its rim points)."""
        out = []
        idx = self.tear_indices()
        halves = []
        for k, (apex, a, b) in enumerate(idx):
            arc = self.tear_arc(k)
            i = arc.index(apex)
            halves.append((set(arc[:i + 1]), set(arc[i:]), set(arc) - {a, b}))
            if len({apex, a, b}) < 3:
                out.append("Tear %d has two points on the same outline point." % (k + 1))
        for j, pts in enumerate(idx):
            for k in range(len(idx)):
                if k == j:
                    continue
                h1, h2, inner = halves[k]
                if all(p in h1 for p in pts) or all(p in h2 for p in pts):
                    continue
                if any(p in inner for p in pts) and "Tear %d overlaps with tear %d." % (k + 1, j + 1) not in out:
                    out.append("Tear %d overlaps with tear %d." % (j + 1, k + 1))
        return out

    def contains(self, xy):
        from matplotlib.path import Path
        return Path(self.outline).contains_points(np.asarray(xy, float).reshape(-1, 2))

    def flip_y_offset(self):
        """The Y Retistruct flips about: picture height if known, else the outline's max Y."""
        if self.image_size_um is not None:
            return float(self.image_size_um[1])
        if self.flip_offset_um is not None:
            return float(self.flip_offset_um)
        return float(np.max(self.outline[:, 1]))

    def check(self):
        """Plain-words problems with this geometry (empty list = fine)."""
        out = []
        if len(self.outline) < 4:
            out.append("The outline has fewer than 4 points.")
            return out
        c = self_crossings(self.outline)
        if c:
            out.append("The outline crosses itself %d time(s); use Untangle." % len(c))
        if self.od is not None and not self.contains([[self.od["x"], self.od["y"]]])[0]:
            out.append("The optic disc is outside the outline.")
        out.extend(self.tear_problems())
        if self.dorsal is None and self.nasal is None:
            out.append("No dorsal (or nasal) mark yet: reconstruction needs one.")
        return out

    # ---- file
    def to_dict(self):
        return {"outline_um": np.round(self.outline, 4).tolist(),
                "image_size_um": list(self.image_size_um) if self.image_size_um is not None else None,
                "od": self.od, "dorsal": list(self.dorsal) if self.dorsal is not None else None,
                "nasal": list(self.nasal) if self.nasal is not None else None,
                "tears": [{k: list(map(float, v)) for k, v in t.items()} for t in self.tears],
                "flip_offset_um": self.flip_offset_um, "sources": self.sources}

    @classmethod
    def from_dict(cls, d):
        g = cls(d.get("outline_um"), tuple(d["image_size_um"]) if d.get("image_size_um") else None)
        g.od = d.get("od")
        g.dorsal = tuple(d["dorsal"]) if d.get("dorsal") else None
        g.nasal = tuple(d["nasal"]) if d.get("nasal") else None
        g.tears = [{k: tuple(v) for k, v in t.items()} for t in d.get("tears", [])]
        g.sources = d.get("sources", {})
        g.flip_offset_um = d.get("flip_offset_um")
        return g

    def save(self, path):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
