"""What the Reconstruct and Explore steps share: the reconstruction turned for the current marks, the
cells as groups, the picture, the optic disc, and adding or removing a group (e.g. co-localised cells)."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore

from ..core import recon as RC
from .plot import count_colours

ROI_COLOURS = ["red", "lime", "cyan", "magenta", "yellow", "orange", "white", "blue", "black", "grey", "purple",
               "brown", "pink", "green"]


class MapContext(QtCore.QObject):
    cellsChanged = QtCore.Signal(str)     # a count was added or removed here
    reconChanged = QtCore.Signal()

    def __init__(self, channels_fn):
        super().__init__()
        self.channels_fn = channels_fn
        self.project = None
        self.recon = None
        self._rec = None
        self._rec_key = None
        self._img = None
        self._img_key = None

    def set_project(self, p):
        self.project = p
        self.recon = RC.Reconstructed.load(p.folder) if p else None
        self._rec_key = None
        self._img_key = None

    def set_recon(self, r):
        self.recon = r
        self._rec_key = None
        self.reconChanged.emit()

    # ---------------------------------------------------------------- reconstruction with cells
    def key(self):
        p = self.project
        g = p.geometry
        return (id(p.cells), len(p.cells), getattr(p, "cells_version", 0),
                tuple(g.dorsal) if g.dorsal is not None else None, tuple(g.nasal) if g.nasal is not None else None,
                p.profile.eye, bool(p.profile.mirror_dv), bool(p.profile.mirror_lr), p.profile.rim_full_deg,
                tuple(sorted(self.colours().items())), id(self.recon),
                (g.od["x"], g.od["y"]) if g.od is not None else None)

    def rec(self):
        if self.project is None or self.recon is None:
            return None
        k = self.key()
        if k != self._rec_key:
            r = self.recon.oriented(self.project, colours=self.colours())
            rf = self.project.profile.rim_full_deg
            r.phi0_full = math.radians(float(rf) - 90) if rf else None
            self._rec, self._rec_key = r, k
        return self._rec

    def colours(self):
        return count_colours(self.project)

    def set_colour(self, name, col):
        pr = self.project.profile
        for c in pr.counts:
            if c["name"] == name:
                c["colour"] = col
                return
        pr.counts.append({"name": name, "channel": None, "colour": col})

    def names(self):
        return self.project.cells.counts() if self.project else []

    def od(self, rec=None):
        rec = rec or self.rec()
        if rec is None or getattr(rec, "od_flat", None) is None:
            return None
        from retinamap import visual as VIS
        try:
            return VIS.od_retina(rec, np.array([rec.od_flat]))
        except Exception:
            return None

    # ---------------------------------------------------------------- the picture
    def img(self):
        chans = self.channels_fn() or []
        if not chans:
            return None
        k = tuple((c.name, c.colour, c.visible, round(c.lo, 3), round(c.hi, 3), c.gamma) for c in chans) + (id(chans[0].src),)
        if k != self._img_key:
            from .pictures import overview_rgb
            try:
                self._img = overview_rgb(chans)
            except Exception:
                self._img = None
            self._img_key = k
        return self._img

    # ---------------------------------------------------------------- groups made here
    def add_group(self, name, source, rows, colour):
        """New count `name` made of rows (indices into the cell table) of the existing cells."""
        p = self.project
        t = p.cells
        mask = np.zeros(len(t), bool)
        mask[np.asarray(rows, int)] = True
        sub = t.subset(mask)
        sub.c["count"] = np.array([name] * len(sub), dtype=object)
        if "source" in sub.c:
            sub.c["source"] = np.array([source] * len(sub), dtype=object)
        p.cells = t.replace_count(name, sub)
        p.cells.renumber()
        pr = p.profile
        if not any(c["name"] == name for c in pr.counts):
            pr.counts.append({"name": name, "channel": None, "colour": colour, "derived": source})
        p.cells_version = getattr(p, "cells_version", 0) + 1
        self.cellsChanged.emit(name)

    def remove_group(self, name):
        p = self.project
        t = p.cells
        p.cells = t.replace_count(name, t.subset(np.zeros(len(t), bool)))
        p.profile.counts = [c for c in p.profile.counts if c["name"] != name]
        p.cells_version = getattr(p, "cells_version", 0) + 1
        self.cellsChanged.emit(name)

    def derived(self, name):
        return any(c["name"] == name and c.get("derived") for c in self.project.profile.counts)

    def rows_of(self, name):
        """Cell-table rows of a count, in the order of the reconstruction's group."""
        t = self.project.cells
        return np.flatnonzero(t.select(name))


def save_figure(parent, draw, default_name, folder, w=8.0, h=6.7, dpi=300, bg="white"):
    """Ask where, then draw into a new figure of the given size and save it (PNG / PDF / SVG). The format of
    default_name's extension is offered first, and the file is written in the format its name ends with."""
    import os
    import matplotlib
    from matplotlib.figure import Figure
    from PySide6 import QtWidgets
    filters = {"png": "PNG (*.png)", "pdf": "PDF (*.pdf)", "svg": "SVG (*.svg)"}
    want = os.path.splitext(default_name)[1].lower().lstrip(".")
    order = ([want] if want in filters else []) + [k for k in ("png", "pdf", "svg") if k != want]
    path, chosen = QtWidgets.QFileDialog.getSaveFileName(parent, "Save figure", os.path.join(folder, default_name),
                                                         ";;".join(filters[k] for k in order), filters[order[0]])
    if not path:
        return None
    # macOS can add the filter's extension to a name that already has one ("x.svg.png"): keep the first
    stem, e2 = os.path.splitext(path)
    stem2, e1 = os.path.splitext(stem)
    if e1.lower().lstrip(".") in filters and e2.lower().lstrip(".") in filters and e1.lower() != e2.lower():
        path = stem
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext not in filters:
        ext = next((k for k, f in filters.items() if f == chosen), want if want in filters else "png")
        path += "." + ext
    with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig = Figure(figsize=(float(w), float(h)))
        draw(fig)
        fig.savefig(path, format=ext, dpi=int(dpi), transparent=(bg == "transparent"),
                    facecolor=None if bg == "transparent" else fig.get_facecolor())
    return path
