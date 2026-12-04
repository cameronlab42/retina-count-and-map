"""One retina = one folder (<image>_retina/) holding the profile, geometry, cells and retina-level style.

    retina.json     profile          geometry.json   outline, OD, dorsal, tears (um, Y down)
    cells.csv       every cell        style.json      this retina's Style overrides
    counts/         per-count working files (CellCount)   reconstruction/   results/
"""
from __future__ import annotations

import os

from .cells import CellTable
from .geometry import Geometry
from .profile import RetinaProfile
from .style import Style


def default_folder(image_path):
    d, b = os.path.split(os.path.abspath(image_path))
    return os.path.join(d, os.path.splitext(b)[0] + "_retina")


class RetinaProject:
    def __init__(self, folder, profile=None, geometry=None, cells=None, style=None):
        self.folder = folder
        self.profile = profile or RetinaProfile(name=os.path.basename(folder).replace("_retina", ""))
        self.geometry = geometry or Geometry()
        self.cells = cells if cells is not None else CellTable(0)
        self.style = style or Style.with_app_defaults()

    def path(self, *p):
        return os.path.join(self.folder, *p)

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        for sub in ("counts", "reconstruction", "results"):
            os.makedirs(self.path(sub), exist_ok=True)
        self.profile.save(self.path("retina.json"))
        self.geometry.save(self.path("geometry.json"))
        from .. import __version__
        self.cells.write_csv(self.path("cells.csv"), header_lines=[
            "Retina Count and Map %s; positions in micrometres, picture orientation (Y down)" % __version__])
        self.style.save_layer("retina", self.path("style.json"))

    @classmethod
    def load(cls, folder):
        prof = RetinaProfile.load(os.path.join(folder, "retina.json"))
        geo = Geometry.load(os.path.join(folder, "geometry.json"))
        cf = os.path.join(folder, "cells.csv")
        cells = CellTable.read_csv(cf) if os.path.exists(cf) else CellTable(0)
        st = Style.with_app_defaults()
        sf = os.path.join(folder, "style.json")
        if os.path.exists(sf):
            st.load_layer("retina", sf)
        return cls(folder, prof, geo, cells, st)

    @classmethod
    def from_import(cls, folder, parts):
        prof, geo, cells, report = parts
        p = cls(folder, prof, geo, cells)
        p.import_report = list(report)
        return p

    def status(self):
        """Step status for the left rail: 'done', 'todo' or 'stale' per step, with a reason."""
        g, pr = self.geometry, self.profile
        out = {}
        problems = g.check() if len(g.outline) else ["No outline yet."]
        out["retina"] = ("done" if not problems and pr.um_per_px else "todo", "; ".join(problems))
        out["count"] = ("done" if len(self.cells) else "todo", "%d cells in %d counts" % (len(self.cells), len(self.cells.counts())))
        has_rec = os.path.exists(self.path("reconstruction", "reconstruction.npz"))
        if has_rec:
            import json
            from .recon import fingerprint
            try:
                with open(self.path("reconstruction", "reconstruction.json"), encoding="utf-8") as fh:
                    fp = json.load(fh).get("fingerprint")
            except (OSError, ValueError):
                fp = None
            ok = fp == fingerprint(self.profile, self.geometry)
            out["reconstruct"] = ("done", "") if ok else ("stale", "Out of date: the outline, tears or rim angle changed.")
            out["explore"] = ("done" if len(self.cells) else "todo", "")
        else:
            out["reconstruct"] = ("todo", "")
        return out
