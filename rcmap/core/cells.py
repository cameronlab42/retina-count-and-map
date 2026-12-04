"""The cell table: one row per cell, every count of a retina in one table (cells.csv).

Positions are micrometres in picture orientation (Y down). Columns that do not apply stay empty.
Kept as a dict of numpy arrays (no pandas needed); written as plain CSV that opens in Excel, R and Prism.
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np

# name, kind ('s' text, 'f' number, 'i' integer, 'b' true/false)
COLUMNS = [
    ("cell_id", "i"), ("count", "s"), ("x_um", "f"), ("y_um", "f"), ("z_slice", "f"),
    ("area_um2", "f"), ("diameter_um", "f"), ("roundness", "f"), ("mean_grey", "f"),
    ("source", "s"), ("review", "s"), ("region_group", "f"), ("inside_outline", "b"),
    ("phi_deg", "f"), ("lambda_deg", "f"), ("ecc_um", "f"), ("azimuth_deg", "f"),
    ("vis_az", "f"), ("vis_el", "f"),
]
KIND = dict(COLUMNS)
NAMES = [c for c, _ in COLUMNS]


def _empty(kind, n):
    if kind == "s":
        return np.full(n, "", dtype=object)
    if kind == "b":
        return np.zeros(n, bool)
    if kind == "i":
        return np.zeros(n, np.int64)
    return np.full(n, np.nan)


class CellTable:
    def __init__(self, n=0):
        self.c = {name: _empty(k, n) for name, k in COLUMNS}
        self.extra = []    # extra numeric columns, e.g. grey_<channel>

    def __len__(self):
        return len(self.c["cell_id"])

    def __getitem__(self, k):
        return self.c[k]

    def add_column(self, name):
        if name not in self.c:
            self.c[name] = np.full(len(self), np.nan)
            self.extra.append(name)

    @classmethod
    def from_points(cls, count, xy_um, **cols):
        xy = np.asarray(xy_um, float).reshape(-1, 2)
        t = cls(len(xy))
        t.c["count"][:] = count
        t.c["x_um"], t.c["y_um"] = xy[:, 0].copy(), xy[:, 1].copy()
        t.c["source"][:] = cols.pop("source", "imported")
        t.c["review"][:] = cols.pop("review", "kept")
        for k, v in cols.items():
            if k not in t.c:
                t.add_column(k)
            t.c[k] = np.asarray(v).copy() if np.ndim(v) else np.full(len(xy), v)
        return t

    def concat(self, other):
        out = CellTable(0)
        for name in set(self.extra) | set(other.extra):
            out.add_column(name)
        for k in out.c:
            a = self.c.get(k, _empty(KIND.get(k, "f"), len(self)))
            b = other.c.get(k, _empty(KIND.get(k, "f"), len(other)))
            out.c[k] = np.concatenate([a, b])
        out.renumber()
        return out

    def subset(self, mask):
        out = CellTable(0)
        for name in self.extra:
            out.add_column(name)
        out.c = {k: v[mask].copy() for k, v in self.c.items()}
        out.renumber()
        return out

    def replace_count(self, name, other):
        """This table with every row of count `name` replaced by the rows of `other`."""
        keep = self.subset(self.c["count"] != name) if len(self) else CellTable(0)
        if not len(other):
            return keep
        return keep.concat(other) if len(keep) else other

    def renumber(self):
        self.c["cell_id"] = np.arange(1, len(self) + 1, dtype=np.int64)

    def counts(self):
        seen = []
        for v in self.c["count"]:
            if v not in seen:
                seen.append(v)
        return seen

    def select(self, count=None, kept_only=True):
        m = np.ones(len(self), bool)
        if count is not None:
            m &= self.c["count"] == count
        if kept_only:
            m &= np.isin(self.c["review"], ["kept", "added", "unreviewed", ""])
        return m

    def xy(self, mask=None):
        m = slice(None) if mask is None else mask
        return np.c_[self.c["x_um"][m], self.c["y_um"][m]]

    # ---- CSV
    def write_csv(self, path, header_lines=()):
        cols = NAMES + self.extra
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            for h in header_lines:
                fh.write("# %s\n" % h)
            w = csv.writer(fh)
            w.writerow(cols)
            arrs = [self.c[k] for k in cols]
            kinds = [KIND.get(k, "f") for k in cols]
            for i in range(len(self)):
                row = []
                for a, k in zip(arrs, kinds):
                    v = a[i]
                    if k == "f":
                        row.append("" if not np.isfinite(v) else ("%.4f" % v).rstrip("0").rstrip("."))
                    elif k == "b":
                        row.append("TRUE" if v else "FALSE")
                    else:
                        row.append(str(v))
                w.writerow(row)
        os.replace(tmp, path)

    @classmethod
    def read_csv(cls, path):
        with open(path, newline="", encoding="utf-8") as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        rows = list(csv.reader(lines))
        hdr, body = rows[0], rows[1:]
        t = cls(len(body))
        for j, name in enumerate(hdr):
            kind = KIND.get(name, "f")
            if name not in t.c:
                t.add_column(name)
            col = [r[j] if j < len(r) else "" for r in body]
            if kind == "s":
                t.c[name] = np.array(col, dtype=object)
            elif kind == "b":
                t.c[name] = np.array([v.strip().upper() == "TRUE" for v in col], bool)
            elif kind == "i":
                t.c[name] = np.array([int(v) if v else 0 for v in col], np.int64)
            else:
                t.c[name] = np.array([float(v) if v not in ("", "NA") else math.nan for v in col])
        return t
