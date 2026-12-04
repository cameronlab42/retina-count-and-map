"""Looking at single z-slices of a stack while counting (the outline and the cells stay 2-D).

A SliceSource looks like an imageio.ImageSource to the viewer (shape, levels, level_for,
display_range), but its levels read straight from the file, only the part on screen and only at the
zoom needed. When zoomed far out it uses the small preview stack made by the z-stack window, if there
is one. Nothing is written to disk.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import stack


class SliceLevel:
    """One zoom level (k image pixels per level pixel) of one slice, sliced like an array."""

    def __init__(self, view, c, z, k):
        self.v, self.c, self.z, self.k = view, c, z, k
        H, W = view.rd.H, view.rd.W
        self.shape = (-(-H // k), -(-W // k))
        self._last = (None, None)

    def __getitem__(self, idx):
        ys, xs = idx
        a0, a1, st = ys.indices(self.shape[0])
        b0, b1, st2 = xs.indices(self.shape[1])
        key = (a0, a1, st, b0, b1, st2)
        if self._last[0] == key:
            return self._last[1]
        k, rd = self.k, self.v.rd
        ny, nx = len(range(a0, a1, st)), len(range(b0, b1, st2))
        step = k * st
        pv = self.v.preview(self.c)
        if pv is not None and step >= self.v.fp:      # far out: the small preview stack is enough
            iy = np.minimum((a0 * k + np.arange(ny) * step) // self.v.fp, pv.shape[1] - 1)
            ix = np.minimum((b0 * k + np.arange(nx) * k * st2) // self.v.fp, pv.shape[2] - 1)
            out = np.asarray(pv[self.z])[np.ix_(iy, ix)]
        else:
            y0, x0 = a0 * k, b0 * k
            y1, x1 = min(rd.H, y0 + (ny - 1) * step + 1), min(rd.W, x0 + (nx - 1) * k * st2 + 1)
            out = rd.region(self.c, self.z, y0, y1, x0, x1, step)
            if out.shape != (ny, nx):
                o = np.zeros((ny, nx), out.dtype)
                o[:min(ny, out.shape[0]), :min(nx, out.shape[1])] = out[:ny, :nx]
                out = o
        self._last = (key, out)
        return out


class SliceView:
    """The open file, for slices. One per open image; close() when the image is closed."""

    def __init__(self, proj):
        from . import formats
        self.proj = proj
        self.rd = formats.open_reader(proj.image_path)
        self.n_z = self.rd.n_z
        self.fp = stack.preview_factor(self.rd)
        self.z_um = stack.z_step(self.rd, stack.load_cfg(proj.base))
        self._src = {}
        self._pv = {}

    def preview(self, c):
        if c not in self._pv:
            p = stack.preview_path(self.proj.base, c)
            a = None
            if os.path.exists(p):
                try:
                    a = np.load(p, mmap_mode="r")
                    if a.shape[0] != self.n_z:
                        a = None
                except Exception:
                    a = None
            self._pv[c] = a
        return self._pv[c]

    def source(self, flat, z):
        """The slice z of the channel of `flat` (an ImageSource), as a source for the viewer."""
        key = (flat.channel, z)
        if key not in self._src:
            if len(self._src) > 24:
                self._src.clear()
            self._src[key] = SliceSource(self, flat, z)
        return self._src[key]

    def close(self):
        self._src.clear()
        self._pv.clear()
        try:
            self.rd.close()
        except Exception:
            pass


class SliceSource:
    def __init__(self, view, flat, z):
        self.flat, self.z = flat, z
        self.channel = flat.channel
        self.shape = flat.shape
        self.dtype = flat.dtype
        self.info = flat.info
        self.levels = [SliceLevel(view, flat.channel, z, 2 ** i) for i in range(len(flat.levels))]

    @property
    def width(self):
        return self.shape[1]

    @property
    def height(self):
        return self.shape[0]

    @property
    def um_per_px(self):
        return self.flat.um_per_px

    def level_for(self, scale):
        return self.flat.level_for(scale)

    def display_range(self):
        return self.flat.display_range()

    def read(self, level, y0, y1, x0, x1):
        return self.levels[level][int(y0):int(y1), int(x0):int(x1)]
