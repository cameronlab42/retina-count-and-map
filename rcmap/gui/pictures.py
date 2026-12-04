"""Pictures for the viewer: microscope files through CellCount's pyramids, and plain PNG/JPEG pictures
(RetinaMap's image.png, CellCount's pictures/) turned into the same kind of pyramid once.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .viewer import Channel


class ArraySource:
    """Same reading interface as cellcount.imageio.ImageSource, for a pyramid of .npy files."""

    def __init__(self, levels, um_per_px=None):
        self.levels = levels
        self.shape = levels[0].shape
        self.dtype = levels[0].dtype
        self.um_per_px = um_per_px
        self._range = None

    height = property(lambda self: self.shape[0])
    width = property(lambda self: self.shape[1])

    def display_range(self):
        if self._range is None:
            a = np.asarray(self.levels[-1])
            nz = a[a > 0]
            nz = nz if nz.size >= 100 else a.ravel()
            lo, hi = float(np.percentile(nz, 0.5)), float(np.percentile(nz, 99.95))
            self._range = (lo, hi if hi > lo else lo + 1)
        return self._range

    def level_for(self, scale):
        if scale >= 1:
            return 0
        k = int(math.floor(math.log2(1.0 / scale) + 1e-9))
        return max(0, min(len(self.levels) - 1, k))

    def read(self, level, y0, y1, x0, x1):
        a = self.levels[level]
        y0, x0 = max(0, int(y0)), max(0, int(x0))
        y1, x1 = min(a.shape[0], int(y1)), min(a.shape[1], int(x1))
        if y1 <= y0 or x1 <= x0:
            return np.zeros((0, 0), a.dtype)
        return np.asarray(a[y0:y1, x0:x1])


def _pyramid(plane_path, cache_dir, k):
    from cellcount.imageio import _reduce2
    levels = [np.load(plane_path, mmap_mode="r")]
    j = 1
    while min(levels[-1].shape) > 1024:
        p = os.path.join(cache_dir, "p%d_L%d.npy" % (k, j))
        if not os.path.exists(p):
            src = levels[-1]
            out = _reduce2(np.asarray(src))
            np.save(p + ".tmp.npy", out)
            os.replace(p + ".tmp.npy", p)
        levels.append(np.load(p, mmap_mode="r"))
        j += 1
    return levels


def png_channels(path, cache_dir, progress=None):
    """A PNG/JPEG as 1 (grey) or 3 (red, green, blue) channels, cached as .npy pyramids."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(path)
    stamp = {"file": os.path.abspath(path), "size": st.st_size, "mtime": int(st.st_mtime)}
    meta = os.path.join(cache_dir, "png.json")
    ok = False
    try:
        with open(meta) as fh:
            m = json.load(fh)
        ok = m.get("stamp") == stamp
        nch = m.get("n", 1)
    except (OSError, ValueError):
        pass
    if not ok:
        if progress:
            progress("Reading the picture (first time only)...", 0.1)
        with Image.open(path) as im:
            mode = im.mode
            if mode in ("RGBA", "P", "CMYK", "LA"):
                im = im.convert("RGB")
            a = np.asarray(im)
        if a.ndim == 2 or (a.ndim == 3 and np.all(a[..., 0] == a[..., 1]) and np.all(a[..., 1] == a[..., 2])):
            planes = [a if a.ndim == 2 else a[..., 0]]
        else:
            planes = [a[..., i] for i in range(3)]
        for f in os.listdir(cache_dir):
            if f.startswith("p") and f.endswith(".npy"):
                os.remove(os.path.join(cache_dir, f))
        for k, pl in enumerate(planes):
            np.save(os.path.join(cache_dir, "p%d_L0.npy" % k), np.ascontiguousarray(pl))
        nch = len(planes)
        with open(meta, "w") as fh:
            json.dump({"stamp": stamp, "n": nch}, fh)
    out = []
    names = ["Picture"] if nch == 1 else ["Red", "Green", "Blue"]
    cols = ["grey"] if nch == 1 else ["red", "green", "blue"]
    for k in range(nch):
        if progress:
            progress("Building the zoom levels (first time only)...", 0.3 + 0.6 * k / nch)
        src = ArraySource(_pyramid(os.path.join(cache_dir, "p%d_L0.npy" % k), cache_dir, k))
        ch = Channel(src, names[k], cols[k])
        if nch == 3:
            ch.lo, ch.hi = 0.0, 255.0      # an RGB picture already has its colours
        out.append(ch)
    return out


def cache_root_for(project, image_path):
    """Microscope pictures share CellCount's cache (<picture>_cellcount_regions/cache), which the Count
    step's engine uses too, so a picture is only ever turned into zoom levels once."""
    try:
        from cellcount.imageio import default_project_dir
        return os.path.join(default_project_dir(image_path), "cache")
    except Exception:
        return project.path("cache")


def open_picture(project, progress=None):
    """Channels for the project's picture, or (None, []) when it has none / it cannot be found.
    Looks at profile.image_path, then image.png in the folder it was imported from."""
    p = project.profile.image_path
    cand = [p] if p else []
    src = project.profile.sources.get("imported_from")
    if src and os.path.isdir(src):
        cand.append(os.path.join(src, "image.png"))
    for c in cand:
        if not c or not os.path.exists(c.split("::")[0]):
            continue
        if c.lower().endswith((".png", ".jpg", ".jpeg")):
            chans = png_channels(c, project.path("cache", "png"), progress)
            cols = project.style.layers["retina"].get("picture.colours") or []
            for ch, col in zip(chans, cols):
                ch.colour = col or ch.colour
            return c, chans
        from .viewer import load_channels
        info, chans = load_channels(c, cache_root_for(project, c), names=project.profile.channels or None,
                                    colours=project.style.layers["retina"].get("picture.colours"), progress=progress)
        return c, chans
    return None, []


def overview_rgb(channels, max_side=3000):
    """The picture as shown (visible channels, their colours and brightness) at a size for figures:
    (RGB uint8 array, full width px, full height px), or None when there is no picture."""
    from .viewer import _to_rgb
    if not channels:
        return None
    lv = channels[0].src.levels
    H, W = lv[0].shape[:2]
    k = 0
    while k + 1 < len(lv) and max(lv[k].shape[:2]) > max_side:
        k += 1
    h, w = lv[k].shape[:2]
    return _to_rgb(channels, k, 0, h, 0, w), W, H
