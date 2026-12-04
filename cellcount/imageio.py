"""Reading large TIFFs without loading them whole, and the tiled pyramid cache.

Every image/channel gets a cache folder holding
  L0.npy            full-resolution plane (only when the TIFF cannot be memory-mapped)
  L1.npy, L2.npy..  2x, 4x ... reductions (for fast zoomed-out display)
All arrays are numpy memmaps, so only the part on screen is ever read from disk.
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np

from . import formats, stack

STRIP = 2048  # rows handled at a time when building caches


class ImageError(Exception):
    pass


def _um_per_px(tif):
    """Pixel width in µm from OME or ImageJ/TIFF tags, or None."""
    try:
        if tif.is_ome and tif.ome_metadata:
            m = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', tif.ome_metadata)
            if m:
                v = float(m.group(1))
                u = re.search(r'PhysicalSizeXUnit="([^"]+)"', tif.ome_metadata)
                unit = u.group(1) if u else "µm"
                f = {"nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}.get(unit, 1.0)
                if v > 0:
                    return v * f
    except Exception:
        pass
    try:
        page = tif.pages[0]
        xr = page.tags.get("XResolution")
        if xr is None:
            return None
        num, den = xr.value
        if not num or not den:
            return None
        ppu = num / den  # pixels per unit
        unit = None
        ij = tif.imagej_metadata or {}
        if "unit" in ij:
            unit = str(ij["unit"]).lower()
        if unit in ("micron", "um", "µm", "\\u00b5m", "microns"):
            return 1.0 / ppu
        if unit == "nm":
            return 1e-3 / ppu
        if unit == "mm":
            return 1e3 / ppu
        if unit in ("cm",):
            return 1e4 / ppu
        if unit in ("inch",):
            return 25400.0 / ppu
        if unit in ("pixel", "pixels"):
            return None
        ru = page.tags.get("ResolutionUnit")
        ruv = int(ru.value) if ru is not None else 1
        if ruv == 3:
            return 1e4 / ppu
        if ruv == 2 and ppu > 1000:  # dpi that is clearly a microscope scale
            return 25400.0 / ppu
    except Exception:
        pass
    return None


def is_tiff(path):
    return formats.ext(path) in (".tif", ".tiff") and formats.split(path)[1] is None


def inspect(path):
    """Return dict(shape=(H, W), n_channels, dtype, um_per_px, axes, names, n_other, n_z, z_um).
    n_other / n_z: planes per channel (z-slices, time points) that are combined into one picture."""
    if not is_tiff(path):
        try:
            rd = formats.open_reader(path)
        except formats.FormatError as e:
            raise ImageError(str(e))
        try:
            return rd.info()
        finally:
            rd.close()
    import tifffile
    try:
        with tifffile.TiffFile(path) as tif:
            s = tif.series[0]
            axes = s.axes
            shape = s.shape
            ax = {a: n for a, n in zip(axes, shape)}
            H, W = ax.get("Y"), ax.get("X")
            if H is None or W is None:
                raise ImageError("This TIFF has no image plane I can read (axes %s)." % axes)
            nc = ax.get("C", ax.get("S", 1))
            other = 1
            for a, n in ax.items():
                if a not in "YXCS":
                    other *= n
            names = []
            ij = tif.imagej_metadata or {}
            labels = ij.get("Labels")
            if labels and "C" in ax and len(labels) >= nc:
                names = [str(x) for x in labels[:nc]]
            zum = None
            try:
                if ij.get("spacing"):
                    zum = float(ij["spacing"])
                elif tif.is_ome and tif.ome_metadata:
                    m = re.search(r'PhysicalSizeZ="([0-9.eE+-]+)"', tif.ome_metadata)
                    zum = float(m.group(1)) if m else None
            except Exception:
                zum = None
            return dict(shape=(int(H), int(W)), n_channels=int(nc), dtype=str(s.dtype),
                        um_per_px=_um_per_px(tif), axes=axes, names=names, n_other=int(other),
                        n_z=int(other), z_um=zum, kind="TIFF", label=None)
    except ImageError:
        raise
    except Exception as e:
        raise ImageError("Could not read %s as a TIFF: %s" % (os.path.basename(path), e))


def _plane_iter(tif, channel):
    """Yield 2-D planes of one channel (all Z/T positions), one at a time."""
    s = tif.series[0]
    axes, shape = s.axes, s.shape
    if "S" in axes:  # RGB: samples stored inside each page
        si = axes.index("S")
        lead = [n for a, n in zip(axes, shape) if a not in "YXS"]
        npl = int(np.prod(lead)) if lead else 1
        for i in range(npl):
            a = s.pages[i].asarray()
            if a.ndim == 3:
                a = a[..., channel] if a.shape[-1] <= 4 else a[channel]
            yield a
        return
    lead_axes = [a for a in axes if a not in "YX"]
    lead_shape = [n for a, n in zip(axes, shape) if a not in "YX"]
    npl = int(np.prod(lead_shape)) if lead_shape else 1
    for i in range(npl):
        idx = np.unravel_index(i, lead_shape) if lead_shape else ()
        if "C" in lead_axes and idx[lead_axes.index("C")] != channel:
            continue
        page = s.pages[i]
        if page is None:
            continue
        yield page.asarray()


def _reduce2(a):
    """Halve an array by averaging 2x2 blocks (odd edge dropped)."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    a = a[:h, :w]
    if a.dtype == np.uint8:
        s = (a[0::2, 0::2].astype(np.uint16) + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2] + 2) >> 2
    else:
        s = (a[0::2, 0::2].astype(np.float64) + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]) / 4.0
    return s.astype(a.dtype)


class ImageSource:
    """One channel of one image as a pyramid of memory-mapped arrays."""

    def __init__(self, path, channel=0, cache_dir=None, progress=None):
        import tifffile
        self.path = path
        self.channel = channel
        self.info = inspect(path)
        self.um_per_px = self.info["um_per_px"]
        base = default_project_dir(path)
        if cache_dir is None:
            cache_dir = os.path.join(base, "cache", "c%d" % channel)
        st = os.stat(formats.real_path(path))
        stamp = dict(size=st.st_size, mtime=int(st.st_mtime))
        # how a z-stack is made flat ('' = maximum projection, the stamp of older caches)
        self.sig = stack.signature(base, self.info.get("n_z", self.info.get("n_other", 1)))
        if self.sig:   # each way of flattening has its own cache, so nothing in use is overwritten
            stamp["stack"] = self.sig
            cache_dir = cache_dir.rstrip("/\\") + "_" + self.sig
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        meta_path = os.path.join(cache_dir, "cache.json")
        use_reader = self.sig or not is_tiff(path)
        meta = None
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                if meta.get("stamp") != stamp:
                    meta = None
            except Exception:
                meta = None
        say = progress or (lambda *_: None)
        self.levels = []
        direct = None
        try:  # a single uncompressed plane can be mapped straight from the TIFF
            if not use_reader and self.info["n_channels"] == 1 and self.info["n_other"] == 1:
                direct = tifffile.memmap(path, mode="r")
                if direct.ndim != 2:
                    direct = None
        except Exception:
            direct = None
        l0 = os.path.join(cache_dir, "L0.npy")
        if direct is not None:
            self.levels.append(direct)
        else:
            if (meta is None or not os.path.exists(l0)) and use_reader:
                say("Reading the image (first time only)...", 0.0)
                rd = formats.open_reader(path)
                try:
                    if channel >= rd.n_c:
                        raise ImageError("Channel %d was not found in this image." % (channel + 1))
                    stack.build_plane(rd, base, channel, l0, say)
                finally:
                    rd.close()
                meta = None
            elif meta is None or not os.path.exists(l0):
                say("Reading the image (first time only)...", 0.0)
                with tifffile.TiffFile(path) as tif:
                    out = None
                    for pl in _plane_iter(tif, channel):
                        if out is None:
                            out = np.lib.format.open_memmap(l0 + ".tmp", mode="w+", dtype=pl.dtype, shape=pl.shape)
                            out[:] = pl
                        else:  # maximum projection over Z / time
                            for r in range(0, pl.shape[0], STRIP):
                                np.maximum(out[r:r + STRIP], pl[r:r + STRIP], out=out[r:r + STRIP])
                    if out is None:
                        raise ImageError("Channel %d was not found in this image." % (channel + 1))
                    out.flush()
                    del out
                os.replace(l0 + ".tmp", l0)
                meta = None
            self.levels.append(np.load(l0, mmap_mode="r"))
        # reductions
        k = 1
        while min(self.levels[-1].shape) > 1024:
            p = os.path.join(cache_dir, "L%d.npy" % k)
            if meta is None or not os.path.exists(p):
                say("Building the zoom levels (first time only)...", min(0.9, 0.3 + 0.2 * k))
                src = self.levels[-1]
                h2, w2 = src.shape[0] // 2, src.shape[1] // 2
                out = np.lib.format.open_memmap(p + ".tmp", mode="w+", dtype=src.dtype, shape=(h2, w2))
                for r in range(0, h2, STRIP // 2):
                    r1 = min(h2, r + STRIP // 2)
                    out[r:r1] = _reduce2(np.asarray(src[2 * r:2 * r1]))
                out.flush()
                del out
                os.replace(p + ".tmp", p)
            self.levels.append(np.load(p, mmap_mode="r"))
            k += 1
        with open(meta_path, "w") as f:
            json.dump(dict(stamp=stamp, levels=len(self.levels)), f)
        self._tidy_old_caches()
        self.shape = self.levels[0].shape
        self.dtype = self.levels[0].dtype
        self._range = None
        say("", 1.0)

    def _tidy_old_caches(self):
        """Remove caches of earlier layer settings of this channel (best effort; a file still open
        elsewhere is simply left)."""
        import shutil
        d, me = os.path.split(self.cache_dir.rstrip("/\\"))
        root = me.split("_layer-")[0]
        try:
            for n in os.listdir(d):
                if n != me and n.startswith(root + "_layer-"):
                    shutil.rmtree(os.path.join(d, n), ignore_errors=True)
        except OSError:
            pass

    @property
    def height(self):
        return self.shape[0]

    @property
    def width(self):
        return self.shape[1]

    def display_range(self):
        """Robust (low, high) grey values for display, from the smallest level."""
        if self._range is None:
            a = np.asarray(self.levels[-1])
            nz = a[a > 0]
            if nz.size < 100:
                nz = a.ravel()
            lo = float(np.percentile(nz, 0.5))
            hi = float(np.percentile(nz, 99.95))
            if hi <= lo:
                hi = lo + 1
            self._range = (lo, hi)
        return self._range

    def level_for(self, scale):
        """Pyramid level to use when one screen pixel covers 1/scale image pixels."""
        if scale >= 1:
            return 0
        k = int(math.floor(math.log2(1.0 / scale) + 1e-9))
        return max(0, min(len(self.levels) - 1, k))

    def read(self, level, y0, y1, x0, x1):
        """Crop of a level (coordinates in that level's pixels, clipped)."""
        a = self.levels[level]
        y0, x0 = max(0, int(y0)), max(0, int(x0))
        y1, x1 = min(a.shape[0], int(y1)), min(a.shape[1], int(x1))
        if y1 <= y0 or x1 <= x0:
            return np.zeros((0, 0), a.dtype)
        return np.asarray(a[y0:y1, x0:x1])

    def resampled(self, um_per_px_out, path, progress=None):
        """The whole plane resampled (area-averaged) to a given pixel size, as a float32
        memmap saved at `path`. Used as the model's working image."""
        from PIL import Image
        s = um_per_px_out / self.um_per_px  # input px per output px
        H, W = self.shape
        if s <= 1.0001:
            s = 1.0
        oh, ow = max(1, int(round(H / s))), max(1, int(round(W / s)))
        sy, sx = H / oh, W / ow
        # start from a pyramid level that is still finer than the target
        lvl = 0
        while lvl + 1 < len(self.levels) and (2 ** (lvl + 1)) <= min(sy, sx) / 1.5:
            lvl += 1
        src = self.levels[lvl]
        f = 2 ** lvl
        out = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float32, shape=(oh, ow))
        step = 1024
        for a in range(0, oh, step):
            b = min(oh, a + step)
            ya, yb = a * sy / f, b * sy / f
            i0, i1 = int(math.floor(ya)), min(src.shape[0], int(math.ceil(yb)) + 1)
            blk = np.asarray(src[i0:i1], dtype=np.float32)
            im = Image.fromarray(blk, mode="F")
            box = (0.0, ya - i0, min(float(src.shape[1]), ow * sx / f), min(float(blk.shape[0]), yb - i0))
            res = im.resize((ow, b - a), resample=Image.BOX if s > 1 else Image.BILINEAR, box=box)
            out[a:b] = np.asarray(res, dtype=np.float32)
            if progress:
                progress("Preparing the image for the model...", b / oh)
        out.flush()
        del out
        os.replace(path + ".tmp", path)
        return np.load(path, mmap_mode="r"), (sy * self.um_per_px, sx * self.um_per_px)


def default_project_dir(path):
    d = os.path.dirname(os.path.abspath(formats.real_path(path)))
    return os.path.join(d, formats.stem(path) + "_cellcount_regions")
