"""Readers for the microscope formats CellCount can open: TIFF, Zeiss .czi and Leica .lif.

Every reader gives the same small interface, so the rest of the app never needs to know the format:
  r.H, r.W, r.n_c, r.n_z, r.dtype, r.um_per_px, r.z_um, r.names
  r.rows(c, z, y0, y1)   -> rows y0:y1 (full width) of one channel at one z position
  r.small(c, z, f)       -> the whole plane reduced f times (block mean), for previews

Nothing is read until it is asked for, and only one plane (or a band of rows of it) is held at a time,
so stacks far bigger than the memory can be opened.

A file holding several images (a .lif project, a .czi with several scenes) is opened one image at a
time. Such an image is named by a "virtual path": "<file>::<image label>" (see split / join).
"""
from __future__ import annotations

import math
import os
import re

import numpy as np

SEP = "::"
STACK_EXT = (".czi", ".lif")
OPEN_EXT = (".tif", ".tiff", ".czi", ".lif")


class FormatError(Exception):
    pass


def split(path):
    """(real file, image label or None)."""
    s = str(path)
    i = s.rfind(SEP)
    if i > 0 and not os.path.exists(s):
        return s[:i], s[i + len(SEP):]
    return s, None


def join(real, label):
    return real if not label else "%s%s%s" % (real, SEP, label)


def real_path(path):
    return split(path)[0]


def _safe(s):
    s = re.sub(r'[\\/:*?"<>|]+', "_", str(s)).strip(" ._")
    return s or "image"


def stem(path):
    """File name without extension; with the image label for a multi-image file."""
    real, lab = split(path)
    s = os.path.splitext(os.path.basename(real))[0]
    return s + "_" + _safe(lab) if lab else s


def display_name(path):
    real, lab = split(path)
    b = os.path.basename(real)
    return "%s [%s]" % (b, lab) if lab else b


def ext(path):
    return os.path.splitext(real_path(path))[1].lower()


def _block_mean(a, f):
    """Mean of f x f blocks (edges padded by the edge mean)."""
    a = np.asarray(a, dtype=np.float32)
    if f <= 1:
        return a
    h, w = a.shape
    H, W = -(-h // f), -(-w // f)
    if h != H * f or w != W * f:
        b = np.empty((H * f, W * f), np.float32)
        b[:h, :w] = a
        b[h:, :w] = a[-1:, :]
        b[:, w:] = b[:, w - 1:w]
        a = b
    return a.reshape(H, f, W, f).mean(axis=(1, 3))


class Reader:
    """Base class. Subclasses fill the attributes and rows()."""
    H = W = 0
    n_c = 1
    n_z = 1
    dtype = np.dtype(np.uint8)
    um_per_px = None
    z_um = None
    names = ()
    kind = ""
    label = None

    def rows(self, c, z, y0, y1):
        raise NotImplementedError

    def small(self, c, z, f, step=2048):
        f = max(1, int(f))
        step = max(f, (step // f) * f)
        out = []
        for y0 in range(0, self.H, step):
            out.append(_block_mean(self.rows(c, z, y0, min(self.H, y0 + step)), f))
        return np.concatenate(out, axis=0)

    def region(self, c, z, y0, y1, x0, x1, step=1):
        """Pixels [y0:y1:step, x0:x1:step] of one channel at one z (for looking at single slices)."""
        return np.asarray(self.rows(c, z, y0, y1)[:, x0:x1:step][::step])

    def close(self):
        pass

    def info(self):
        return dict(shape=(int(self.H), int(self.W)), n_channels=int(self.n_c), dtype=str(np.dtype(self.dtype)),
                    um_per_px=self.um_per_px, axes=self.kind, names=list(self.names), n_other=int(self.n_z),
                    n_z=int(self.n_z), z_um=self.z_um, kind=self.kind, label=self.label)


# ----------------------------------------------------------------------------------------- TIFF
class TiffReader(Reader):
    kind = "TIFF"

    def __init__(self, path):
        import tifffile
        from . import imageio
        self.path = path
        self.tif = tifffile.TiffFile(path)
        s = self.tif.series[0]
        self.s = s
        axes, shape = s.axes, s.shape
        ax = {a: n for a, n in zip(axes, shape)}
        if "Y" not in ax or "X" not in ax:
            raise FormatError("This TIFF has no image plane I can read (axes %s)." % axes)
        self.H, self.W = int(ax["Y"]), int(ax["X"])
        self.rgb = "S" in axes
        self.n_c = int(ax.get("C", ax.get("S", 1)))
        self.dtype = np.dtype(s.dtype)
        self.um_per_px = imageio._um_per_px(self.tif)
        self.lead_axes = [a for a in axes if a not in "YXS"]
        self.lead_shape = [int(n) for a, n in zip(axes, shape) if a not in "YXS"]
        nz = 1
        for a, n in zip(self.lead_axes, self.lead_shape):
            if a != "C":
                nz *= n
        self.n_z = int(nz)
        self.z_um = None
        try:
            ij = self.tif.imagej_metadata or {}
            if ij.get("spacing"):
                self.z_um = float(ij["spacing"])
            elif self.tif.is_ome and self.tif.ome_metadata:
                m = re.search(r'PhysicalSizeZ="([0-9.eE+-]+)"', self.tif.ome_metadata)
                if m:
                    self.z_um = float(m.group(1))
        except Exception:
            pass
        self.names = []
        try:
            labels = (self.tif.imagej_metadata or {}).get("Labels")
            if labels and "C" in ax and len(labels) >= self.n_c:
                self.names = [str(x) for x in labels[:self.n_c]]
        except Exception:
            pass
        self._cache = (None, None)
        self.mm = None
        try:
            if self.n_c == 1 and self.n_z == 1:
                mm = tifffile.memmap(path, mode="r")
                if mm.ndim == 2:
                    self.mm = mm
        except Exception:
            self.mm = None

    def _page_index(self, c, z):
        """Page of channel c at the z-th (non-channel) position."""
        if self.rgb:
            return z
        idx, zi = [], z
        others = [n for a, n in zip(self.lead_axes, self.lead_shape) if a != "C"]
        sub = list(np.unravel_index(zi, others)) if others else []
        for a in self.lead_axes:
            idx.append(c if a == "C" else int(sub.pop(0)))
        return int(np.ravel_multi_index(idx, self.lead_shape)) if self.lead_shape else 0

    def lazy_plane(self, c, z):
        """The plane as an array that is read only where it is sliced: a memory map for an uncompressed
        page, else the decoded page (the last few are kept)."""
        if self.mm is not None:
            return self.mm
        key = (c, z)
        lru = self.__dict__.setdefault("_lru", [])
        for k, a in lru:
            if k == key:
                return a
        a = None
        if not self.rgb:
            try:
                pg = self.s.pages[self._page_index(c, z)]
                if pg.is_memmappable and len(pg.shape) == 2:
                    a = np.memmap(self.path, dtype=pg.dtype.newbyteorder(self.tif.byteorder), mode="r",
                                  offset=int(pg.dataoffsets[0]), shape=tuple(pg.shape))
            except Exception:
                a = None
        if a is None:
            a = self.plane(c, z)
        lru.append((key, a))
        while len(lru) > max(2, self.n_c + 1):
            lru.pop(0)
        return a

    def region(self, c, z, y0, y1, x0, x1, step=1):
        return np.asarray(self.lazy_plane(c, z)[y0:y1:step, x0:x1:step])

    def plane(self, c, z):
        if self.mm is not None:
            return self.mm
        key = (c, z)
        if self._cache[0] == key:
            return self._cache[1]
        self._cache = (None, None)
        a = self.s.pages[self._page_index(c, z)].asarray()
        if self.rgb and a.ndim == 3:
            a = a[..., c] if a.shape[-1] <= 4 else a[c]
        self._cache = (key, a)
        return a

    def rows(self, c, z, y0, y1):
        return np.asarray(self.plane(c, z)[y0:y1])

    def close(self):
        self._cache = (None, None)
        self.__dict__.pop("_lru", None)
        self.mm = None
        try:
            self.tif.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------------------- CZI
def _czi_meta(doc):
    """(µm per px, z step µm, channel names) from a CZI's metadata."""
    um = zum = None
    names = []
    try:
        md = doc.metadata["ImageDocument"]["Metadata"]
    except Exception:
        return um, zum, names
    try:
        items = md["Scaling"]["Items"]["Distance"]
        if isinstance(items, dict):
            items = [items]
        for it in items:
            v = float(it.get("Value"))
            if it.get("@Id") == "X" and v > 0:
                um = v * 1e6
            if it.get("@Id") == "Z" and v > 0:
                zum = v * 1e6
    except Exception:
        pass
    try:
        ch = md["Information"]["Image"]["Dimensions"]["Channels"]["Channel"]
        if isinstance(ch, dict):
            ch = [ch]
        names = [str(c.get("@Name") or c.get("Fluor") or "") for c in ch]
    except Exception:
        pass
    if zum is None:
        try:
            iv = md["Information"]["Image"]["Dimensions"]["Z"]["Positions"]["Interval"]["Increment"]
            zum = abs(float(iv))
        except Exception:
            pass
    return um, zum, names


def _czi_scenes(doc):
    try:
        sc = doc.scenes_bounding_rectangle_no_pyramid
    except Exception:
        sc = {}
    return dict(sc or {})


class CziReader(Reader):
    kind = "CZI"

    def __init__(self, path, label=None):
        from pylibCZIrw import czi as pyczi
        self.path, self.label = path, label
        self._ctx = pyczi.open_czi(path)
        self.doc = self._ctx.__enter__()
        bb = self.doc.total_bounding_box
        self.n_c = int(bb.get("C", (0, 1))[1] - bb.get("C", (0, 1))[0]) or 1
        self.n_z = int(bb.get("Z", (0, 1))[1] - bb.get("Z", (0, 1))[0]) or 1
        self.n_t = int(bb.get("T", (0, 1))[1] - bb.get("T", (0, 1))[0]) or 1
        scenes = _czi_scenes(self.doc)
        self.scene = None
        if label is not None:
            for k in scenes:
                if czi_scene_label(k) == label:
                    self.scene = k
            if self.scene is None:
                raise FormatError("Scene \"%s\" was not found in %s." % (label, os.path.basename(path)))
            r = scenes[self.scene]
        else:
            r = self.doc.total_bounding_rectangle_no_pyramid
        self.x0, self.y0, self.W, self.H = int(r.x), int(r.y), int(r.w), int(r.h)
        pts = self.doc.pixel_types
        pt = pts.get(0, "Gray8") if pts else "Gray8"
        self.pt = pt
        self.rgb = pt.startswith("Bgr")
        self.dtype = np.dtype(np.uint16 if ("16" in pt or "48" in pt) else np.float32 if "Float" in pt else np.uint8)
        self.um_per_px, self.z_um, names = _czi_meta(self.doc)
        self.names = names[:self.n_c] if len(names) >= self.n_c else []

    def _plane(self, c, z):
        return {"C": int(c), "Z": int(z), "T": 0}

    def _gray(self, a):
        if a.ndim == 3:
            if a.shape[2] == 1:
                a = a[..., 0]
            else:   # BGR: grey value
                a = (a.astype(np.float32).mean(axis=2) + 0.5).astype(self.dtype)
        return a

    def rows(self, c, z, y0, y1):
        a = self.doc.read(roi=(self.x0, self.y0 + int(y0), self.W, int(y1 - y0)), plane=self._plane(c, z),
                          scene=self.scene)
        return self._gray(a)

    def region(self, c, z, y0, y1, x0, x1, step=1):
        ny, nx = len(range(y0, y1, step)), len(range(x0, x1, step))
        if ny <= 0 or nx <= 0:
            return np.zeros((max(0, ny), max(0, nx)), self.dtype)
        a = self.doc.read(roi=(self.x0 + int(x0), self.y0 + int(y0), int(x1 - x0), int(y1 - y0)),
                          plane=self._plane(c, z), scene=self.scene, zoom=(1.0 / step) if step > 1 else None)
        a = self._gray(a)
        if a.shape != (ny, nx):
            iy = np.minimum((np.arange(ny) * a.shape[0]) // ny, a.shape[0] - 1)
            ix = np.minimum((np.arange(nx) * a.shape[1]) // nx, a.shape[1] - 1)
            a = a[iy][:, ix]
        return a

    def small(self, c, z, f, step=4096):
        """Uses the file's own zoomed-out copies (pyramid) when it has them."""
        f = max(1, int(f))
        h, w = -(-self.H // f), -(-self.W // f)
        out = np.zeros((h, w), np.float32)
        step = max(f, (step // f) * f)
        for y0 in range(0, self.H, step):
            y1 = min(self.H, y0 + step)
            a = self.doc.read(roi=(self.x0, self.y0 + y0, self.W, y1 - y0), plane=self._plane(c, z),
                              scene=self.scene, zoom=1.0 / f)
            a = self._gray(a).astype(np.float32)
            r0, r1 = y0 // f, -(-y1 // f)
            hh, ww = min(a.shape[0], r1 - r0), min(a.shape[1], w)
            out[r0:r0 + hh, :ww] = a[:hh, :ww]
        return out

    def close(self):
        try:
            self._ctx.__exit__(None, None, None)
        except Exception:
            pass


def czi_scene_label(k):
    return "Scene %d" % (int(k) + 1)


# ----------------------------------------------------------------------------------------- LIF
def _lif_images(path):
    from readlif.reader import LifFile
    lf = LifFile(path)
    return lf, [lf.get_image(i) for i in range(lf.num_images)]


def lif_labels(images):
    """Unique, file-name-safe labels for the images of a .lif."""
    out, seen = [], {}
    for im in images:
        b = _safe(im.name.replace("/", " - "))
        seen[b] = seen.get(b, 0) + 1
        out.append(b if seen[b] == 1 else "%s #%d" % (b, seen[b]))
    return out


class LifReader(Reader):
    """Leica .lif. Pixel data in a .lif is stored uncompressed, so each plane (or tile) is memory-mapped
    straight from the file. Tile scans that were not merged in LAS X are put together from the
    stage positions of the tiles."""
    kind = "LIF"

    def __init__(self, path, label=None):
        self.path = path
        lf, ims = _lif_images(path)
        if not ims:
            raise FormatError("No images were found in %s." % os.path.basename(path))
        labels = lif_labels(ims)
        if label is None:
            k = 0
        elif label in labels:
            k = labels.index(label)
        else:
            raise FormatError("Image \"%s\" was not found in %s." % (label, os.path.basename(path)))
        self.label = labels[k] if len(ims) > 1 or label is not None else None
        im = self.im = ims[k]
        if im.display_dims != (1, 2):
            raise FormatError("This image is not an x-y image (it is a line scan or similar).")
        self.tw, self.th = int(im.dims.x), int(im.dims.y)
        self.n_c, self.n_z, self.n_t, self.n_m = int(im.channels), int(im.dims.z), int(im.dims.t), int(im.dims.m)
        bd = int(im.bit_depth[0]) if im.bit_depth else 8
        self.dtype = np.dtype(np.uint8 if bd <= 8 else "<u2")
        sx = im.scale[0]
        self.um_per_px = (1.0 / sx) if sx else None
        sz = im.scale[2] if len(im.scale) > 2 else None
        self.z_um = (1.0 / abs(sz)) if sz else None
        self.names = []
        try:
            nm = []
            for ch in im.info.get("channels_info", []) or []:
                nm.append(str(ch))
            self.names = nm if len(nm) == self.n_c else []
        except Exception:
            pass
        seek = self.n_c * self.n_z * self.n_t * self.n_m
        off, length = int(im.offsets[0]), int(im.offsets[1])
        self.item_len = (length // seek) if length else self.tw * self.th * self.dtype.itemsize
        if self.item_len < self.tw * self.th * self.dtype.itemsize:
            raise FormatError("The image data in this .lif is shorter than expected.")
        self.off = off
        self.empty = length == 0
        # tile positions (pixels) for tile scans
        self.pos = [(0, 0)]
        self.H, self.W = self.th, self.tw
        if self.n_m > 1:
            mp = im.mosaic_position
            if self.um_per_px and len(mp) == self.n_m:
                fx = np.array([m[0] for m in mp], float)
                fy = np.array([m[1] for m in mp], float)
                px = np.array([m[2] for m in mp], float) * 1e6 / self.um_per_px
                py = np.array([m[3] for m in mp], float) * 1e6 / self.um_per_px
                # stage axes can run either way: make a higher field number lie further right / down
                if np.ptp(fx) > 0 and np.corrcoef(fx, px)[0, 1] < 0:
                    px = -px
                if np.ptp(fy) > 0 and np.corrcoef(fy, py)[0, 1] < 0:
                    py = -py
                px -= px.min()
                py -= py.min()
            else:   # no positions: butt the tiles together by field number
                fx = np.array([m[0] for m in mp], float) if len(mp) == self.n_m else np.arange(self.n_m, dtype=float)
                fy = np.array([m[1] for m in mp], float) if len(mp) == self.n_m else np.zeros(self.n_m)
                px, py = (fx - fx.min()) * self.tw, (fy - fy.min()) * self.th
            self.pos = [(int(round(y)), int(round(x))) for x, y in zip(px, py)]
            self.H = int(max(p[0] for p in self.pos) + self.th)
            self.W = int(max(p[1] for p in self.pos) + self.tw)
        self._mm = None

    def _item(self, c, z, m):
        im = self.im
        if im.channel_as_second_dim:
            n = c * self.n_z + z
        else:
            n = z * self.n_c + c
        return n + m * self.n_c * self.n_z * self.n_t

    def tile(self, c, z, m):
        if self.empty:
            return np.zeros((self.th, self.tw), self.dtype)
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        o = self.off + self.item_len * self._item(c, z, m)
        n = self.tw * self.th * self.dtype.itemsize
        return self._mm[o:o + n].view(self.dtype).reshape(self.th, self.tw)

    def rows(self, c, z, y0, y1):
        if self.n_m == 1:
            return np.array(self.tile(c, z, 0)[y0:y1])
        out = np.zeros((y1 - y0, self.W), self.dtype)
        for m, (ty, tx) in enumerate(self.pos):
            a, b = max(y0, ty), min(y1, ty + self.th)
            if b <= a:
                continue
            t = self.tile(c, z, m)
            out[a - y0:b - y0, tx:tx + self.tw] = t[a - ty:b - ty]
        return out

    def region(self, c, z, y0, y1, x0, x1, step=1):
        if self.n_m == 1:
            return np.array(self.tile(c, z, 0)[y0:y1:step, x0:x1:step])
        ny, nx = len(range(y0, y1, step)), len(range(x0, x1, step))
        out = np.zeros((max(0, ny), max(0, nx)), self.dtype)
        for m, (ty, tx) in enumerate(self.pos):
            a, b = max(y0, ty), min(y1, ty + self.th)
            p, q = max(x0, tx), min(x1, tx + self.tw)
            if b <= a or q <= p:
                continue
            i0, i1 = -(-(a - y0) // step), -(-(b - y0) // step)
            j0, j1 = -(-(p - x0) // step), -(-(q - x0) // step)
            if i1 <= i0 or j1 <= j0:
                continue
            t = self.tile(c, z, m)
            ly, lx = y0 + i0 * step - ty, x0 + j0 * step - tx
            blk = t[ly:ly + (i1 - i0 - 1) * step + 1:step, lx:lx + (j1 - j0 - 1) * step + 1:step]
            out[i0:i0 + blk.shape[0], j0:j0 + blk.shape[1]] = blk
        return out

    def close(self):
        self._mm = None


# ----------------------------------------------------------------------------------------- opening
def list_images(path):
    """[(label, short description)] for a file holding several images; [] when it holds one."""
    e = os.path.splitext(path)[1].lower()
    if e == ".lif":
        _, ims = _lif_images(path)
        if len(ims) <= 1:
            return []
        out = []
        for lab, im in zip(lif_labels(ims), ims):
            sx = im.scale[0]
            um = (1.0 / sx) if sx else None
            d = "%d x %d px" % (im.dims.x, im.dims.y)
            if im.dims.m > 1:
                d += ", %d tiles" % im.dims.m
            d += ", %d channel%s" % (im.channels, "s" if im.channels > 1 else "")
            if im.dims.z > 1:
                d += ", %d z-slices" % im.dims.z
            if um:
                d += ", %.3g µm/px" % um
            out.append((lab, d))
        return out
    if e == ".czi":
        from pylibCZIrw import czi as pyczi
        with pyczi.open_czi(path) as doc:
            sc = _czi_scenes(doc)
            if len(sc) <= 1:
                return []
            bb = doc.total_bounding_box
            nz = bb.get("Z", (0, 1))[1] - bb.get("Z", (0, 1))[0]
            nc = bb.get("C", (0, 1))[1] - bb.get("C", (0, 1))[0]
            return [(czi_scene_label(k), "%d x %d px, %d channels, %d z-slices" % (r.w, r.h, nc, nz))
                    for k, r in sorted(sc.items())]
    return []


def open_reader(path):
    real, lab = split(path)
    if not os.path.exists(real):
        raise FormatError("The file %s was not found." % real)
    e = os.path.splitext(real)[1].lower()
    try:
        if e == ".czi":
            return CziReader(real, lab)
        if e == ".lif":
            return LifReader(real, lab)
        return TiffReader(real)
    except FormatError:
        raise
    except ImportError as ex:
        raise FormatError("The library needed for %s files is not installed (%s). Close CellCount, delete its "
                          ".venv folder and start it again so it can set itself up." % (e, ex))
    except Exception as ex:
        raise FormatError("Could not read %s: %s" % (display_name(path), ex))
