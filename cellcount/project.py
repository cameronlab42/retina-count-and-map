"""One image + one channel: the working files, the labels, the model, the cells and the review.

Everything lives in a folder next to the image:  <image name>_cellcount/<channel name>/
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import label as ndi_label

from . import detect as D
from . import features as F
from . import formats, imageio, roi_io
from . import model as M
from . import regions as R

N_THREADS = max(2, min(8, (os.cpu_count() or 4) - 1))
FEATURE_CACHE_TILES = 48


def _safe(name):
    return "".join(c if c.isalnum() or c in "-_+" else "_" for c in name).strip("_") or "channel"


def read_kept_outlines(d, um_per_px):
    """Outlines (image px) of the cells that are kept in a saved channel folder `d` (cells.npz +
    cells_review.npz), without opening the image. Returns None if that folder has no cells."""
    try:
        z = np.load(os.path.join(d, "cells.npz"))
    except Exception:
        return None
    n, pts = z["n"], z["pts"]
    ends = np.cumsum(n)
    outs = [pts[k1 - m:k1] for k1, m in zip(ends, n)]
    status = [str(v) for v in z["status"]] if "status" in z.files else ["keep"] * len(outs)
    try:
        r = np.load(os.path.join(d, "cells_review.npz"))
        if int(r["n_static"]) == len(outs):
            st = [str(v) for v in r["status"]]
            for a in r["added"]:
                outs.append(D.circle_outline(a[0], a[1], a[2] / 2 / um_per_px))
            status = st
    except Exception:
        pass
    return [o for o, v in zip(outs, status) if v == "keep"]


# ---------------- channel names (per folder, with per-image exceptions) ----------------
def channel_file(image_path):
    return os.path.join(os.path.dirname(os.path.abspath(image_path)), "cellcount_channels.json")


def load_channel_names(image_path, n):
    names = ["Channel %d" % (i + 1) for i in range(n)]
    try:
        with open(channel_file(image_path)) as f:
            d = json.load(f)
        got = d.get("per_image", {}).get(os.path.basename(image_path)) or d.get("default") or []
        for i, v in enumerate(got[:n]):
            if v:
                names[i] = v
    except Exception:
        pass
    return names


def save_channel_names(image_path, names, for_all, extras=None):
    """extras: {channel index: [names of extra counts of that channel]} or None (leave as it is)."""
    p = channel_file(image_path)
    d = {}
    try:
        with open(p) as f:
            d = json.load(f)
    except Exception:
        pass
    if for_all:
        d["default"] = list(names)
        d.get("per_image", {}).pop(os.path.basename(image_path), None)
    else:
        d.setdefault("per_image", {})[os.path.basename(image_path)] = list(names)
    if extras is not None:
        ex = {str(k): list(v) for k, v in extras.items() if v}
        if for_all:
            d["extras"] = ex
            d.get("per_image_extras", {}).pop(os.path.basename(image_path), None)
        else:
            d.setdefault("per_image_extras", {})[os.path.basename(image_path)] = ex
    with open(p, "w") as f:
        json.dump(d, f, indent=1)


def clean_extras(names, extras):
    """Drop empty, repeated and channel-named entries from {channel: [extra count names]}."""
    seen = {n.strip().lower() for n in names}
    out = {}
    for k in sorted(extras):
        for e in extras[k]:
            e = (e or "").strip()
            if e and e.lower() not in seen:
                seen.add(e.lower())
                out.setdefault(int(k), []).append(e)
    return out


def load_extras(image_path, n):
    """{channel index: [extra count names]}: more than one kind of cell counted in the same channel
    (for example large and small TH cells). The channel's own name is its first count."""
    try:
        with open(channel_file(image_path)) as f:
            d = json.load(f)
        got = d.get("per_image_extras", {}).get(os.path.basename(image_path))
        if got is None:
            got = d.get("extras") or {}
        return {int(k): [str(x) for x in v] for k, v in got.items() if int(k) < n and v}
    except Exception:
        return {}


def count_list(image_path, n):
    """Every count of the image: dict(channel, name, extra). The first count of a channel carries the
    channel's name (and, for a one-channel image, the folder 'channel'), so earlier work carries on."""
    names = load_channel_names(image_path, n)
    ex = clean_extras(names, load_extras(image_path, n))
    out = []
    for i in range(n):
        out.append(dict(channel=i, name=names[i], extra=False))
        out += [dict(channel=i, name=e, extra=True) for e in ex.get(i, [])]
    return out


def count_dir(base, name, multi, extra):
    return os.path.join(base, "channel" if (not multi and not extra) else _safe(name))


class Project:
    def __init__(self, image_path, channel=0, channel_name=None, um_per_px=None, progress=None, extra=False):
        self.image_path = os.path.abspath(image_path)
        self.channel = channel
        self.extra = bool(extra)       # a second (third...) count in the same channel
        info = imageio.inspect(image_path)
        self.multi = info["n_channels"] > 1
        self.named = self.multi or self.extra    # the count's name is part of its folder and file names
        self.channel_name = channel_name or ("Channel %d" % (channel + 1))
        base = imageio.default_project_dir(image_path)
        self.dir = count_dir(base, self.channel_name, self.multi, self.extra)
        self.base = base
        os.makedirs(self.dir, exist_ok=True)
        # CellCount 0.15 and older keep their files in <image>_cellcount: its picture cache is shared (it is
        # large and identical) and, the first time, its outline, settings and painted labels are brought over
        old_base = base[:-len("_regions")] if base.endswith("_regions") else None
        cache = os.path.join(base, "cache", "c%d" % channel)
        if old_base and os.path.exists(os.path.join(old_base, "cache", "c%d" % channel, "cache.json")) \
                and not os.path.exists(os.path.join(cache, "cache.json")):
            cache = os.path.join(old_base, "cache", "c%d" % channel)
        self.src = imageio.ImageSource(image_path, channel, cache, progress)
        self.state = dict(um_per_px=None, contour=None, model_path=None, settings=None, review=None,
                          cells_from=None)
        self.imported = False
        if old_base and not os.path.exists(self._state_path()):
            self._import_standard(os.path.join(old_base, os.path.basename(self.dir)))
        self._load_state()
        self._adopt_shared_contour()
        if um_per_px:
            self.state["um_per_px"] = float(um_per_px)
        if not self.state["um_per_px"]:
            self.state["um_per_px"] = self.src.um_per_px
        self.src.um_per_px = self.state["um_per_px"]
        self.model = M.StainModel(stain=self.channel_name if self.named else "")
        if self.state.get("settings"):
            self.model.settings.update(self.state["settings"])
        M.migrate(self.model.settings)
        self.work = None       # working-resolution image (float32 memmap)
        self.work_um = None    # µm per working pixel
        self.labels = None     # uint8 memmap, working resolution
        self.prob = None       # uint8 memmap
        self.tile_gen = None   # generation of the model that predicted each tile (0 = none)
        self.gen = 0
        self.mask = None
        self.norm = None
        self.lnorm = None      # regions.LocalNorm: local background and noise
        self.tiles = None      # tile map: (n, 4) y0, x0, y1, x1 in working px
        self.tile_frac = None
        self.tile_fp = None    # fingerprints
        self.tile_z = None
        self.tile_group = None
        self.objs = []         # all candidates from the last detection (working px)
        self.cells = []        # review list (image px)
        self.objs_num = np.zeros((0, 9))
        self._n_static = 0     # the first _n_static cells came from detection / a file; the rest were added
        self._md = None
        self._xy = None
        self._fcache = OrderedDict()
        self._scache = {}
        self._lock = threading.Lock()
        self.undo_stack = []

    # ---------------- the other channels of the image, for looking only ----------------
    def view_source(self, ch, progress=None):
        """Another channel of this image as a picture pyramid (made the first time it is asked for)."""
        if ch == self.channel:
            return self.src
        vs = self.__dict__.setdefault("_view_srcs", {})
        if ch not in vs:
            cache = os.path.join(self.base, "cache", "c%d" % ch)
            old_base = self.base[:-len("_regions")] if self.base.endswith("_regions") else None
            if old_base and os.path.exists(os.path.join(old_base, "cache", "c%d" % ch, "cache.json")) \
                    and not os.path.exists(os.path.join(cache, "cache.json")):
                cache = os.path.join(old_base, "cache", "c%d" % ch)
            vs[ch] = imageio.ImageSource(self.image_path, ch, cache, progress)
        return vs[ch]

    def has_view_source(self, ch):
        return ch == self.channel or ch in self.__dict__.get("_view_srcs", {})

    # ---------------- state ----------------
    @property
    def um_per_px(self):
        return self.state["um_per_px"]

    @property
    def stem(self):
        s = formats.stem(self.image_path)
        if self.named:
            s += "_" + _safe(self.channel_name)
        return s

    @property
    def out_dir(self):
        return os.path.dirname(self.image_path)

    def _state_path(self):
        return os.path.join(self.dir, "project.json")

    def _import_standard(self, old_dir):
        """First time in CellCount 1.0: bring the outline, pixel size, settings and painted labels
        over from the CellCount 0.15 folder for this image (nothing there is changed)."""
        import shutil
        try:
            with open(os.path.join(old_dir, "project.json")) as f:
                old = json.load(f)
        except Exception:
            return
        new = {k: old.get(k) for k in ("um_per_px", "contour")}
        st = dict(old.get("settings") or {})
        new["settings"] = st
        new["model_path"] = None
        tmp = self._state_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(new, f)
        os.replace(tmp, self._state_path())
        for n in os.listdir(old_dir):
            if n.startswith("labels_") and n.endswith(".npy"):
                try:
                    shutil.copyfile(os.path.join(old_dir, n), os.path.join(self.dir, n))
                    self.imported = True
                except OSError:
                    pass

    # ---------------- marks shared by all channels: optic nerve head, dorsal pole (image px) ----------------
    def _marks_path(self):
        return os.path.join(self.base, "marks.json")

    def marks(self):
        try:
            with open(self._marks_path()) as f:
                return json.load(f)
        except Exception:
            return {}

    def set_mark(self, name, xy):
        m = self.marks()
        if xy is None:
            m.pop(name, None)
        else:
            m[name] = [float(xy[0]), float(xy[1])]
        with open(self._marks_path(), "w") as f:
            json.dump(m, f)

    # ---------------- outline shared by all channels (image px), so it is drawn once per image ----------------
    def _contour_path(self):
        return os.path.join(self.base, "contour.json")

    def _adopt_shared_contour(self):
        try:
            with open(self._contour_path()) as f:
                sh = json.load(f).get("contour")
        except Exception:
            sh = None
        mine = self.state.get("contour")
        if sh and len(sh) >= 3:
            if mine != sh:
                self.state["contour"] = sh
                # things made with the other outline (brightness reference, map, predictions) are stale
                for n in os.listdir(self.dir):
                    if n.startswith(("lnorm_", "map_", "probgen_")):
                        try:
                            os.remove(os.path.join(self.dir, n))
                        except OSError:
                            pass
                self.state.pop("map", None)
        elif mine and len(mine) >= 3:
            self._write_shared_contour(mine)

    def _write_shared_contour(self, pts):
        try:
            tmp = self._contour_path() + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"contour": pts}, f)
            os.replace(tmp, self._contour_path())
        except OSError:
            pass

    def _load_state(self):
        try:
            with open(self._state_path()) as f:
                self.state.update(json.load(f))
        except Exception:
            pass

    def save_state(self):
        self.state["settings"] = dict(self.model.settings)
        self.state["model_path"] = self.model.path
        tmp = self._state_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self._state_path())

    # ---------------- working image ----------------
    @property
    def f(self):
        """Image pixels per working pixel."""
        return self.work_um / self.um_per_px

    def prepare(self, progress=None):
        """(Re)build the working image for the model's cell size. Keeps labels when unchanged."""
        if not self.um_per_px:
            raise ValueError("The pixel size (µm per pixel) is not known.")
        wum = M.work_um_per_px(self.model.settings["cell_um"], self.um_per_px)
        tag = "%.4f" % wum
        if self.work is not None and self._tag == tag:
            return
        old_labels, old_um = self.labels, self.work_um
        wp = os.path.join(self.dir, "work_%s.npy" % tag)
        # the working files must come from this channel of this image. Before v0.8 they were only named
        # after the channel name, so renaming channels could pair the picture of one channel with the
        # working image (and so the model and prediction) of another.
        st_ = os.stat(formats.real_path(self.image_path))
        src_id = [int(self.channel), int(st_.st_size), int(st_.st_mtime)]
        if getattr(self.src, "sig", ""):     # a z-stack flattened along a layer: its own working files
            src_id.append(self.src.sig)
        if not self.multi and "work_src" not in self.state:   # one channel: the old files are right
            self.state["work_src"] = src_id
        if self.state.get("work_src") != src_id:
            stale = [os.path.join(self.dir, n) for n in os.listdir(self.dir)
                     if n.startswith(("work_", "prob_", "probgen_", "candidates_", "lnorm_", "map_")) and n.endswith((".npy", ".npz"))]
            for q in stale:
                try:
                    os.remove(q)
                except OSError:
                    pass
            self.state["work_src"] = src_id
            if self.state.get("cells_from") == "detection" and not self.state.get("review"):
                self.state["cells_from"] = None
            self.state.pop("detect_key", None)
            self.state.pop("cells_key", None)
            self.save_state()
        if os.path.exists(wp):
            self.work = np.load(wp, mmap_mode="r")
            H, W = self.src.shape
            wy = H / self.work.shape[0] * self.um_per_px
        else:
            self.work, (wy, wx) = self.src.resampled(wum, wp, progress)
        self.work_um = wy
        self._tag = tag
        lp = os.path.join(self.dir, "labels_%s.npy" % tag)
        if os.path.exists(lp):
            self.labels = np.load(lp, mmap_mode="r+")
        else:
            self.labels = np.lib.format.open_memmap(lp, mode="w+", dtype=np.uint8, shape=self.work.shape)
            if old_labels is not None and old_labels.any():   # carry labels over to the new pixel size
                from PIL import Image
                im = Image.fromarray(np.asarray(old_labels)).resize(self.work.shape[::-1], Image.NEAREST)
                self.labels[:] = np.asarray(im)
        pp = os.path.join(self.dir, "prob_%s.npy" % tag)
        gp = os.path.join(self.dir, "probgen_%s.npy" % tag)
        nty, ntx = self.n_tiles()
        if os.path.exists(pp) and os.path.exists(gp):
            self.prob = np.load(pp, mmap_mode="r+")
            self.tile_gen = np.load(gp)
            self.gen = int(self.tile_gen.max()) if self.tile_gen.size else 0
        else:
            self.prob = np.lib.format.open_memmap(pp, mode="w+", dtype=np.uint8, shape=self.work.shape)
            self.tile_gen = np.zeros((nty, ntx), np.int64)
            self.gen = 0
        self._prob_path, self._gen_path = pp, gp
        self._fcache.clear()
        self._scache.clear()
        self.undo_stack = []
        self._make_mask()
        self.norm = F.brightness_norm(self.work, self.mask)
        self._make_lnorm(load=True)
        self._load_map()
        self._load_objs()

    def n_tiles(self):
        return math.ceil(self.work.shape[0] / F.TILE), math.ceil(self.work.shape[1] / F.TILE)

    def _make_mask(self):
        c = self.state.get("contour")
        if not c or len(c) < 3 or self.work is None:
            self.mask = None
            return
        from PIL import Image, ImageDraw
        mi = Image.new("1", (self.work.shape[1], self.work.shape[0]), 0)
        ImageDraw.Draw(mi).polygon([(x / self.f, y / self.f) for x, y in c], fill=1)
        self.mask = np.array(mi)

    def set_contour(self, pts):
        self.state["contour"] = [[float(x), float(y)] for x, y in pts] if pts is not None and len(pts) >= 3 else None
        self._make_mask()
        if self.work is not None:
            self.norm = F.brightness_norm(self.work, self.mask)
            self._make_lnorm(load=False)
            self._fcache.clear()
            self._scache.clear()
            self.clear_map()
            if self.tile_gen is not None:      # the brightness correction changed: predictions are stale
                self.gen += 1
        if not self.state["contour"]:
            try:
                os.remove(self._contour_path())
            except OSError:
                pass
        if self.state["contour"]:
            self._write_shared_contour(self.state["contour"])
            roi_io.write_roi(os.path.join(self.out_dir, self.stem_image + "_contour.roi"), self.state["contour"])
        self.save_state()

    # ---------------- local brightness, tile map, groups ----------------
    def _lnorm_path(self):
        return os.path.join(self.dir, "lnorm_%s.npz" % self._tag)

    def _make_lnorm(self, load=True):
        """Local background / noise fields. Kept on disk so the same correction is used every time the
        image is opened (the painted training depends on it); remade when the outline changes."""
        p = self._lnorm_path()
        if load and os.path.exists(p):
            try:
                self.lnorm = R.LocalNorm.load(p)
                return
            except Exception:
                pass
        self.lnorm = R.make_local_norm(self.work, self.mask, self.work_um, self.norm)
        self.lnorm.save(p)

    def _map_path(self):
        return os.path.join(self.dir, "map_%s.npz" % self._tag)

    def has_map(self):
        return self.tiles is not None and len(self.tiles) > 0

    def clear_map(self):
        self.tiles = self.tile_frac = self.tile_fp = self.tile_z = self.tile_group = None
        try:
            os.remove(self._map_path())
        except OSError:
            pass
        self.state.pop("map", None)

    def _load_map(self):
        self.tiles = self.tile_frac = self.tile_fp = self.tile_z = self.tile_group = None
        try:
            d = np.load(self._map_path())
            self.tiles, self.tile_frac = d["tiles"], d["frac"]
            self.tile_fp, self.tile_z, self.tile_group = d["fp"], d["z"], d["group"]
        except Exception:
            pass

    def _mark_work(self, name):
        m = self.marks().get(name)
        return None if not m else (m[0] / self.f, m[1] / self.f)

    def make_map(self, tile_um=R.TILE_UM, k=None, progress=None):
        """Cut the outline into tiles, measure each and group similar ones."""
        if progress:
            progress("Measuring the tiles...", 0.1)
        tiles, frac = R.tile_grid(self.mask, self.work.shape, self.work_um, tile_um)
        onh, dorsal = self._mark_work("onh"), self._mark_work("dorsal")
        fp = R.fingerprints(self.work, self.mask, tiles, self.lnorm, self.work_um, onh, dorsal)
        if progress:
            progress("Grouping similar tiles...", 0.8)
        group, z = R.group_tiles(fp, k, onh is not None, dorsal is not None)
        self.tiles, self.tile_frac, self.tile_fp, self.tile_z, self.tile_group = tiles, frac, fp, z, group
        np.savez(self._map_path(), tiles=tiles, frac=frac, fp=fp, z=z, group=group)
        old = self.state.get("map") or {}
        self.state["map"] = dict(tile_um=float(tile_um), k=k, excluded=[], visited=[],
                                 marks=[onh is not None, dorsal is not None])
        if old.get("tile_um") == float(tile_um) and old.get("n") == len(tiles):
            self.state["map"]["excluded_tiles"] = old.get("excluded_tiles", [])
            if old.get("k") == k:
                self.state["map"]["excluded"] = old.get("excluded", [])
        self.state["map"]["n"] = len(tiles)
        self.save_state()
        return len(tiles), int(group.max()) + 1 if len(group) else 0

    def n_groups(self):
        return int(self.tile_group.max()) + 1 if self.has_map() else 0

    def excluded_groups(self):
        return set((self.state.get("map") or {}).get("excluded", []))

    def set_group_excluded(self, g, excluded):
        m = self.state.setdefault("map", {})
        ex = set(m.get("excluded", []))
        (ex.add if excluded else ex.discard)(int(g))
        m["excluded"] = sorted(ex)
        self.save_state()

    def excluded_tiles(self):
        return set((self.state.get("map") or {}).get("excluded_tiles", []))

    def toggle_tile_excluded(self, i):
        m = self.state.setdefault("map", {})
        ex = set(m.get("excluded_tiles", []))
        (ex.discard if int(i) in ex else ex.add)(int(i))
        m["excluded_tiles"] = sorted(ex)
        self.save_state()
        return int(i) in ex

    def tile_left_out(self, i):
        return int(self.tile_group[i]) in self.excluded_groups() or int(i) in self.excluded_tiles()

    def count_mask(self):
        """The outline minus the tiles left out (folds, damage): whole groups or single tiles."""
        ex, et = self.excluded_groups(), self.excluded_tiles()
        if (not ex and not et) or not self.has_map():
            return self.mask
        m = self.mask.copy() if self.mask is not None else np.ones(self.work.shape, bool)
        for i, ((y0, x0, y1, x1), g) in enumerate(zip(self.tiles, self.tile_group)):
            if int(g) in ex or i in et:
                m[y0:y1, x0:x1] = False
        return m

    def tile_painted(self):
        """For each tile of the map: (cell px, background px) painted in it."""
        out = np.zeros((len(self.tiles), 2), int)
        for i, (y0, x0, y1, x1) in enumerate(self.tiles):
            l = np.asarray(self.labels[y0:y1, x0:x1])
            if l.any():
                out[i, 0] = int((l == M.CELL).sum())
                out[i, 1] = int(((l != 0) & (l != M.CELL)).sum())
        return out

    def tile_uncertainty(self):
        """Mean of 4 p (1 - p) of the prediction in each tile (0 = sure, 1 = undecided everywhere);
        NaN where the tile has no current prediction."""
        out = np.full(len(self.tiles), np.nan)
        if self.prob is None or self.gen <= 0:
            return out
        T = F.TILE
        for i, (y0, x0, y1, x1) in enumerate(self.tiles):
            tg = self.tile_gen[y0 // T:(y1 - 1) // T + 1, x0 // T:(x1 - 1) // T + 1]
            if tg.size == 0 or (tg != self.gen).any():
                continue
            p = np.asarray(self.prob[y0:y1:2, x0:x1:2], dtype=np.float32) / 255.0
            out[i] = float((4 * p * (1 - p)).mean())
        return out

    def suggest_in_group(self, g):
        """The tile of group g most worth painting now: least sure, else most typical, not yet painted."""
        painted = self.tile_painted().sum(axis=1) > 0
        unc = self.tile_uncertainty()
        idx = [i for i in np.flatnonzero(self.tile_group == g) if not painted[i]]
        if not idx:
            return None
        if np.isfinite(unc[idx]).any():
            return int(max(idx, key=lambda i: unc[i] if np.isfinite(unc[i]) else -1))
        return R.typical_order(self.tile_z, self.tile_group, self.tile_frac)[int(g)][0]

    def suggest_tiles(self):
        """Tiles to paint next, best first: for every counted group without painting, its most typical
        tile; then, when the prediction is current, the tile the model is least sure of in each group;
        then the next most typical ones. Each item: dict(tile, group, why)."""
        if not self.has_map():
            return []
        order = R.typical_order(self.tile_z, self.tile_group, self.tile_frac)
        painted = self.tile_painted().sum(axis=1) > 0
        visited = set((self.state.get("map") or {}).get("visited", []))
        ex = self.excluded_groups()
        out, used = [], set()
        groups = [g for g in sorted(order) if g not in ex]
        for g in groups:
            if not painted[self.tile_group == g].any():
                for i in order[g]:
                    if i not in visited:
                        out.append(dict(tile=i, group=g, why="the most typical tile of group %d (nothing painted there yet)" % (g + 1)))
                        used.add(i)
                        break
        unc = self.tile_uncertainty()
        last = (self.state.get("map") or {}).get("last_groups", [])
        # take the groups in turn: the one suggested longest ago first
        groups = sorted(groups, key=lambda g: (last.index(g) if g in last else -1))
        if np.isfinite(unc).any():
            for g in groups:
                idx = [i for i in np.flatnonzero(self.tile_group == g) if np.isfinite(unc[i]) and not painted[i]
                       and i not in visited and i not in used and self.tile_frac[i] >= 0.9]
                if idx:
                    i = int(max(idx, key=lambda j: unc[j]))
                    out.append(dict(tile=i, group=g, why="the tile of group %d where the model is least sure" % (g + 1)))
                    used.add(i)
        for rank in range(1, 4):
            for g in groups:
                rest = [i for i in order[g] if not painted[i] and i not in visited and i not in used]
                if rest:
                    out.append(dict(tile=rest[0], group=g, why="another typical tile of group %d" % (g + 1)))
                    used.add(rest[0])
        return out

    def mark_tile_visited(self, i):
        m = self.state.setdefault("map", {})
        v = set(m.get("visited", []))
        v.add(int(i))
        m["visited"] = sorted(v)
        if self.has_map() and i < len(self.tile_group):
            g = int(self.tile_group[i])
            m["last_groups"] = [x for x in m.get("last_groups", []) if x != g] + [g]

    def tile_rect_image(self, i):
        """A tile's rectangle in image pixels (x0, y0, x1, y1)."""
        y0, x0, y1, x1 = self.tiles[i]
        f = self.f
        return x0 * f, y0 * f, x1 * f, y1 * f

    # ---------------- check step: true cells in checked tiles, settings fitted per group ----------------
    FIT_KEYS = ("threshold", "min_circ", "min_brightness", "min_diam_um")

    def _check_path(self):
        return os.path.join(self.dir, "check_%s.npz" % self._tag)

    def check_data(self):
        """Checked areas: dict id -> dict(rect=(x0, y0, x1, y1) working px, group, cells=(N, 3) x, y image px,
        diameter µm). An id is the tile number for a checked tile."""
        try:
            d = np.load(self._check_path())
        except Exception:
            return {}
        out = {}
        for i, (k, n0, n1) in enumerate(zip(d["ids"], d["start"], d["end"])):
            out[int(k)] = dict(rect=tuple(int(v) for v in d["rects"][i]), group=int(d["groups"][i]),
                               cells=d["cells"][n0:n1])
        return out

    def _save_check(self, data):
        ks = sorted(data)
        cells = [np.asarray(data[k]["cells"], float).reshape(-1, 3) for k in ks]
        n = np.array([len(c) for c in cells], int)
        ends = np.cumsum(n).astype(int) if len(n) else np.zeros(0, int)
        np.savez(self._check_path(), ids=np.array(ks, int), start=ends - n, end=ends,
                 rects=np.array([data[k]["rect"] for k in ks], int).reshape(-1, 4),
                 groups=np.array([data[k]["group"] for k in ks], int),
                 cells=np.concatenate(cells) if cells else np.zeros((0, 3)))

    def add_check_area(self, data, key, rect, cells):
        """rect in working px; its group is the group of the tile at its centre."""
        x0, y0, x1, y1 = rect
        g = int(self.group_of(np.array([(x0 + x1) / 2.0]), np.array([(y0 + y1) / 2.0]))[0])
        data[int(key)] = dict(rect=(int(x0), int(y0), int(x1), int(y1)), group=g, cells=np.asarray(cells, float).reshape(-1, 3))

    def choose_check_tiles(self, per_group=2, seed=None, min_cells=40, max_per_group=8):
        """Tiles to check: per counted group, random tiles that were neither painted nor checked before,
        well inside the outline. Spread out: no two next to each other when it can be helped. For sparse
        stains more tiles are taken (up to max_per_group), until the cells found in them (with the current
        search, plus those already checked in that group) reach about min_cells."""
        if not self.has_map():
            return []
        rng = np.random.default_rng(seed)
        painted = self.tile_painted().sum(axis=1) > 0
        done = set(self.check_data())
        ex = self.excluded_groups()
        out = []
        step = np.bincount(self.tiles[:, 2] - self.tiles[:, 0]).argmax()
        for g in range(self.n_groups()):
            if g in ex:
                continue
            et = self.excluded_tiles()
            idx = [i for i in np.flatnonzero(self.tile_group == g)
                   if not painted[i] and i not in done and i not in et and self.tile_frac[i] >= 0.9]
            if not idx:
                idx = [i for i in np.flatnonzero(self.tile_group == g) if not painted[i] and i not in done and i not in et]
            rng.shuffle(idx)
            # how many tiles this group needs to hold about min_cells cells
            want = per_group
            if len(self.objs_num):
                okm = self.pass_mask()
                a = self.objs_num[okm]
                gi = self.group_of(a[:, 0], a[:, 1]) if len(a) else np.zeros(0, int)
                ntile = max(1, int((self.tile_group == g).sum()))
                dens = float((gi == g).sum()) / ntile
                have = sum(len(v["cells"]) for v in self.check_data().values() if v["group"] == g)
                if dens > 0:
                    want = int(min(max_per_group, max(per_group, math.ceil((min_cells - have) / dens))))
            pick = []
            for i in idx:
                if len(pick) >= want:
                    break
                if all(max(abs(self.tiles[i][0] - self.tiles[j][0]), abs(self.tiles[i][1] - self.tiles[j][1])) > step
                       for j in pick):
                    pick.append(i)
            for i in idx:
                if len(pick) >= want:
                    break
                if i not in pick:
                    pick.append(i)
            out += [int(i) for i in pick]
        return out

    def record_check(self, tiles):
        """Store the reviewed cells (kept + added) inside each checked tile as the truth for that tile."""
        data = self.check_data()
        if not self.cells:
            return data
        X, Y = self.xy()
        st = self.status_codes()
        D_ = np.array([c["diam_um"] for c in self.cells], float)
        f = self.f
        for t in tiles:
            y0, x0, y1, x1 = self.tiles[t]
            m = (st == 0) & (X >= x0 * f) & (X < x1 * f) & (Y >= y0 * f) & (Y < y1 * f)
            self.add_check_area(data, t, (x0, y0, x1, y1), np.column_stack([X[m], Y[m], D_[m]]))
        self._save_check(data)
        return data

    def forget_check(self):
        try:
            os.remove(self._check_path())
        except OSError:
            pass
        self.state.pop("group_fit", None)
        self.save_state()

    def fit_groups(self, progress=None, data=None):
        """For every group with checked areas, the certainty (and, with enough checked cells, the roundness,
        brightness and smallest size) that best reproduce the checked cells: highest F1 minus half the
        count error. Groups without checked areas borrow from the most similar group that has some."""
        data = self.check_data() if data is None else data
        if not data or not self.has_map():
            return {}
        base = dict(self.model.settings)
        base.pop("_thr_field", None)
        um = self.um_per_px
        thrs = [round(x, 2) for x in np.arange(0.05, 0.91, 0.05)]
        need = sorted(data)
        T = F.TILE
        tl = set()
        for k in need:
            x0, y0, x1, y1 = data[k]["rect"]
            for ty in range(max(0, y0 - 32) // T, (y1 + 32) // T + 1):
                for tx in range(max(0, x0 - 32) // T, (x1 + 32) // T + 1):
                    if ty < self.tile_gen.shape[0] and tx < self.tile_gen.shape[1]:
                        tl.add((ty, tx))
        self.predict_tiles(sorted(tl))
        cands = {}
        n = 0
        for k in need:
            for th in thrs:
                s = dict(base)
                s["threshold"] = th
                s["fit_id"] = 0
                saved = self.state.get("group_fit")
                self.state["group_fit"] = None          # search with a single certainty here
                try:
                    cands[(k, th)] = self.detect_region(data[k]["rect"], s)[1]
                finally:
                    self.state["group_fit"] = saved
            n += 1
            if progress:
                progress("Fitting the settings to the checked areas...", n / len(need))
        circs = [0.0, 0.3, 0.45, 0.55, 0.65, 0.75, 0.85]
        dmins = sorted(set([round(base["min_diam_um"] * f, 2) for f in (0.6, 0.8, 1.0, 1.25, 1.5)]))
        fits = {}
        f = self.f
        for g in range(self.n_groups()):
            ts = [k for k in need if data[k]["group"] == g]
            if not ts:
                continue
            truth = {k: np.asarray(data[k]["cells"]).reshape(-1, 3) for k in ts}
            ntrue = sum(len(v) for v in truth.values())
            allmeans = np.concatenate([cands[(t, th)][:, 5] for t in ts for th in thrs if len(cands[(t, th)])] or [np.zeros(1)])
            bris = sorted(set([0.0, float(base.get("min_brightness", 0.0))] +
                              [round(float(q), 1) for q in np.percentile(allmeans, [5, 15, 30, 45])]))
            # few checked cells: fit fewer things (the certainty first), so a handful of cells cannot
            # pull the filters around
            if ntrue < 40:
                circs_g, bris_g, dmins_g = [base.get("min_circ", 0.0)], [float(base.get("min_brightness", 0.0))], [base["min_diam_um"]]
            elif ntrue < 120:
                circs_g, bris_g, dmins_g = circs, bris, [base["min_diam_um"]]
            else:
                circs_g, bris_g, dmins_g = circs, bris, dmins
            best = None
            for th in thrs:
                for c in circs_g:
                    for b in bris_g:
                        for dm in dmins_g:
                            found = tp = 0
                            per = []
                            for t in ts:
                                a = cands[(t, th)]
                                if len(a):
                                    ok = (a[:, 4] >= c) & (a[:, 5] >= b) & (a[:, 3] >= dm) & (a[:, 3] <= base["max_diam_um"])
                                    xy = a[ok, :2] * f
                                else:
                                    xy = np.zeros((0, 2))
                                tr = truth[t]
                                rad = np.maximum(tr[:, 2] / um * 0.6, 3.0 / um) if len(tr) else np.zeros(0)
                                m = R.match(xy, tr[:, :2], rad) if len(tr) else 0
                                found += len(xy)
                                tp += m
                                per.append((len(xy), len(tr)))
                            f1, err = R.score(found, ntrue, tp)
                            key = (round(f1 - 0.5 * err, 3), -abs(th - base["threshold"]))
                            if best is None or key > best[0]:
                                best = (key, dict(threshold=th, min_circ=c, min_brightness=b, min_diam_um=dm,
                                                  f1=f1, err=err, found=found, truth=ntrue, tp=tp,
                                                  tiles=[int(t) for t in ts], per=per))
            fits[g] = best[1]
        # groups without checked tiles: nearest fitted group (by fingerprint centre)
        cents = {g: self.tile_z[self.tile_group == g].mean(axis=0) for g in range(self.n_groups())}
        for g in range(self.n_groups()):
            if g not in fits and fits:
                src = min(fits, key=lambda h: float(((cents[g] - cents[h]) ** 2).sum()))
                fits[g] = dict(fits[src], borrowed=int(src), tiles=[], per=[])
        fid = int(time.time()) % 100000000
        self.state["group_fit"] = dict(id=fid, base={k: float(base.get(k, 0.0)) for k in self.FIT_KEYS},
                                       groups={str(g): v for g, v in fits.items()}, use=True)
        self.model.settings["fit_id"] = fid
        self.save_state()
        return fits

    def group_fit(self):
        gf = self.state.get("group_fit")
        if not gf or not gf.get("use", True) or not self.has_map():
            return None
        return gf

    def fit_id(self):
        gf = self.group_fit()
        return int(gf["id"]) if gf else 0

    def set_use_fit(self, use):
        gf = self.state.get("group_fit")
        if gf:
            gf["use"] = bool(use)
            self.model.settings["fit_id"] = int(gf["id"]) if use else 0
            self.save_state()

    def group_values(self, key):
        """Per group: the fitted value moved by however much the slider was moved since the fit, so the
        sliders still shift every group together."""
        gf = self.group_fit()
        st = self.model.settings
        if gf is None:
            return None
        delta = float(st.get(key, 0.0)) - float(gf["base"].get(key, 0.0))
        return {int(g): float(v[key]) + delta for g, v in gf["groups"].items()}

    def _ggrid(self):
        key = (id(self.tiles), id(self.tile_group))
        if getattr(self, "_gg", None) is None or self._gg[0] != key:
            self._gg = (key, R.group_grid(self.tiles, self.tile_group, self.work.shape))
        return self._gg[1]

    def search_settings(self, st=None):
        """The settings for a search, with the per-group certainty field when a fit is in use."""
        s = dict(self.model.settings if st is None else st)
        vals = self.group_values("threshold")
        if vals is not None:
            vals = {g: min(0.97, max(0.02, v)) for g, v in vals.items()}
            gg, oy, ox, step = self._ggrid()
            s["_thr_field"] = R.Field(gg, oy, ox, step, vals, float(s["threshold"]))
        return s

    def group_of(self, x, y):
        """Group of the tile at working-pixel positions x, y (nearest tile outside the map)."""
        gg, oy, ox, step = self._ggrid()
        iy = np.clip(((np.asarray(y) - oy) // step).astype(int), 0, gg.shape[0] - 1)
        ix = np.clip(((np.asarray(x) - ox) // step).astype(int), 0, gg.shape[1] - 1)
        return gg[iy, ix]

    def group_filters(self, a):
        """Per-candidate filter values from the group of the tile it lies in (None = no fit in use)."""
        if self.group_fit() is None or self.model.settings.get("elongated") or not len(a):
            return None
        g = self.group_of(a[:, 0], a[:, 1])
        out = {}
        for key in ("min_circ", "min_brightness", "min_diam_um"):
            vals = self.group_values(key)
            lut = np.array([vals.get(i, float(self.model.settings.get(key, 0.0))) for i in range(int(g.max()) + 1)])
            out[key] = lut[g]
        return out

    def estimate(self, n_boot=400, seed=0):
        """Total for the retina with a likely range: cells found in each group times that group's
        correction (checked true / found in its checked tiles), bootstrapped over the checked tiles."""
        gf = self.group_fit()
        data = self.check_data()
        if gf is None or not data or not len(self.objs_num):
            return None
        ok = self.pass_mask()
        a = self.objs_num[ok]
        g_of = self.group_of(a[:, 0], a[:, 1]) if len(a) else np.zeros(0, int)
        found_g = np.bincount(g_of, minlength=self.n_groups()) if len(a) else np.zeros(self.n_groups(), int)
        # found / true per checked tile, with the current search
        per_tile = {}
        for k, v in data.items():
            x0, y0, x1, y1 = v["rect"]
            m = (a[:, 0] >= x0) & (a[:, 0] < x1) & (a[:, 1] >= y0) & (a[:, 1] < y1) if len(a) else np.zeros(0, bool)
            per_tile[k] = (int(m.sum()), len(v["cells"]))
        rng = np.random.default_rng(seed)
        ex = self.excluded_groups()
        groups = [g for g in range(self.n_groups()) if g not in ex]
        fac = {}
        for g in groups:
            ts = [k for k in per_tile if data[k]["group"] == g]
            if not ts:
                src = gf["groups"].get(str(g), {}).get("borrowed")
                ts = [k for k in per_tile if src is not None and data[k]["group"] == src]
            fac[g] = ts
        allts = list(per_tile)
        est = 0.0
        boots = np.zeros(n_boot)
        rows = []
        for g in groups:
            ts = fac[g] or allts
            fo = sum(per_tile[t][0] for t in ts)
            tr = sum(per_tile[t][1] for t in ts)
            r = tr / fo if fo else 1.0
            est += found_g[g] * r
            arr = np.array([per_tile[t] for t in ts], float)
            idx = rng.integers(0, len(ts), (n_boot, len(ts)))
            sf, st_ = arr[idx, 0].sum(axis=1), arr[idx, 1].sum(axis=1)
            boots += found_g[g] * np.where(sf > 0, st_ / np.maximum(sf, 1), 1.0)
            rows.append(dict(group=g, found=int(found_g[g]), factor=r, checked=len(fac[g]), true=tr, found_checked=fo))
        lo, hi = np.percentile(boots, [5, 95])
        return dict(total=est, lo=float(lo), hi=float(hi), found=int(found_g[groups].sum()) if groups else 0, rows=rows)

    @property
    def stem_image(self):
        return formats.stem(self.image_path)

    # ---------------- labels ----------------
    def paint(self, x0, y0, x1, y1, radius, value, record=True):
        """Paint a stroke segment (image px coordinates, radius in image px) into the labels."""
        f = self.f
        ax, ay, bx, by, r = x0 / f, y0 / f, x1 / f, y1 / f, max(0.6, radius / f)
        H, W = self.labels.shape
        X0, X1 = int(max(0, math.floor(min(ax, bx) - r))), int(min(W, math.ceil(max(ax, bx) + r) + 1))
        Y0, Y1 = int(max(0, math.floor(min(ay, by) - r))), int(min(H, math.ceil(max(ay, by) + r) + 1))
        if X1 <= X0 or Y1 <= Y0:
            return
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        px, py = xx + 0.5 - ax, yy + 0.5 - ay
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = np.clip((px * dx + py * dy) / L2, 0, 1) if L2 > 0 else 0
        d2 = (px - t * dx) ** 2 + (py - t * dy) ** 2
        m = d2 <= r * r
        sub = self.labels[Y0:Y1, X0:X1]
        if record and self.undo_stack and self.undo_stack[-1] is not None:
            self.undo_stack[-1].append((Y0, X0, np.array(sub)))
        sub[m] = value

    def begin_stroke(self):
        self.undo_stack.append([])
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)

    def undo_stroke(self):
        if not self.undo_stack:
            return False
        for Y0, X0, old in reversed(self.undo_stack.pop()):
            self.labels[Y0:Y0 + old.shape[0], X0:X0 + old.shape[1]] = old
        return True

    def clear_labels(self):
        self.labels[:] = 0
        self.undo_stack = []
        self._scache.clear()

    def label_counts(self):
        out = {}
        nty, ntx = self.n_tiles()
        tot = np.zeros(5, np.int64)
        for ty in range(nty):
            l = np.asarray(self.labels[ty * F.TILE:(ty + 1) * F.TILE])
            if l.any():
                tot += np.bincount(l.ravel(), minlength=5)[:5]
        return {M.CELL: int(tot[1]), M.BACKGROUND: int(tot[2]), M.OTHER: int(tot[3]), M.BETWEEN: int(tot[4])}

    # ---------------- features and training ----------------
    def tile_feats(self, ty, tx):
        key = (ty, tx)
        with self._lock:
            if key in self._fcache:
                self._fcache.move_to_end(key)
                return self._fcache[key]
        ft = F.tile_features(self.work, ty, tx, self.lnorm or self.norm).astype(np.float16)
        with self._lock:
            self._fcache[key] = ft
            while len(self._fcache) > FEATURE_CACHE_TILES:
                self._fcache.popitem(last=False)
        return ft

    def gather_samples(self):
        """Feature vectors of every labelled pixel of this image (cached per tile)."""
        nty, ntx = self.n_tiles()
        todo, keep = [], {}
        for ty in range(nty):
            row = np.asarray(self.labels[ty * F.TILE:(ty + 1) * F.TILE])
            if not row.any():
                continue
            for tx in range(ntx):
                l = row[:, tx * F.TILE:(tx + 1) * F.TILE]
                if not l.any():
                    continue
                h = hashlib.md5(l.tobytes()).hexdigest()
                c = self._scache.get((ty, tx))
                if c is not None and c[0] == h:
                    keep[(ty, tx)] = c
                else:
                    todo.append((ty, tx, l.copy(), h))

        def one(a):
            ty, tx, l, h = a
            ft = self.tile_feats(ty, tx)
            m = l > 0
            return (ty, tx), (h, ft[m].astype(np.float32), l[m])
        if todo:
            with ThreadPoolExecutor(N_THREADS) as ex:
                for k, v in ex.map(one, todo):
                    keep[k] = v
        self._scache = keep
        if not keep:
            return np.zeros((0, F.N_FEATURES), np.float32), np.zeros(0, np.uint8)
        X = np.concatenate([v[1] for v in keep.values()])
        y = np.concatenate([v[2] for v in keep.values()])
        return M.subsample(X, y)

    def train(self):
        """Retrain on the model's saved samples + this image's labels. True if a model exists."""
        X, y = self.gather_samples()
        ok = self.model.fit(X, y)
        if ok:
            self.model.rf.n_jobs = 1   # prediction is parallel over tiles instead
            self.gen += 1
        return ok

    def suggest_settings(self, progress=None):
        """Suggest the certainty and the size / roundness / brightness filters from the painted cells.

        The painted tiles are split in two halves; a model trained on one half (plus the model's saved
        samples) predicts the other half, so the painted cells are judged by a model that has not seen
        them (a model always looks perfect on its own training pixels). Objects are then searched at
        several certainties and compared with the painted cell bodies (one object per painted cell is
        right; objects on painted background are wrong)."""
        import copy
        from skimage.draw import polygon as poly_fill
        st = self.model.settings
        T = F.TILE
        X0, y0 = self.gather_samples()      # refreshes the per-tile sample cache
        tiles = [k for k, v in self._scache.items() if (v[2] == M.CELL).any()]
        if len(tiles) < 2:
            raise RuntimeError("Paint cell bodies in at least two tiles (two different places) first.")
        rng = np.random.default_rng(0)
        tiles = sorted(tiles)
        order = rng.permutation(len(tiles))
        fold = {tiles[i]: (j % 2) for j, i in enumerate(order)}
        held = {}
        for f in (0, 1):
            if progress:
                progress("Testing the model on painted tiles it did not see (%d of 2)..." % (f + 1), 0.1 + 0.35 * f)
            tr = [v for k, v in self._scache.items() if fold.get(k, 1 - f) != f]
            Xs = np.concatenate([v[1] for v in tr]) if tr else np.zeros((0, F.N_FEATURES), np.float32)
            ys = np.concatenate([v[2] for v in tr]) if tr else np.zeros(0, np.uint8)
            Xs, ys = M.subsample(Xs, ys)
            tmp = copy.copy(self.model)
            if not tmp.fit(Xs, ys):
                continue
            for k in [t for t in tiles if fold[t] == f]:
                held[k] = tmp.predict(self.tile_feats(*k).astype(np.float32))
        if not held:
            raise RuntimeError("Paint both cell bodies and background before asking for suggestions.")
        if progress:
            progress("Trying different certainties...", 0.8)
        elong = bool(st.get("elongated"))
        cu = float(st.get("cell_um", 6.0))
        loose = dict(st)
        loose.update(min_diam_um=max(0.5, 0.4 * cu), max_diam_um=max(float(st["max_diam_um"]), 6.0 * cu),
                     min_circ=0.0, min_brightness=0.0)
        for k in [k for k in loose if k.startswith("_")]:
            loose.pop(k)
        crops = []
        for (ty, tx), pr in held.items():
            lab = np.asarray(self.labels[ty * T:ty * T + pr.shape[0], tx * T:tx * T + pr.shape[1]])
            raw = np.asarray(self.work[ty * T:ty * T + pr.shape[0], tx * T:tx * T + pr.shape[1]])
            cc, ncc = ndi_label(lab == M.CELL)
            crops.append((pr, raw, lab, cc, ncc))
        n_cells = sum(c[4] for c in crops)
        thrs = [round(0.05 + 0.05 * i, 2) for i in range(17)]
        best = None
        rows = []
        for th in thrs:
            loose["threshold"] = th
            tp = fp = miss = merge = frag = 0
            good, bad = [], []
            for pr, raw, lab, cc, ncc in crops:
                objs = D.find_objects(pr, raw, self.work_um, loose)
                hits = np.zeros(ncc + 1, np.int64)
                for o in objs:
                    P = o["outline"]
                    rr, cc_ = poly_fill(P[:, 1], P[:, 0], lab.shape)
                    if len(rr) == 0:
                        continue
                    lv = lab[rr, cc_]
                    ids = np.unique(cc[rr, cc_])
                    ids = ids[ids > 0]
                    on_bg = np.mean((lv == M.BACKGROUND) | (lv == M.OTHER)) > 0.25
                    vals = (o["diam_um"], o["circ"], o["mean"], o["area_um2"])
                    if on_bg and len(ids) == 0:
                        fp += 1
                        bad.append(vals)
                    elif len(ids):
                        hits[ids] += 1
                        if len(ids) > 1:
                            merge += len(ids) - 1
                        else:
                            good.append(vals)
                h = hits[1:]
                miss += int((h == 0).sum())
                frag += int(np.maximum(h - 1, 0).sum())
                tp += int((h >= 1).sum())
            score = tp / max(1.0, tp + 0.5 * (fp + miss + merge + frag))
            rows.append((th, score, tp, fp, miss, merge, frag))
            if best is None or score > best[1] + 1e-9:
                best = (th, score, good, bad, tp, fp, miss, merge, frag)
        th, score, good, bad, tp, fp, miss, merge, frag = best
        sug = {"threshold": th}
        info = dict(n_cells=n_cells, n_tiles=len(held), score=score, tp=tp, fp=fp, miss=miss, merge=merge,
                    frag=frag, rows=rows, n_good=len(good))
        if len(good) >= 10:
            g = np.array(good, float)
            b = np.array(bad, float).reshape(-1, 4)

            def removes(col, v, below=True):
                if not len(b):
                    return 0.0
                return float(np.mean(b[:, col] < v)) if below else float(np.mean(b[:, col] > v))
            if elong:
                a_lo = float(np.percentile(g[:, 3], 3)) * 0.9
                a_hi = float(np.percentile(g[:, 3], 90))
                sug["min_area_um2"] = round(max(0.1, a_lo), 1)
                sug["max_area_um2"] = round(max(a_hi, a_lo + 1), 1)
            else:
                d_lo = max(0.4 * cu, math.floor(float(np.percentile(g[:, 0], 5)) * 0.9 * 2) / 2)
                d_hi = math.ceil(float(np.percentile(g[:, 0], 99)) * 1.15)
                sug["min_diam_um"] = max(0.5, d_lo)
                sug["max_diam_um"] = float(max(d_hi, d_lo + 1))
                info["typical_diam"] = float(np.median(g[:, 0]))
                c_lo = float(np.nanpercentile(g[:, 1], 3)) - 0.02
                c_lo = math.floor(max(0.0, c_lo) * 20) / 20
                info["circ_removes_bg"] = removes(1, c_lo)
                if info["circ_removes_bg"] >= 0.15:     # otherwise leave the roundness as it is
                    sug["min_circ"] = c_lo
            b_lo = math.floor(max(0.0, float(np.nanpercentile(g[:, 2], 3)) * 0.95))
            info["bright_removes_bg"] = removes(2, b_lo)
            if info["bright_removes_bg"] >= 0.15:
                sug["min_brightness"] = float(b_lo)
            info["size_removes_bg"] = removes(0, sug.get("min_diam_um", 0)) if not elong else 0.0
        return sug, info

    def training_signature(self):
        """Changes whenever the labels or the model's own samples change (same signature = same model)."""
        h = hashlib.md5()
        if self.labels is not None:
            h.update(np.ascontiguousarray(self.labels[::2, ::2]).tobytes())
        h.update(str((self.model.path, len(self.model.y), self.model.settings.get("cell_um"),
                      self.model.settings.get("balanced", False))).encode())
        return h.hexdigest()

    def has_model(self):
        return self.model.rf is not None

    def use_model(self, model):
        """Switch to a loaded model (keeps this image's labels)."""
        self.model = model
        if model.rf is not None:
            model.rf.n_jobs = 1
        self.gen += 1

    # ---------------- prediction ----------------
    def tile_in_mask(self, ty, tx):
        if self.mask is None:   # no contour: skip tiles that are empty (black surround)
            return bool(np.asarray(self.work[ty * F.TILE:(ty + 1) * F.TILE:8, tx * F.TILE:(tx + 1) * F.TILE:8]).max() > 0)
        return bool(self.mask[ty * F.TILE:(ty + 1) * F.TILE, tx * F.TILE:(tx + 1) * F.TILE].any())

    def predict_tile(self, ty, tx, gen=None):
        gen = self.gen if gen is None else gen
        if self.model.rf is None:
            return False
        ft = self.tile_feats(ty, tx)
        pr = self.model.predict(ft.astype(np.float32))
        if gen != self.gen:
            return False
        # painted background is never a cell, whatever the model says
        lab = np.asarray(self.labels[ty * F.TILE:ty * F.TILE + pr.shape[0], tx * F.TILE:tx * F.TILE + pr.shape[1]])
        bg = (lab == M.BACKGROUND) | (lab == M.OTHER) | (lab == M.BETWEEN)
        if bg.any():
            pr = pr.copy()
            pr[bg] = 0
        self.prob[ty * F.TILE:ty * F.TILE + pr.shape[0], tx * F.TILE:tx * F.TILE + pr.shape[1]] = pr
        self.tile_gen[ty, tx] = gen
        return True

    def predict_tiles(self, tiles, on_tile=None, cancelled=None):
        gen = self.gen

        def one(t):
            if cancelled and cancelled():
                return
            if self.tile_gen[t] == gen:
                return
            if self.predict_tile(t[0], t[1], gen) and on_tile:
                on_tile(t)
        with ThreadPoolExecutor(N_THREADS) as ex:
            list(ex.map(one, tiles))

    def predict_all(self, progress=None, cancelled=None):
        nty, ntx = self.n_tiles()
        tiles = [(a, b) for a in range(nty) for b in range(ntx) if self.tile_in_mask(a, b)]
        done = [0]

        def tick(_):
            done[0] += 1
            if progress:
                progress("Predicting cells over the whole image...", done[0] / max(1, len(tiles)))
        todo = [t for t in tiles if self.tile_gen[t] != self.gen]
        done[0] = len(tiles) - len(todo)
        self.predict_tiles(todo, tick, cancelled)
        self.prob.flush()
        np.save(self._gen_path, self.tile_gen)

    # ---------------- detection ----------------
    def detect(self, progress=None):
        self.objs = D.find_objects(self.prob, self.work, self.work_um, self.search_settings(), self.count_mask(), progress)
        self._save_objs()
        return self.objs

    def _objs_path(self):
        return os.path.join(self.dir, "candidates_%s.npz" % self._tag)

    @staticmethod
    def objs_to_num(o):
        return np.array([[a["cx"], a["cy"], a["area_um2"], a["diam_um"], a["circ"], a["mean"], a["prob"],
                          a["major_um"], a["minor_um"]] for a in o], np.float64).reshape(-1, 9)

    def _save_objs(self):
        o = self.objs
        self.objs_num = self.objs_to_num(o)
        self.state["detect_key"] = M.detect_key(self.model.settings)
        np.savez_compressed(self._objs_path(), num=self.objs_num,
                            n=np.array([len(a["outline"]) for a in o], np.int64),
                            pts=np.concatenate([a["outline"] for a in o]) if o else np.zeros((0, 2)))
        self.save_state()

    def detect_stale(self):
        """True when the search settings changed since the whole image was last searched."""
        return bool(self.objs) and self.state.get("detect_key") != M.detect_key(self.model.settings)

    def detect_region(self, rect, settings=None):
        """Search only part of the image (working pixels x0, y0, x1, y1) with the current settings:
        a quick preview while the settings are changed. Returns (objs, num) with image-wide coordinates."""
        x0, y0, x1, y1 = [int(round(v)) for v in rect]
        H, W = self.prob.shape
        st = self.model.settings if settings is None else settings
        dmax = max(float(st["max_diam_um"]), 3.0 * math.sqrt(M.area_limits(st)[1]) if st.get("elongated") else 0.0)
        m = int(math.ceil(dmax * 2.0 / self.work_um)) + 8
        X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
        if X1 <= X0 or Y1 <= Y0:
            return [], np.zeros((0, 9))
        cm = self.count_mask()
        mk = None if cm is None else np.asarray(cm[Y0:Y1, X0:X1])
        ss = self.search_settings(st)
        ss["_thr_offset"] = (Y0, X0)
        objs = D.find_objects(np.asarray(self.prob[Y0:Y1, X0:X1]), np.asarray(self.work[Y0:Y1, X0:X1]),
                              self.work_um, ss, mk)
        out = []
        for o in objs:
            o["cx"] += X0
            o["cy"] += Y0
            o["outline"] = o["outline"] + np.array([X0, Y0], float)
            if x0 <= o["cx"] < x1 and y0 <= o["cy"] < y1:
                out.append(o)
        return out, self.objs_to_num(out)

    def _load_objs(self):
        self.objs = []
        self.objs_num = np.zeros((0, 9))
        try:
            d = np.load(self._objs_path())
        except Exception:
            return
        num = d["num"]
        if num.shape[1] < 9:   # saved by an older version: no length / width
            num = np.column_stack([num, num[:, 3], num[:, 3]])
        self.objs_num = num
        ends = np.cumsum(d["n"])
        pts = d["pts"]
        for row, k1, n in zip(num, ends, d["n"]):
            self.objs.append(dict(cx=row[0], cy=row[1], area_um2=row[2], diam_um=row[3], circ=row[4], mean=row[5],
                                  prob=row[6], major_um=row[7], minor_um=row[8], outline=pts[k1 - n:k1]))
        # saved by v0.5 or older: assume the saved search and cells match the saved settings
        self.state.setdefault("detect_key", M.detect_key(self.model.settings))
        if self.state.get("cells_from") == "detection":
            self.state.setdefault("cells_key", self.filter_key())

    def pass_mask(self, a=None):
        """Which candidates pass the size / roundness / brightness sliders (vectorised)."""
        a = self.objs_num if a is None else a
        st = self.model.settings
        if len(a) == 0:
            return np.zeros(0, bool)
        gf = self.group_filters(a)
        if gf is not None:
            return (a[:, 5] >= gf["min_brightness"]) & (a[:, 3] >= gf["min_diam_um"]) & \
                (a[:, 3] <= st["max_diam_um"]) & (a[:, 4] >= gf["min_circ"])
        ok = a[:, 5] >= st.get("min_brightness", 0.0)
        if st.get("elongated"):
            a0, a1 = M.area_limits(st)
            return ok & (a[:, 2] >= a0) & (a[:, 2] <= 2 * a1)
        return ok & (a[:, 3] >= st["min_diam_um"]) & (a[:, 3] <= st["max_diam_um"]) & (a[:, 4] >= st.get("min_circ", 0.0))

    def clump_mask(self, a=None):
        """Long-shape mode: candidates larger than the largest area of a single cell."""
        a = self.objs_num if a is None else a
        st = self.model.settings
        if len(a) == 0 or not st.get("elongated"):
            return np.zeros(len(a), bool)
        return a[:, 2] > M.area_limits(st)[1]

    def passing(self):
        m = self.pass_mask()
        return [o for o, k in zip(self.objs, m) if k]

    # ---------------- cells for review / export (image pixel coordinates) ----------------
    def cells_from_detection(self):
        f = self.f
        ok = self.pass_mask()
        cl = self.clump_mask()
        cells = []
        for o, k, c in zip(self.objs, ok, cl):
            if not k:
                continue
            cells.append(dict(x=o["cx"] * f, y=o["cy"] * f, outline=o["outline"] * f, status="keep",
                                   src="clump" if c else "auto",
                                   area_um2=o["area_um2"], diam_um=o["diam_um"], circ=o["circ"], mean=o["mean"],
                                   major_um=o["major_um"], minor_um=o["minor_um"]))
        self._xy = None
        self.cells = cells     # swapped in whole, so a redraw never sees a half-built list
        self.state["review"] = None
        self.state["cells_from"] = "detection"
        self.state["cells_key"] = self.filter_key()
        self.save_cells()

    def cells_manual(self):
        """Start an empty list of cells: every cell is added by hand in the review."""
        self._xy = None
        self.cells = []
        self.state["review"] = None
        self.state["cells_from"] = "manual"
        self.save_cells()

    def is_manual(self):
        return self.state.get("cells_from") == "manual"

    def filter_key(self):
        """Everything the list of cells for the review depends on (search + filters)."""
        st = self.model.settings
        return [self.state.get("detect_key"), len(self.objs), self.fit_id()] + [
            round(float(st.get(k, 0)), 4) for k in ("min_diam_um", "max_diam_um", "min_circ", "min_brightness",
                                                    "min_area_um2", "max_area_um2", "elongated")]

    def cells_stale(self):
        """The cells for the review were made with other filters (and no review has been started)."""
        return (bool(self.objs) and self.state.get("cells_from") == "detection" and not self.state.get("review")
                and self.state.get("cells_key") != self.filter_key())

    def cells_from_roi_zip(self, path):
        cells = []
        um = self.um_per_px
        for name, P in roi_io.read_rois(path):
            if len(P) < 3:
                c = P.mean(axis=0)
                P = D.circle_outline(c[0], c[1], 5.0 / um)
            a = roi_io.poly_area(P) * um * um
            c = roi_io.poly_centroid(P)
            ext = (P.max(axis=0) - P.min(axis=0)) * um
            cells.append(dict(x=float(c[0]), y=float(c[1]), outline=P, status="keep", src="file", area_um2=a,
                                   diam_um=2 * math.sqrt(a / math.pi), circ=float("nan"), mean=float("nan"),
                                   major_um=float(ext.max()), minor_um=float(ext.min())))
        # a contour saved in the same zip is far larger than a cell: leave it out
        if len(cells) > 3:
            med = float(np.median([c["area_um2"] for c in cells]))
            cells = [c for c in cells if c["area_um2"] < 400 * med]
        self._xy = None
        self.cells = cells
        self.state["review"] = None
        self.state["cells_from"] = os.path.basename(path)
        self.save_cells()

    def mean_diam_um(self):
        if getattr(self, "_md", None) is not None and self._md[0] == self._n_static:
            return self._md[1]
        d = [c["diam_um"] for c in self.cells[:self._n_static]]
        if d:
            v = float(np.mean(d))
        else:
            st = self.model.settings
            v = 0.5 * (st["min_diam_um"] + st["max_diam_um"])
        self._md = (self._n_static, v)
        return v

    def add_cell(self, x, y, diam_um):
        r = diam_um / 2 / self.um_per_px
        c = dict(x=float(x), y=float(y), outline=D.circle_outline(x, y, r), status="keep", src="added",
                 area_um2=math.pi * (diam_um / 2) ** 2, diam_um=diam_um, circ=1.0, mean=self.mean_in_circle(x, y, r),
                 major_um=diam_um, minor_um=diam_um)
        self.cells.append(c)
        return c

    def mean_in_circle(self, x, y, r):
        a = self.src.read(0, y - r, y + r + 1, x - r, x + r + 1)
        return float(a.mean()) if a.size else float("nan")

    def _cells_path(self):
        return os.path.join(self.dir, "cells.npz")

    # The found cells (static: outlines never change) are written once; the review only rewrites a
    # small file with each cell's status and the added cells, so autosave stays fast with 100,000 ROIs.
    def save_cells(self):
        c = self.cells
        self._n_static = len(c)
        self._md = None
        self._xy = None
        np.savez_compressed(self._cells_path() + ".tmp.npz",
                            num=np.array([[a["x"], a["y"], a["area_um2"], a["diam_um"], a["circ"], a["mean"],
                                           a["major_um"], a["minor_um"]] for a in c], np.float64).reshape(-1, 8),
                            src=np.array([a["src"] for a in c], dtype="U10"),
                            n=np.array([len(a["outline"]) for a in c], np.int64),
                            pts=np.concatenate([a["outline"] for a in c]) if c else np.zeros((0, 2)))
        os.replace(self._cells_path() + ".tmp.npz", self._cells_path())
        self.save_review_cells()

    def _review_cells_path(self):
        return os.path.join(self.dir, "cells_review.npz")

    def save_review_cells(self):
        ns = self._n_static
        added = self.cells[ns:]
        np.savez_compressed(self._review_cells_path() + ".tmp.npz", n_static=ns,
                            status=np.array([a["status"] for a in self.cells], dtype="U10"),
                            added=np.array([[a["x"], a["y"], a["diam_um"], a["mean"]] for a in added],
                                           np.float64).reshape(-1, 4))
        os.replace(self._review_cells_path() + ".tmp.npz", self._review_cells_path())
        self.save_state()

    def load_cells(self):
        self.cells = []
        self._n_static = 0
        self._md = None
        self._xy = None
        try:
            d = np.load(self._cells_path())
        except Exception:
            return False
        num = d["num"]
        if num.shape[1] < 8:
            num = np.column_stack([num, num[:, 3], num[:, 3]])
        old_status = d["status"] if "status" in d.files else None
        ends = np.cumsum(d["n"])
        pts = d["pts"]
        for i, (row, sr, k1, n) in enumerate(zip(num, d["src"], ends, d["n"])):
            self.cells.append(dict(x=row[0], y=row[1], area_um2=row[2], diam_um=row[3], circ=row[4], mean=row[5],
                                   major_um=row[6], minor_um=row[7],
                                   status=str(old_status[i]) if old_status is not None else "keep", src=str(sr),
                                   outline=pts[k1 - n:k1]))
        self._n_static = len(self.cells)
        try:
            r = np.load(self._review_cells_path())
            if int(r["n_static"]) == self._n_static:
                st = r["status"]
                for a in r["added"]:
                    c = self.add_cell(a[0], a[1], a[2])
                    c["mean"] = a[3]
                for c, v in zip(self.cells, st):
                    c["status"] = str(v)
        except Exception:
            pass
        return True

    def xy(self):
        """(x, y) arrays of every cell, rebuilt only when cells are added or removed from the list."""
        c = self.cells
        if getattr(self, "_xy", None) is None or len(self._xy[0]) != len(c) or self._xy[2] is not c:
            self._xy = (np.array([c["x"] for c in self.cells], float), np.array([c["y"] for c in self.cells], float), c)
        return self._xy[:2]

    def status_codes(self, cells=None):
        """0 keep, 1 rejected, 2 removed, for every cell."""
        cells = self.cells if cells is None else cells
        code = {"keep": 0, "rejected": 1, "removed": 2}
        return np.fromiter((code[c["status"]] for c in cells), np.int8, len(cells))

    def counts(self):
        st = self.status_codes()
        ns = self._n_static
        k = int((st[:ns] == 0).sum())
        a = int((st[ns:] == 0).sum())
        return dict(kept=k, added=a, rejected=int((st == 1).sum()), removed=int((st[:ns] == 2).sum()), total=k + a)

    # ---------------- review boxes ----------------
    def make_boxes(self, box_um=500.0):
        """Boxes (x0, y0, x1, y1 in image px) that touch the retina, row by row (alternate rows reversed,
        so that neighbours in the list are neighbours on the retina). Also returns, for each box, the
        fraction of it that lies inside the outline."""
        from matplotlib.path import Path
        H, W = self.src.shape
        b = box_um / self.um_per_px
        c = self.state.get("contour")
        if c:
            P = np.asarray(c, float)
            xa, ya = max(0.0, P[:, 0].min()), max(0.0, P[:, 1].min())
            xb, yb = min(float(W), P[:, 0].max()), min(float(H), P[:, 1].max())
            path = Path(P)
        else:
            xa, ya, xb, yb = 0.0, 0.0, float(W), float(H)
            path = None
        nx, ny = max(1, math.ceil((xb - xa) / b)), max(1, math.ceil((yb - ya) / b))
        cx, cy = self.xy()
        has = np.zeros((ny, nx), bool)
        if len(cx):
            i = np.floor((cx - xa) / b).astype(int)
            j = np.floor((cy - ya) / b).astype(int)
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            has[j[ok], i[ok]] = True
        ns = 7
        off = (np.arange(ns) + 0.5) / ns
        if path is not None:
            gx = xa + (np.arange(nx)[:, None] + off[None, :]).ravel() * b
            gy = ya + (np.arange(ny)[:, None] + off[None, :]).ravel() * b
            GX, GY = np.meshgrid(gx, gy)
            ins = path.contains_points(np.column_stack([GX.ravel(), GY.ravel()])).reshape(len(gy), len(gx))
            frac = ins.reshape(ny, ns, nx, ns).mean(axis=(1, 3))
        else:   # no outline: the tissue is taken to be where cells were found
            frac = has.astype(float)
        boxes, fracs = [], []
        for j in range(ny):
            cols = range(nx) if j % 2 == 0 else range(nx - 1, -1, -1)
            for i in cols:
                if frac[j, i] >= 0.05 or has[j, i]:
                    x0, y0 = xa + i * b, ya + j * b
                    boxes.append([x0, y0, min(x0 + b, float(W)), min(y0 + b, float(H))])
                    fracs.append(float(frac[j, i]))
        return boxes, fracs

    @staticmethod
    def sample_boxes(boxes, fracs, percent):
        """Indices of boxes on a regular lattice over the retina that together cover about `percent` %
        of the outline area. Boxes mostly inside the outline are used (edge slivers are left out)."""
        if not len(boxes):
            return []
        B = np.asarray(boxes, float)
        fr = np.asarray(fracs, float)
        w = float((B[:, 2] - B[:, 0]).max())
        gi = np.round((B[:, 0] - B[:, 0].min()) / w).astype(int)
        gj = np.round((B[:, 1] - B[:, 1].min()) / w).astype(int)
        good = fr >= 0.6
        if not good.any():
            good = fr > 0
        step = math.sqrt(100.0 / max(0.01, min(100.0, percent)))
        want = fr.sum() * min(100.0, percent) / 100.0
        best = None
        for oy in np.linspace(0, 1, 4, endpoint=False):       # try a few lattice offsets, keep the closest
            for ox in np.linspace(0, 1, 4, endpoint=False):
                ii = set(np.floor((np.arange(0, gi.max() / step + 2) + ox) * step).astype(int).tolist())
                jj = set(np.floor((np.arange(0, gj.max() / step + 2) + oy) * step).astype(int).tolist())
                pick = [k for k in range(len(B)) if good[k] and gi[k] in ii and gj[k] in jj]
                err = abs(fr[pick].sum() - want)
                if pick and (best is None or err < best[0]):
                    best = (err, pick)
        return best[1] if best else [int(np.argmax(fr))]

    @property
    def roi_dir(self):
        """All saved ROI files (zips, measurements, review log) go in <image>_cellcount/ROIs/."""
        return os.path.join(imageio.default_project_dir(self.image_path), "ROIs")

    def out_paths(self):
        os.makedirs(self.roi_dir, exist_ok=True)
        base = os.path.join(self.roi_dir, self.stem)
        return dict(rois=base + "_ROIs.zip", reviewed=base + "_reviewed_ROIs.zip", removed=base + "_removed_ROIs.zip",
                    csv=base + "_cells.csv", log=base + "_review_log.csv")

    def export(self, reviewed=True):
        """Write the ROI zip (+ removed zip and measurements). Returns the paths written."""
        p = self.out_paths()
        kept = [c for c in self.cells if c["status"] == "keep"]
        gone = [c for c in self.cells if c["status"] in ("rejected", "removed") and c["src"] != "added"]
        zp = p["reviewed"] if reviewed else p["rois"]
        names = ["%06d%s" % (i + 1, "_added" if c["src"] == "added" else "") for i, c in enumerate(kept)]
        roi_io.write_zip(zp, [c["outline"] for c in kept], names)
        written = [zp]
        if reviewed and gone:
            roi_io.write_zip(p["removed"], [c["outline"] for c in gone])
            written.append(p["removed"])
        um = self.um_per_px
        with open(p["csv"], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["roi", "x_px", "y_px", "x_um", "y_um", "area_um2", "diameter_um", "length_um", "width_um",
                        "circularity", "mean_grey", "source"])
            for n, c in zip(names, kept):
                w.writerow([n, "%.1f" % c["x"], "%.1f" % c["y"], "%.2f" % (c["x"] * um), "%.2f" % (c["y"] * um),
                            "%.2f" % c["area_um2"], "%.2f" % c["diam_um"], "%.2f" % c["major_um"],
                            "%.2f" % c["minor_um"], "%.3f" % c["circ"], "%.2f" % c["mean"], c["src"]])
        written.append(p["csv"])
        e = self.estimate()
        if e is not None:
            ep = os.path.join(self.roi_dir, "%s_%s_group_estimate.csv" % (self.stem_image, _safe(self.channel_name)))
            with open(ep, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["group", "cells_found", "checked_areas", "true_in_checked", "found_in_checked", "correction",
                            "estimated_cells"])
                for r in e["rows"]:
                    w.writerow([r["group"] + 1, r["found"], r["checked"], r["true"], r["found_checked"],
                                "%.3f" % r["factor"], "%.0f" % (r["found"] * r["factor"])])
                w.writerow([])
                w.writerow(["total found", e["found"]])
                w.writerow(["estimated total", "%.0f" % e["total"]])
                w.writerow(["likely range (90%)", "%.0f" % e["lo"], "%.0f" % e["hi"]])
            written.append(ep)
        return written

    def review_stats(self, boxes, fracs, done):
        """Per-box numbers for the reviewed boxes and the estimate for the whole retina."""
        cx, cy = self.xy()
        st = self.status_codes()
        ns = self._n_static
        auto = np.arange(len(cx)) < ns
        um = self.um_per_px
        rows = []
        tot = dict(auto=0, kept=0, rejected=0, removed=0, added=0, area=0.0)
        for i in sorted(done):
            x0, y0, x1, y1 = boxes[i]
            m = (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
            r = dict(box=i + 1, x0=x0, y0=y0, w=x1 - x0, h=y1 - y0,
                     auto=int((m & auto).sum()), kept=int((m & auto & (st == 0)).sum()),
                     rejected=int((m & auto & (st == 1)).sum()), removed=int((m & auto & (st == 2)).sum()),
                     added=int((m & ~auto & (st == 0)).sum()),
                     area=(x1 - x0) * (y1 - y0) * um * um * fracs[i])
            rows.append(r)
            for k in tot:
                tot[k] += r[k]
        n_auto_all = int(ns)
        final_in = tot["kept"] + tot["added"]
        ratio = final_in / tot["auto"] if tot["auto"] else float("nan")
        all_area = sum((b[2] - b[0]) * (b[3] - b[1]) * um * um * f for b, f in zip(boxes, fracs))
        return dict(rows=rows, tot=tot, n_boxes=len(boxes), n_done=len(done), n_auto_all=n_auto_all,
                    final_in=final_in, ratio=ratio, estimate=n_auto_all * ratio if tot["auto"] else float("nan"),
                    area_done=tot["area"], area_all=all_area,
                    pct=100.0 * tot["area"] / all_area if all_area else 0.0)

    def write_review_log(self, boxes, fracs, done):
        p = self.out_paths()["log"]
        um = self.um_per_px
        s = self.review_stats(boxes, fracs, done)
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["box", "x_px", "y_px", "width_px", "height_px", "x_um", "y_um", "area_inside_outline_um2",
                        "found_automatically", "kept", "marked_wrong", "removed", "added", "cells_after_review"])
            for r in s["rows"]:
                w.writerow([r["box"], int(r["x0"]), int(r["y0"]), int(r["w"]), int(r["h"]), "%.1f" % (r["x0"] * um),
                            "%.1f" % (r["y0"] * um), "%.0f" % r["area"], r["auto"], r["kept"], r["rejected"],
                            r["removed"], r["added"], r["kept"] + r["added"]])
            w.writerow([])
            w.writerow(["boxes reviewed", s["n_done"], "of", s["n_boxes"]])
            w.writerow(["outline area reviewed (%)", "%.1f" % s["pct"]])
            w.writerow(["found automatically in the reviewed boxes", s["tot"]["auto"]])
            w.writerow(["cells after review in the reviewed boxes", s["final_in"]])
            w.writerow(["correction factor (after / automatic)", "%.4f" % s["ratio"]])
            w.writerow(["found automatically on the whole retina", s["n_auto_all"]])
            w.writerow(["estimated cells on the whole retina (automatic x factor)", "%.0f" % s["estimate"]])
        return p, s

    def corrections_to_labels(self):
        """Turn ROIs marked wrong or removed in the review into background labels. Returns how many."""
        n = 0
        for c in self.cells:
            if c["status"] in ("rejected", "removed") and c["src"] != "added":
                r = max(1.0, 0.35 * c["diam_um"] / self.um_per_px)
                self.paint(c["x"], c["y"], c["x"], c["y"], r, M.BACKGROUND, record=False)
                n += 1
        # added cells are not painted as cells: their circles are not the real cell outlines
        self.labels.flush()
        return n

    def flush(self):
        for a in (self.labels, self.prob):
            if a is not None:
                a.flush()
        if self.tile_gen is not None and self.work is not None:
            np.save(self._gen_path, self.tile_gen)
        self.save_state()

    # ---------------- RetinaMap ----------------
    @staticmethod
    def _grey8(src, lo, hi):
        """One channel at full size as 8-bit grey (filled strip by strip)."""
        lev = src.levels[0]
        H, W = lev.shape
        a = np.zeros((H, W), np.uint8)
        hi = max(hi, lo + 1e-6)
        for r in range(0, H, 1024):
            blk = np.asarray(lev[r:r + 1024]).astype(np.float32)
            a[r:r + 1024] = np.clip((blk - lo) / (hi - lo), 0, 1) * 255
        return a

    OVERLAY_COLS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (255, 255, 0), (0, 255, 255))

    def export_pictures(self, out_dir, ranges=None, progress=None):
        """A picture of every channel, plus all channels overlaid in colour, for RetinaMap
        (out_dir/pictures/<channel>.png). ranges: {channel: (dark, bright)}; default = automatic.
        Returns the list of files written."""
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        ranges = ranges or {}
        n = self.src.info["n_channels"]
        names = load_channel_names(self.image_path, n)
        d = os.path.join(out_dir, "pictures")
        os.makedirs(d, exist_ok=True)
        out, rgb = [], None
        for c in range(n):
            if progress:
                progress("Making the picture of %s for RetinaMap..." % names[c], c / (n + 1.0))
            src = self.view_source(c)
            lo, hi = ranges.get(c) or src.display_range()
            g = self._grey8(src, lo, hi)
            f = os.path.join(d, "%s.png" % _safe(names[c]))
            Image.fromarray(g, "L").save(f)
            out.append(f)
            if n > 1:
                if rgb is None:
                    rgb = np.zeros(g.shape + (3,), np.uint8)
                col = self.OVERLAY_COLS[c % len(self.OVERLAY_COLS)]
                for j in range(3):
                    if col[j]:
                        for r in range(0, g.shape[0], 2048):     # add, saturating at 255, strip by strip
                            s_ = rgb[r:r + 2048, :, j].astype(np.uint16) + g[r:r + 2048]
                            rgb[r:r + 2048, :, j] = np.minimum(s_, 255).astype(np.uint8)
            del g
        if rgb is not None:
            if progress:
                progress("Making the overlay of all channels for RetinaMap...", n / (n + 1.0))
            f = os.path.join(d, "All channels.png")
            Image.fromarray(rgb, "RGB").save(f)
            out.append(f)
        return out

    def export_for_retinamap(self, out_dir, ranges=None, progress=None):
        """Picture, contour and cells at the ORIGINAL pixel size of the image (so the ROIs also fit the
        original picture if it is swapped in RetinaMap). The folder's main picture is the channel being
        counted; every channel (and an overlay) goes into pictures/ for RetinaMap's picture choice."""
        from PIL import Image
        os.makedirs(out_dir, exist_ok=True)
        k = 1
        lo, hi = (ranges or {}).get(self.channel) or self.src.display_range()
        a = self._grey8(self.src, lo, hi)
        png = os.path.join(out_dir, "picture.png")
        Image.fromarray(a, "L").save(png)
        del a
        pics = self.export_pictures(out_dir, ranges, progress) if self.multi else []
        kept = [c for c in self.cells if c["status"] == "keep"]
        zp = os.path.join(out_dir, "cell_rois.zip")
        roi_io.write_zip(zp, [c["outline"] / k for c in kept], ["%04d" % (i + 1) for i in range(len(kept))])
        cnts = count_list(self.image_path, self.src.info["n_channels"])
        # data groups in RetinaMap are named after the channel (count) name, not the model's stain name
        stain = self.channel_name if (self.named or len(cnts) > 1 or not self.channel_name.startswith("Channel ")) else "cells"
        groups = [dict(name=stain, rois=zp, n=len(kept), channel=self.channel_name, current=True)]
        # the other counts of the same image (other channels, or other counts of this channel): their
        # saved cells go into the folder too, one data group per count
        base = imageio.default_project_dir(self.image_path)
        if len(cnts) > 1:
            for cnt in cnts:
                nm = cnt["name"]
                if cnt["channel"] == self.channel and nm == self.channel_name:
                    continue
                d = count_dir(base, nm, self.multi, cnt["extra"])
                outs = read_kept_outlines(d, self.um_per_px)
                if not outs:
                    groups.append(dict(name=nm, rois=None, n=0, channel=nm, current=False))
                    continue
                gz = os.path.join(out_dir, "cell_rois_%s.zip" % _safe(nm))
                roi_io.write_zip(gz, [o / k for o in outs], ["%04d" % (j + 1) for j in range(len(outs))])
                groups.append(dict(name=nm, rois=gz, n=len(outs), channel=nm, current=False))
        cp = None
        con = self.state.get("contour")
        if not con and self.named:   # the outline may have been drawn while another channel was open
            try:
                import glob
                for q in glob.glob(os.path.join(base, "*", "project.json")):
                    with open(q) as f:
                        con = json.load(f).get("contour") or con
            except Exception:
                pass
        if con:
            cp = os.path.join(out_dir, "contour.roi")
            roi_io.write_roi(cp, np.asarray(con) / k)
        um = self.um_per_px * k
        with open(os.path.join(out_dir, "scale.txt"), "w") as f:
            f.write("Pixel width of picture.png, contour.roi and cell_rois.zip: %.6f um per pixel\n" % um)
        return dict(png=png, rois=zp, contour=cp, um_per_px=um, n=len(kept), groups=groups, pictures=pics)
