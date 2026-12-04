"""CellCount window: open a large TIFF, paint training labels, find cells, review box by box, save ROIs."""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk

from . import __version__, formats, imageio, roi_io, sliceview, stack
from . import features as F
from . import detect as D
from . import model as M
from . import settings as S
from . import regions as R
from .project import (Project, clean_extras, count_list, load_channel_names, load_extras,
                      save_channel_names)

LABEL_COL = {M.CELL: (255, 225, 25), M.BACKGROUND: (0, 140, 255), M.OTHER: (0, 140, 255), M.BETWEEN: (255, 60, 200)}   # old "not a cell" labels are background
LABEL_HEX = {k: "#%02x%02x%02x" % v for k, v in LABEL_COL.items()}
PROB_COL = (0, 255, 120)
APP = "CellCount"
MAC = sys.platform == "darwin"
PANEL_W = 470 if MAC else 400      # macOS buttons and tabs are wider
WRAP = PANEL_W - 50


def app_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def models_dir():
    d = S.get("models_dir") or os.path.join(app_dir(), "models")
    os.makedirs(d, exist_ok=True)
    return d


# =====================================================================================
class Viewer:
    """A canvas that shows only the part of the image on screen, from the right zoom level."""

    def __init__(self, app, parent):
        self.app = app
        self.c = tk.Canvas(parent, bg="black", highlightthickness=0, cursor="crosshair")
        self.cx = self.cy = 0.0
        self.scale = 1.0
        self.photo = None
        self.img_item = None
        self._pending = None
        self.lo, self.hi = 0.0, 255.0
        self.view_tiles = []
        self.c.bind("<Configure>", lambda e: self.request())

    # ---- geometry ----
    def size(self):
        return max(2, self.c.winfo_width()), max(2, self.c.winfo_height())

    def to_canvas(self, x, y):
        cw, ch = self.size()
        return (x - self.cx) * self.scale + cw / 2, (y - self.cy) * self.scale + ch / 2

    def to_image(self, px, py):
        cw, ch = self.size()
        return (px - cw / 2) / self.scale + self.cx, (py - ch / 2) / self.scale + self.cy

    def view_rect(self):
        cw, ch = self.size()
        return (self.cx - cw / 2 / self.scale, self.cy - ch / 2 / self.scale,
                self.cx + cw / 2 / self.scale, self.cy + ch / 2 / self.scale)

    def fit(self, rect=None, margin=1.0):
        p = self.app.proj
        if p is None:
            return
        if rect is None:
            rect = (0, 0, p.src.width, p.src.height)
        cw, ch = self.size()
        x0, y0, x1, y1 = rect
        self.cx, self.cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.scale = min(cw / max(1.0, (x1 - x0)), ch / max(1.0, (y1 - y0))) * margin
        self.request()

    def zoom(self, factor, px=None, py=None):
        p = self.app.proj
        if p is None:
            return
        cw, ch = self.size()
        if px is None:
            px, py = cw / 2, ch / 2
        ix, iy = self.to_image(px, py)
        smin = min(cw / p.src.width, ch / p.src.height) * 0.5
        self.scale = max(smin, min(40.0, self.scale * factor))
        self.cx = ix - (px - cw / 2) / self.scale
        self.cy = iy - (py - ch / 2) / self.scale
        self.request()
        self.app.view_changed()

    def pan(self, dx, dy):
        self.cx -= dx / self.scale
        self.cy -= dy / self.scale
        self.request()

    # ---- drawing ----
    def request(self):
        if self._pending is None:
            self._pending = self.c.after_idle(self.render)

    @staticmethod
    def _sample(arr, k, rect, dw, dh, resample, lut=None, coarse=False):
        """Resample the part of `arr` (one arr pixel = k image pixels) covering image rect."""
        ix0, iy0, ix1, iy1 = rect
        a0, b0 = int(math.floor(iy0 / k)), int(math.floor(ix0 / k))
        a1, b1 = min(arr.shape[0], int(math.ceil(iy1 / k))), min(arr.shape[1], int(math.ceil(ix1 / k)))
        a0, b0 = max(0, min(a0, arr.shape[0] - 1)), max(0, min(b0, arr.shape[1] - 1))
        a1, b1 = max(a1, a0 + 1), max(b1, b0 + 1)
        st = max(1, int((b1 - b0) / (dw * 1.5))) if coarse else 1
        crop = np.asarray(arr[a0:a1:st, b0:b1:st])
        if lut is not None:
            crop = lut(crop)
        im = Image.fromarray(crop)
        box = (max(0.0, (ix0 / k - b0) / st), max(0.0, (iy0 / k - a0) / st),
               min(float(crop.shape[1]), (ix1 / k - b0) / st), min(float(crop.shape[0]), (iy1 / k - a0) / st))
        if box[2] - box[0] < 1e-6 or box[3] - box[1] < 1e-6:
            return np.zeros((dh, dw), np.uint8), (a0, a1, b0, b1, st)
        return np.asarray(im.resize((dw, dh), resample, box=box)), (a0, a1, b0, b1, st)

    def _lut(self, a, rng=None):
        lo, hi = rng if rng is not None else (self.lo, self.hi)
        hi = max(hi, lo + 1e-6)
        if a.dtype == np.uint8:
            t = np.clip((np.arange(256, dtype=np.float32) - lo) / (hi - lo), 0, 1) * 255
            return t.astype(np.uint8)[a]
        return (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

    def render(self):
        self._pending = None
        app, p = self.app, self.app.proj
        cw, ch = self.size()
        if p is None:
            self.c.delete("all")
            self.img_item = None
            self.c.create_text(cw / 2, ch / 2, fill="#bbbbbb", font=("Helvetica", 15),
                               text="Open an image to start  (1 Image  >  Open image...)")
            return
        s = self.scale
        x0, y0, x1, y1 = self.view_rect()
        W, H = p.src.width, p.src.height
        ix0, iy0, ix1, iy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
        out = np.zeros((ch, cw, 3), np.uint8)
        self.view_tiles = []
        if ix1 > ix0 and iy1 > iy0:
            dx0, dy0 = int(round((ix0 - x0) * s)), int(round((iy0 - y0) * s))
            dx1, dy1 = min(cw, int(round((ix1 - x0) * s))), min(ch, int(round((iy1 - y0) * s)))
            dw, dh = dx1 - dx0, dy1 - dy0
            if dw > 0 and dh > 0:
                rect = (ix0, iy0, ix1, iy1)
                lvl = p.src.level_for(s)
                k = 2 ** lvl
                rs = Image.NEAREST if s * k >= 3 else Image.BILINEAR
                chans = app.view_channels()
                if len(chans) == 1 and chans[0][1] is None:
                    src, _, rng = chans[0]
                    base, _ = self._sample(src.levels[min(lvl, len(src.levels) - 1)], k, rect, dw, dh, rs,
                                           lambda a: self._lut(a, rng))
                    rgb = np.repeat(base[:, :, None], 3, axis=2).astype(np.float32)
                else:      # several channels on top of each other, each in its own colour
                    rgb = np.zeros((dh, dw, 3), np.float32)
                    for src, col, rng in chans:
                        base, _ = self._sample(src.levels[min(lvl, len(src.levels) - 1)], k, rect, dw, dh, rs,
                                               lambda a: self._lut(a, rng))
                        rgb += base[:, :, None].astype(np.float32) * (np.array(col, np.float32) / 255.0)
                    np.clip(rgb, 0, 255, out=rgb)
                if p.work is not None and not app.hide_all:
                    f = p.f
                    # prediction
                    if app.show_prob.get() and p.gen > 0 and app.mode in ("train", "find"):
                        rows = np.arange(*self._rng(iy0, iy1, f, p.prob.shape[0]))
                        cols = np.arange(*self._rng(ix0, ix1, f, p.prob.shape[1]))
                        stp = max(1, int(len(cols) / (dw * 1.5)))
                        rows, cols = rows[::stp], cols[::stp]
                        if len(rows) and len(cols):
                            crop = np.asarray(p.prob[rows[0]:rows[-1] + 1:stp, cols[0]:cols[-1] + 1:stp])
                            valid = p.tile_gen[np.ix_(rows // F.TILE, cols // F.TILE)] == p.gen
                            crop = np.where(valid[:crop.shape[0], :crop.shape[1]], crop, 0).astype(np.uint8)
                            box = (max(0.0, (ix0 / f - cols[0]) / stp), max(0.0, (iy0 / f - rows[0]) / stp),
                                   min(float(crop.shape[1]), (ix1 / f - cols[0]) / stp),
                                   min(float(crop.shape[0]), (iy1 / f - rows[0]) / stp))
                            pr = np.asarray(Image.fromarray(crop).resize((dw, dh), Image.BILINEAR, box=box))
                            a = (pr.astype(np.float32) / 255.0) * app.opacity.get()
                            a[pr < 26] = 0
                            a = a[:, :, None]
                            rgb = rgb * (1 - a) + np.array(PROB_COL, np.float32) * a
                    # painted labels
                    if app.show_labels.get() and app.mode in ("train", "find"):
                        lab, _ = self._sample(p.labels, f, rect, dw, dh, Image.NEAREST, coarse=True)
                        if lab.any():
                            la = min(1.0, app.opacity.get() + 0.2)
                            for v, col in LABEL_COL.items():
                                m = lab == v
                                if m.any():
                                    rgb[m] = rgb[m] * (1 - la) + np.array(col, np.float32) * la
                # the map: tiles tinted by group
                if app.mode == "map" and app.show_map.get() and p.work is not None and p.has_map() and not app.hide_all:
                    f = p.f
                    ex = p.excluded_groups()
                    et = p.excluded_tiles()
                    for ti, ((ty0, tx0, ty1, tx1), g) in enumerate(zip(p.tiles, p.tile_group)):
                        a0, a1 = int(round((tx0 * f - ix0) * s)), int(round((tx1 * f - ix0) * s))
                        b0, b1 = int(round((ty0 * f - iy0) * s)), int(round((ty1 * f - iy0) * s))
                        if a1 <= 0 or b1 <= 0 or a0 >= dw or b0 >= dh:
                            continue
                        a0c, b0c, a1c, b1c = max(0, a0), max(0, b0), min(dw, a1), min(dh, b1)
                        blk = rgb[b0c:b1c, a0c:a1c]
                        if int(g) in ex or ti in et:
                            blk *= 0.35
                        else:
                            blk *= 0.62
                            blk += np.array(R.GROUP_COLOURS[int(g) % len(R.GROUP_COLOURS)], np.float32) * 0.38
                        if a0 >= 0:
                            rgb[b0c:b1c, a0c:a0c + 1] = 0
                        if b0 >= 0:
                            rgb[b0c:b0c + 1, a0c:a1c] = 0
                # dim everything outside the review box
                bx = app.review_box_rect()
                if bx is not None:
                    q0, r0 = self.to_canvas(bx[0], bx[1])
                    q1, r1 = self.to_canvas(bx[2], bx[3])
                    m = np.ones((dh, dw), bool)
                    m[max(0, int(r0) - dy0):max(0, int(r1) - dy0), max(0, int(q0) - dx0):max(0, int(q1) - dx0)] = False
                    rgb[m] *= 0.45
                out[dy0:dy1, dx0:dx1] = np.clip(rgb, 0, 255).astype(np.uint8)
                if p.work is not None:
                    f = p.f * F.TILE
                    nty, ntx = p.n_tiles()
                    ts = [(ty, tx) for ty in range(max(0, int(iy0 // f)), min(nty, int(iy1 // f) + 1))
                          for tx in range(max(0, int(ix0 // f)), min(ntx, int(ix1 // f) + 1))]
                    cxw, cyw = self.cx / f, self.cy / f
                    ts.sort(key=lambda t: (t[0] + 0.5 - cyw) ** 2 + (t[1] + 0.5 - cxw) ** 2)
                    self.view_tiles = ts
        pim = Image.fromarray(out)
        if p.work is not None or p.cells:
            try:
                app.draw_cells(pim)
                app.draw_preview_rect(pim)
            except Exception:
                traceback.print_exc()
        self.photo = ImageTk.PhotoImage(pim)
        self.c.delete("ov")
        if self.img_item is None or not self.c.find_withtag("img"):
            self.c.delete("all")
            self.img_item = self.c.create_image(0, 0, anchor="nw", image=self.photo, tags="img")
        else:
            self.c.itemconfigure(self.img_item, image=self.photo)
        app.draw_overlays()
        app.update_readout()

    @staticmethod
    def _rng(a, b, f, n):
        return max(0, int(math.floor(a / f))), min(n, int(math.ceil(b / f)))


# =====================================================================================
class ChannelDialog(simpledialog.Dialog):
    """Name the channels of an image, list extra counts (kinds of cell) per channel, and pick what to count now."""

    def __init__(self, parent, path, info):
        self.path, self.info, self.result = path, info, None
        super().__init__(parent, "Channels in %s" % formats.display_name(path))

    def body(self, m):
        n = self.info["n_channels"]
        names = load_channel_names(self.path, n)
        if self.info.get("names"):
            for i, v in enumerate(self.info["names"][:n]):
                if names[i].startswith("Channel "):
                    names[i] = v
        ex = load_extras(self.path, n)
        if n > 1:
            t = ("This image has %d channels. Name each stain, and choose the channel to count now." % n)
        else:
            t = "Name the stain. If it holds more than one kind of cell, list the other kinds below."
        t += ("\n\nOther counts: when one channel holds more than one kind of cell (for example large and small TH "
              "cells), type the extra kinds here, separated by commas. Each kind is counted separately, with its own "
              "painting, model and cells, and is its own group in RetinaMap.")
        ttk.Label(m, text=t, wraplength=520, justify="left").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        ttk.Label(m, text="Stain / first count").grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(m, text="Other counts in this channel").grid(row=1, column=2, sticky="w", padx=6)
        self.pick = tk.IntVar(value=0)
        self.vars, self.xvars = [], []
        for i in range(n):
            ttk.Radiobutton(m, variable=self.pick, value=i, text="Channel %d" % (i + 1),
                            command=self._refresh).grid(row=i + 2, column=0, sticky="w")
            v = tk.StringVar(value=names[i])
            self.vars.append(v)
            ttk.Entry(m, textvariable=v, width=22).grid(row=i + 2, column=1, sticky="w", padx=6, pady=2)
            x = tk.StringVar(value=", ".join(ex.get(i, [])))
            self.xvars.append(x)
            ttk.Entry(m, textvariable=x, width=30).grid(row=i + 2, column=2, sticky="w", padx=6, pady=2)
            v.trace_add("write", lambda *a: self._refresh())
            x.trace_add("write", lambda *a: self._refresh())
        r = n + 2
        ttk.Label(m, text="Count now").grid(row=r, column=0, sticky="w", pady=(8, 0))
        self.count_var = tk.StringVar()
        self.count_cb = ttk.Combobox(m, textvariable=self.count_var, state="readonly", width=24)
        self.count_cb.grid(row=r, column=1, sticky="w", padx=6, pady=(8, 0))
        self.all = tk.BooleanVar(value=False)
        ttk.Checkbutton(m, variable=self.all, text="Use these names for every image in this folder "
                        "(untick to name only this image)").grid(row=r + 1, column=0, columnspan=4, sticky="w", pady=(8, 0))
        if self.info.get("n_other", 1) > 1:
            ttk.Label(m, text="The image is a stack of %d slices. How it is made flat (the whole stack, or one "
                      "layer such as the INL) is set in the next window, and later with tab 1 > Z-stack."
                      % self.info["n_other"], wraplength=520,
                      foreground="#555").grid(row=r + 2, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self._refresh()

    def _clean(self):
        names = [v.get().strip() or "Channel %d" % (i + 1) for i, v in enumerate(self.vars)]
        raw = {i: [t for t in x.get().replace(";", ",").split(",")] for i, x in enumerate(self.xvars)}
        return names, clean_extras(names, raw)

    def _refresh(self):
        """The 'Count now' list = the picked channel's own name, then its other counts."""
        try:
            names, ex = self._clean()
            i = self.pick.get()
        except tk.TclError:
            return
        opts = [names[i]] + ex.get(i, [])
        cur = self.count_var.get()
        self.count_cb.configure(values=opts)
        self.count_var.set(cur if cur in opts else opts[0])

    def apply(self):
        names, ex = self._clean()
        save_channel_names(self.path, names, self.all.get(), ex)
        i = self.pick.get()
        cnt = self.count_var.get() or names[i]
        self.result = (i, names, cnt, cnt != names[i])


class SeriesDialog(simpledialog.Dialog):
    """Pick one image of a .lif project (or one scene of a .czi)."""

    def __init__(self, parent, path, images):
        self.path, self.images, self.result = path, images, None
        super().__init__(parent, "Images in %s" % os.path.basename(path))

    def body(self, m):
        ttk.Label(m, text="This file holds %d images. Choose the one to open (each keeps its own outline, "
                  "training and cells). For a tile scan, choose the merged image if there is one."
                  % len(self.images), wraplength=520, justify="left").pack(anchor="w", pady=(0, 6))
        f = ttk.Frame(m)
        f.pack(fill="both", expand=True)
        self.lb = tk.Listbox(f, width=80, height=min(16, max(4, len(self.images))), exportselection=False)
        sb = ttk.Scrollbar(f, orient="vertical", command=self.lb.yview)
        self.lb.configure(yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        for lab, d in self.images:
            self.lb.insert("end", "%s    (%s)" % (lab, d))
        self.lb.selection_set(0)
        self.lb.bind("<Double-Button-1>", lambda e: self.ok())
        return self.lb

    def validate(self):
        return bool(self.lb.curselection())

    def apply(self):
        self.result = self.images[self.lb.curselection()[0]][0]


class SaveModelDialog(simpledialog.Dialog):
    """Ask what to do with this image's training when a saved model is in use."""

    def __init__(self, parent, model, n_labels):
        self.model, self.n_labels, self.result = model, n_labels, None
        super().__init__(parent, "Save the model")

    def body(self, m):
        name = os.path.basename(self.model.path)
        ttk.Label(m, wraplength=430, justify="left", text=(
            "You are using the saved model \"%s\" and have added training on this image.\n\n"
            "Staining can be brighter or dimmer from day to day, so you choose whether this "
            "top-up becomes part of the model." % name)).pack(anchor="w", pady=(0, 8))
        self.v = tk.StringVar(value="add")
        for val, txt in (("add", "Add this image's training to \"%s\"" % name),
                         ("new", "Save as a new model (the old one is left as it was)"),
                         ("no", "Don't save: use the top-up for this image only")):
            ttk.Radiobutton(m, variable=self.v, value=val, text=txt).pack(anchor="w")

    def apply(self):
        self.result = self.v.get()


# =====================================================================================
class App:
    def __init__(self, root):
        self.root = root
        root.title("%s %s" % (APP, __version__))
        root.geometry("1500x900")
        self.proj = None
        self.mode = "image"
        self.busy = False
        self.hide_all = False
        self.q = queue.Queue()
        self._live_running = False
        self._live_dirty = False
        self._live_train = False
        self._view_after = None
        self._labels_dirty = False        # labels changed since the last training
        self._topup_unsaved = False       # this image's labels are not in the saved model
        self._stroke = None
        self._drag = None
        self._space = False
        self.contour_edit = None          # list of points while drawing
        self.rv = None                    # review session
        self.mark_edit = None             # "onh" / "dorsal" while waiting for a click
        self.cur_tile = None              # tile of the map that is outlined (suggested or clicked)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(60, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = self.root
        self.show_labels = tk.BooleanVar(value=True)
        self.show_prob = tk.BooleanVar(value=True)
        self.auto = tk.BooleanVar(value=True)
        self.opacity = tk.DoubleVar(value=0.45)
        self.show_map = tk.BooleanVar(value=True)
        self.tool = tk.IntVar(value=M.CELL)
        # one brush width per tool: cell body, background, eraser (µm)
        self.brush_vars = {M.CELL: tk.DoubleVar(value=4.0), M.BACKGROUND: tk.DoubleVar(value=12.0),
                           M.BETWEEN: tk.DoubleVar(value=1.5), 0: tk.DoubleVar(value=8.0)}
        self.brush_lbls = {k: tk.StringVar(value="%.1f" % v.get()) for k, v in self.brush_vars.items()}
        self.status = tk.StringVar(value="Open an image to start.")
        self.readout = tk.StringVar(value="")

        main = ttk.Frame(root)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main, width=PANEL_W)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True)
        self.right_area = right

        self.viewer = Viewer(self, right)
        self.viewer.c.pack(fill="both", expand=True)
        bar = ttk.Frame(right)
        bar.pack(fill="x")
        self.view_bar = bar
        self.bright_area = None          # tab 7: the brightness map takes the place of the picture
        ttk.Label(bar, text="Display  dark").pack(side="left", padx=(6, 2))
        self.lo_s = ttk.Scale(bar, from_=0, to=255, length=110, command=lambda v: self._contrast())
        self.lo_s.pack(side="left")
        ttk.Label(bar, text="bright").pack(side="left", padx=(8, 2))
        self.hi_s = ttk.Scale(bar, from_=0, to=255, length=160, command=lambda v: self._contrast())
        self.hi_s.pack(side="left")
        ttk.Button(bar, text="Auto", width=5, command=self.auto_contrast).pack(side="left", padx=4)
        ttk.Label(bar, text="View [V]").pack(side="left", padx=(8, 2))
        self.view_var = tk.StringVar(value="")
        self.view_cb = ttk.Combobox(bar, textvariable=self.view_var, state="readonly", width=22, values=[])
        self.view_cb.pack(side="left")
        self.view_cb.bind("<<ComboboxSelected>>", lambda e: self._view_selected())
        self.slice_bar = ttk.Frame(right)
        ttk.Label(self.slice_bar, text="Slice [PgUp / PgDn]").pack(side="left", padx=(6, 2))
        self.slice_var = tk.StringVar(value="")
        self.slice_cb = ttk.Combobox(self.slice_bar, textvariable=self.slice_var, state="disabled", width=18, values=[])
        self.slice_lbl = None
        self.slice_cb.pack(side="left")
        self.slice_cb.bind("<<ComboboxSelected>>", lambda e: self._slice_selected())
        self.zslice = None           # None = the flat picture; an int = that z-slice of the stack (tab 5 only)
        self.slice_view = None
        self._last_slice = 0
        self.view_mode = None        # None = the channel being counted, an int = another channel, "all" = overlay
        self.view_rng = {}           # channel -> (dark, bright) for the display
        self.view_opts = []
        ttk.Button(bar, text="Whole image", command=lambda: (self.viewer.fit(), self.view_changed())).pack(side="left", padx=4)
        ttk.Button(bar, text="-", width=2, command=lambda: self.viewer.zoom(1 / 1.5)).pack(side="left")
        ttk.Button(bar, text="+", width=2, command=lambda: self.viewer.zoom(1.5)).pack(side="left")
        ttk.Label(bar, textvariable=self.readout).pack(side="right", padx=8)

        sb = ttk.Frame(root)
        sb.pack(fill="x")
        self.pbar = ttk.Progressbar(sb, length=180, mode="determinate", maximum=1.0)
        self.pbar.pack(side="right", padx=6, pady=2)
        ttk.Label(sb, textvariable=self.status, anchor="w").pack(side="left", fill="x", expand=True, padx=6)

        try:      # tighter tabs so all seven labels fit whatever the window width
            ttk.Style().configure("TNotebook.Tab", padding=(6, 3))
        except tk.TclError:
            pass
        self.nb = ttk.Notebook(left)
        self.nb.pack(fill="both", expand=True, padx=4, pady=4)
        self.tabs = {}
        self.tab_inner = {}
        for key, title in (("image", "1 Image"), ("map", "2 Map"), ("train", "3 Train"), ("find", "4 Find"),
                           ("review", "5 Review"), ("save", "6 Save"), ("bright", "7 Bright")):
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=title)
            self.tabs[key] = fr
            self.tab_inner[key] = self._scrolling(fr)
        self.nb.bind("<<NotebookTabChanged>>", self._tab_changed)
        self._tab_image(self.tab_inner["image"])
        self._tab_map(self.tab_inner["map"])
        self._tab_train(self.tab_inner["train"])
        self._tab_find(self.tab_inner["find"])
        self._tab_review(self.tab_inner["review"])
        self._tab_save(self.tab_inner["save"])
        self._tab_bright(self.tab_inner["bright"])

        c = self.viewer.c
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_motion)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<Double-ButtonPress-1>", self.on_double)
        c.bind("<Triple-ButtonPress-1>", self.on_double)
        for b in (2, 3):
            c.bind("<ButtonPress-%d>" % b, self.on_press2)
            c.bind("<B%d-Motion>" % b, self.on_motion2)
            c.bind("<ButtonRelease-%d>" % b, self.on_release2)
        if MAC:
            c.bind("<Control-ButtonPress-1>", self.on_press2)
            c.bind("<Control-ButtonRelease-1>", self.on_release2)
        c.bind("<MouseWheel>", self.on_wheel)
        c.bind("<Button-4>", lambda e: self.viewer.zoom(1.2, e.x, e.y))
        c.bind("<Button-5>", lambda e: self.viewer.zoom(1 / 1.2, e.x, e.y))
        c.bind("<Motion>", self.on_hover)
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind_all(ev, self._panel_wheel, add="+")
        root.bind_all("<KeyPress>", self.on_key)
        root.bind_all("<KeyRelease>", self.on_keyup)

    def _h(self, parent, text):
        w = ttk.Label(parent, text=text, font=("Helvetica", 12, "bold"))
        w.pack(anchor="w", pady=(10, 3))
        if text.startswith("Filters"):
            self._flt_hdr = w
        return w

    def _note(self, parent, text):
        ttk.Label(parent, text=text, wraplength=WRAP, justify="left", foreground="#555").pack(anchor="w", pady=(2, 4))

    def _scrolling(self, outer):
        """A tab panel that scrolls up and down when it is taller than the window."""
        bg = ttk.Style().lookup("TFrame", "background") or None
        cv = tk.Canvas(outer, highlightthickness=0, borderwidth=0, **({"bg": bg} if bg else {}))
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        inner = ttk.Frame(cv, padding=8)
        win = cv.create_window(0, 0, window=inner, anchor="nw")

        def refresh(_=None):
            cv.configure(scrollregion=(0, 0, inner.winfo_reqwidth(), inner.winfo_reqheight()))
            need = inner.winfo_reqheight() > cv.winfo_height() > 1
            if need and not sb.winfo_ismapped():
                sb.pack(side="right", fill="y", before=cv)
            elif not need and sb.winfo_ismapped():
                sb.pack_forget()
                cv.yview_moveto(0)

        inner.bind("<Configure>", refresh)
        cv.bind("<Configure>", lambda e: (cv.itemconfigure(win, width=e.width), refresh()))
        cv.pack(side="left", fill="both", expand=True)
        cv._cc_scroll = True
        return inner

    def _panel_wheel(self, e):
        """Mouse wheel over the left panel scrolls the panel of the open tab."""
        w = e.widget
        try:
            while w is not None and not getattr(w, "_cc_scroll", False):
                w = w.master
        except Exception:
            return
        if w is None or float(w.yview()[1]) - float(w.yview()[0]) >= 0.999:
            return
        if isinstance(e.widget, (ttk.Scale, tk.Scale)):
            return
        if getattr(e, "num", None) == 4:
            step = -1
        elif getattr(e, "num", None) == 5:
            step = 1
        else:
            d = e.delta
            step = -int(d / 120) if abs(d) >= 120 else (-1 if d > 0 else 1)
        w.yview_scroll(step, "units")

    def _tab_image(self, t):
        self._h(t, "Image")
        ttk.Button(t, text="Open image...", command=self.open_image).pack(fill="x")
        self.img_info = tk.StringVar(value="No image open.")
        ttk.Label(t, textvariable=self.img_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=6)
        ttk.Button(t, text="Change µm per pixel...", command=self.change_scale).pack(fill="x")
        ttk.Button(t, text="Channels and counts (names, extra counts)...", command=self.change_channel).pack(fill="x", pady=(4, 0))
        ttk.Button(t, text="Z-stack: layer and thickness...", command=self.change_stack).pack(fill="x", pady=(4, 0))
        self._h(t, "Retina outline (contour)")
        self._note(t, "Cells are only looked for inside the outline, and it is saved for RetinaMap. "
                      "Click round the edge of the retina, into the tip of every cut. Double-click or press "
                      "Enter to finish. Undo a point with Z, Backspace (Delete on a Mac), a right-click or the button. "
                      "Drag to move the picture, scroll to zoom.")
        self.contour_btn = ttk.Button(t, text="Draw outline", command=self.start_contour)
        self.contour_btn.pack(fill="x")
        self.contour_undo_btn = ttk.Button(t, text="Undo last point  [Z]", command=self.contour_undo)
        self.contour_undo_btn.pack(fill="x", pady=(4, 0))
        ttk.Button(t, text="Load outline (.roi)...", command=self.load_contour).pack(fill="x", pady=(4, 0))
        ttk.Button(t, text="Remove outline", command=self.clear_contour).pack(fill="x", pady=(4, 0))
        self.contour_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.contour_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=6)

    def _tab_map(self, t):
        self._h(t, "Optic nerve head and dorsal pole")
        self._note(t, "Mark the optic nerve head so the map knows centre from periphery. The dorsal pole is optional "
                      "(for stains that differ from dorsal to ventral). The marks are shared by all channels.")
        r = ttk.Frame(t)
        r.pack(fill="x")
        self.onh_btn = ttk.Button(r, text="Click the optic nerve head", command=lambda: self.start_mark("onh"))
        self.onh_btn.pack(side="left", expand=True, fill="x")
        self.dorsal_btn = ttk.Button(r, text="Click the dorsal pole", command=lambda: self.start_mark("dorsal"))
        self.dorsal_btn.pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.mark_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.mark_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=(3, 0))
        ttk.Button(t, text="Remove the marks", command=self.clear_marks).pack(anchor="w", pady=(2, 0))
        self._h(t, "Map of similar regions")
        self._note(t, "The area inside the outline is cut into tiles. Tiles that look alike (background, noise, "
                      "staining, texture, position) get the same colour. You then paint in one typical tile of each "
                      "group instead of hunting for the differences yourself.")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Tile size (µm)").pack(side="left")
        self.tile_um = tk.StringVar(value="250")
        ttk.Entry(r, textvariable=self.tile_um, width=6).pack(side="left", padx=4)
        ttk.Label(r, text="Groups").pack(side="left", padx=(10, 0))
        self.n_groups = tk.StringVar(value="Auto")
        ttk.Combobox(r, textvariable=self.n_groups, width=5, state="readonly",
                     values=["Auto", "2", "3", "4", "5", "6", "7", "8"]).pack(side="left", padx=4)
        ttk.Button(t, text="Make the map", command=self.make_map).pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(t, variable=self.show_map, text="Show the map on the picture  [M]",
                        command=self.viewer.request).pack(anchor="w", pady=(4, 0))
        self.map_info = tk.StringVar(value="No map yet.")
        ttk.Label(t, textvariable=self.map_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=(4, 2))
        self.legend = ttk.Frame(t)
        self.legend.pack(fill="x")
        self._h(t, "Where to paint")
        ttk.Button(t, text="Go to the next suggested tile  [T]", command=self.next_tile).pack(fill="x")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=(4, 0))
        self.sel_btn = ttk.Button(r, text="Paint in the tile I clicked", command=self.goto_cur_tile)
        self.sel_btn.pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Leave it out / count it  [X]", command=self.toggle_cur_tile).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.tile_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.tile_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=(4, 0))
        self._note(t, "Folds and damaged patches are left out of the count: click such a tile and press X (dark "
                      "grey = left out), or untick Count for a whole group. No cells are looked for there and they "
                      "are not in the total.")

    # ------------------------------------------------------------------ marks and map
    def start_mark(self, name):
        if not self.need_proj():
            return
        if self.mark_edit == name:
            self.mark_edit = None
        else:
            self.mark_edit = name
            self.say("Click the %s on the picture (Esc to cancel)." % ("optic nerve head" if name == "onh" else "dorsal pole (the dorsal edge of the retina)"))
        self.viewer.c.config(cursor="crosshair" if self.mark_edit else "fleur")

    def clear_marks(self):
        if self.proj is None:
            return
        self.proj.set_mark("onh", None)
        self.proj.set_mark("dorsal", None)
        self.update_map_info()
        self.viewer.request()

    def _place_mark(self, x, y):
        p, name = self.proj, self.mark_edit
        self.mark_edit = None
        self.viewer.c.config(cursor="fleur")
        p.set_mark(name, (x, y))
        self.update_map_info()
        self.viewer.request()
        if p.has_map():
            self.say("Mark saved. Press Make the map again so the groups use it.")
        else:
            self.say("Mark saved.")

    def make_map(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        if p.mask is None:
            messagebox.showinfo(APP, "Draw the retina outline first (tab 1): the map covers the area inside it.")
            return
        try:
            tum = float(self.tile_um.get())
            if not (20 <= tum <= 5000):
                raise ValueError
        except ValueError:
            messagebox.showinfo(APP, "The tile size must be a number between 20 and 5000 µm.")
            return
        k = None if self.n_groups.get() == "Auto" else int(self.n_groups.get())
        if not p.marks().get("onh") and not getattr(self, "_asked_onh", False):
            self._asked_onh = True
            if not messagebox.askyesno(APP, "The optic nerve head is not marked, so the map cannot tell centre from "
                                       "periphery.\n\nMake the map anyway?"):
                return

        def work():
            return p.make_map(tum, k, self.progress)

        def done(res):
            self.cur_tile = None
            self.update_map_info()
            self.viewer.fit()
            self.say("Map made: %d tiles in %d groups. Go to the next suggested tile to start painting." % res)
        self.run_job(work, done, "Making the map...")

    def update_map_info(self):
        p = self.proj
        for w in self.legend.winfo_children():
            w.destroy()
        if p is None:
            self.mark_info.set("")
            self.map_info.set("No map yet.")
            return
        mk = p.marks()
        self.mark_info.set("Optic nerve head: %s.   Dorsal pole: %s." % ("marked" if mk.get("onh") else "not marked",
                                                                         "marked" if mk.get("dorsal") else "not marked"))
        if p.work is None or not p.has_map():
            self.map_info.set("No map yet.")
            return
        st = p.state.get("map") or {}
        self.map_info.set("%d tiles of %g µm in %d groups." % (len(p.tiles), st.get("tile_um", R.TILE_UM), p.n_groups()))
        painted = p.tile_painted().sum(axis=1) > 0
        ex = p.excluded_groups()
        self._count_vars = {}
        for g in range(p.n_groups()):
            sel = p.tile_group == g
            bg, words = R.describe_group(p.tile_fp, p.tile_group, g)
            r = ttk.Frame(self.legend)
            r.pack(fill="x", pady=1)
            tk.Label(r, width=2, bg="#%02x%02x%02x" % R.GROUP_COLOURS[g % len(R.GROUP_COLOURS)]).pack(side="left", padx=(0, 6))
            var = tk.BooleanVar(value=g not in ex)
            self._count_vars[g] = var
            ttk.Checkbutton(r, text="Count", variable=var,
                            command=lambda g=g, var=var: self._group_count_toggled(g, var)).pack(side="right")
            ttk.Label(r, text="Group %d: %d tiles, %d painted. %s." % (
                g + 1, int(sel.sum()), int(painted[sel].sum()), words.capitalize()),
                wraplength=WRAP - 90, justify="left").pack(side="left")

    def _group_count_toggled(self, g, var):
        p = self.proj
        p.set_group_excluded(g, not var.get())
        self.viewer.request()
        self.say("Group %d will %sbe counted. Find the cells again (tab 4) for this to take effect." % (g + 1, "" if var.get() else "not "))

    def toggle_cur_tile(self):
        p = self.proj
        if p is None or self.cur_tile is None or not p.has_map():
            self.say("Click a tile on the map first.")
            return
        out = p.toggle_tile_excluded(self.cur_tile)
        self.tile_info.set(self._describe_tile(self.cur_tile))
        self.viewer.request()
        self.say("Tile %d %s. Find the cells again (tab 4) for this to take effect." % (
            self.cur_tile + 1, "left out of the count" if out else "counted again"))

    def _describe_tile(self, i):
        p = self.proj
        g = int(p.tile_group[i])
        pt = p.tile_painted()[i]
        return "Tile %d, group %d%s. Background %.0f, noise %.1f. Painted here: %d cell and %d background pixels." % (
            i + 1, g + 1, " (left out of the count)" if p.tile_left_out(i) else "",
            math.exp(p.tile_fp[i, 0]), math.exp(p.tile_fp[i, 1]), pt[0], pt[1])

    def next_tile(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        if not p.has_map():
            messagebox.showinfo(APP, "Make the map first (tab 2).")
            return
        sug = p.suggest_tiles()
        if not sug:
            self.say("No more tiles to suggest: every group has been visited. Click any tile on the map to paint there.")
            return
        s = sug[0]
        p.mark_tile_visited(s["tile"])
        self._goto_tile(s["tile"], "Suggested: %s. " % s["why"])

    def goto_cur_tile(self):
        if self.proj is None or self.cur_tile is None or not self.proj.has_map():
            self.say("Click a tile on the map first.")
            return
        self._goto_tile(self.cur_tile, "")

    def _goto_tile(self, i, why):
        p = self.proj
        self.cur_tile = int(i)
        txt = why + self._describe_tile(i)
        self.tile_info.set(txt)
        self.sug_info.set(txt)
        if self.mode != "train":
            self.nb.select(self.tabs["train"])
        self.viewer.fit(p.tile_rect_image(i), margin=0.9)
        self.view_changed()
        self.say(why + "Paint a few cell bodies and plenty of background inside the white square.")

    def _tile_at(self, x, y):
        p = self.proj
        if p is None or not p.has_map():
            return None
        wx, wy = x / p.f, y / p.f
        t = p.tiles
        hit = np.flatnonzero((t[:, 1] <= wx) & (wx < t[:, 3]) & (t[:, 0] <= wy) & (wy < t[:, 2]))
        return int(hit[0]) if len(hit) else None

    def _tab_train(self, t):
        self._h(t, "Stain model")
        self.model_info = tk.StringVar(value="New model (not saved).")
        ttk.Label(t, textvariable=self.model_info, wraplength=WRAP, justify="left").pack(anchor="w")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=3)
        for i, (txt, cmd) in enumerate((("Open...", self.open_model), ("Save...", self.save_model),
                                        ("New", self.new_model))):
            ttk.Button(r, text=txt, command=cmd).grid(row=0, column=i, sticky="ew", padx=1)
            r.columnconfigure(i, weight=1, uniform="m")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=3)
        ttk.Label(r, text="Smallest cell body (µm)").pack(side="left")
        self.cell_um = tk.StringVar(value="6")
        ttk.Entry(r, textvariable=self.cell_um, width=6).pack(side="left", padx=4)
        ttk.Button(r, text="Apply", width=6, command=self.apply_cell_um).pack(side="left")
        self._note(t, "Use about 3 for nuclei (c-Fos, DAPI) and 6 for cell bodies. The model works in µm, so it "
                      "can be used on images of any magnification.")
        self._h(t, "Paint")
        ttk.Button(t, text="Go to the next suggested tile  [T]", command=self.next_tile).pack(fill="x")
        self.sug_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.sug_info, wraplength=WRAP, justify="left", foreground="#555").pack(anchor="w")
        for v, key, txt, hi in ((M.CELL, "1", "Cell body", 30), (M.BACKGROUND, "2", "Background (everything else)", 80),
                                (M.BETWEEN, "3", "Between touching cells", 10),
                                (0, "E", "Eraser", 80)):
            r = ttk.Frame(t)
            r.pack(fill="x", pady=(4, 0))
            tk.Label(r, width=2, bg=LABEL_HEX.get(v, "#888888")).pack(side="left", padx=(0, 6), pady=1)
            ttk.Radiobutton(r, variable=self.tool, value=v, text="%s   [%s]" % (txt, key)).pack(side="left")
            r2 = ttk.Frame(t)
            r2.pack(fill="x")
            ttk.Label(r2, text="Brush width").pack(side="left", padx=(26, 4))
            ttk.Scale(r2, from_=self.brush_min(v), to=hi, variable=self.brush_vars[v], length=150,
                      command=lambda x, k=v: self._brush_moved(k, x)).pack(side="left")
            ttk.Label(r2, textvariable=self.brush_lbls[v], width=5).pack(side="left", padx=(4, 0))
            ttk.Label(r2, text="µm").pack(side="left")
        self._note(t, "Drag to paint. Move the picture with Shift+drag, right-drag or the arrow keys; "
                      "zoom with the scroll wheel. [ and ] change the brush. Z undoes a stroke.")
        ttk.Checkbutton(t, variable=self.auto, text="Update the model after each stroke",
                        command=self._auto_toggled).pack(anchor="w")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=3)
        ttk.Button(r, text="Update now  [U]", command=lambda: self.live_kick(True, force=True)).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Undo stroke  [Z]", command=self.undo).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self._h(t, "Show")
        ttk.Checkbutton(t, variable=self.show_labels, text="My painted labels  [L]", command=self.viewer.request).pack(anchor="w")
        ttk.Checkbutton(t, variable=self.show_prob, text="The model's prediction (green)  [P]",
                        command=lambda: (self.viewer.request(), self.view_changed())).pack(anchor="w")
        r = ttk.Frame(t)
        r.pack(fill="x")
        ttk.Label(r, text="Opacity").pack(side="left")
        ttk.Scale(r, from_=0.1, to=0.9, variable=self.opacity, length=150, command=lambda v: self.viewer.request()).pack(side="left", padx=4)
        self._note(t, "Hold H to hide everything and see the bare image.")
        self.label_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.label_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=4)
        ttk.Button(t, text="Clear all labels on this image...", command=self.clear_labels).pack(fill="x", pady=(6, 0))

    def _slider(self, parent, text, key, lo, hi, fmt, redetect, unit=""):
        """A slider with its value (and unit) written beside the name, and a box to type the value."""
        r = ttk.Frame(parent)
        r.pack(fill="x", pady=(3, 0))
        ttk.Label(r, text=text).pack(side="left")
        var = tk.DoubleVar(value=M.DEFAULT_SETTINGS[key])
        lbl = tk.StringVar(value=fmt % var.get())
        if unit:
            ttk.Label(r, text=unit).pack(side="right")
        ent = ttk.Entry(r, textvariable=lbl, width=6, justify="right")
        ent.pack(side="right", padx=3)

        def moved(v):
            lbl.set(fmt % float(v))
            if not redetect:
                self.filters_changed()

        def typed(_=None):
            try:
                v = float(lbl.get())
            except ValueError:
                lbl.set(fmt % var.get())
                return
            v = max(lo, v)
            if v > float(s.cget("to")):
                s.configure(to=v)
            var.set(v)
            lbl.set(fmt % v)
            self.viewer.c.focus_set()
            if redetect:
                self.redetect()
            else:
                self.filters_changed(final=True)
        s = ttk.Scale(parent, from_=lo, to=hi, variable=var, command=moved)
        s.pack(fill="x")
        ent.bind("<Return>", typed)
        ent.bind("<FocusOut>", typed)
        if redetect:
            s.bind("<ButtonRelease-1>", lambda e: self.redetect())
        else:
            s.bind("<ButtonRelease-1>", lambda e: self.filters_changed(final=True))
        self.fvars[key] = (var, lbl, fmt, s)

    def _tab_find(self, t):
        self.fvars = {}
        self._h(t, "Find cells")
        self._note(t, "After training:  1) Suggest settings.  2) Find cells.  3) Look at a few places "
                      "(centre, edge, dim and bright areas) and fine-tune with the sliders (tips at the bottom).  "
                      "4) Review or Check groups (tab 5).")
        ttk.Button(t, text="Suggest settings from my training", command=self.suggest_settings).pack(fill="x")
        ttk.Button(t, text="Find cells on the whole image", command=self.find_cells).pack(fill="x", pady=(3, 0))
        self.find_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.find_info, wraplength=WRAP, justify="left",
                  font=("Helvetica", 12, "bold")).pack(anchor="w", pady=6)
        self.elong = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, variable=self.elong, text="Long shapes (cone outer segments): filter by area",
                        command=self.elong_toggled).pack(anchor="w")
        self._h(t, "Filters (like Analyze Particles)")
        self.flt_round = ttk.Frame(t)
        self.flt_long = ttk.Frame(t)
        self.flt_common = ttk.Frame(t)
        for fr in (self.flt_round, self.flt_long, self.flt_common):
            fr.pack(fill="x")
        f = self.flt_round
        self._slider(f, "Smallest size (diameter)", "min_diam_um", 0.5, 30, "%.1f", False, "µm")
        self._slider(f, "Largest size (diameter)", "max_diam_um", 1, 80, "%.1f", False, "µm")
        self.area_lbl = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.area_lbl, foreground="#555", wraplength=WRAP, justify="left").pack(anchor="w")
        self._slider(f, "Roundness at least (0 = any shape, 1 = circle)", "min_circ", 0, 1, "%.2f", False)
        self.split = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, variable=self.split, text="Split touching cells", command=self.redetect).pack(anchor="w", pady=(4, 0))
        f = self.flt_long
        self._slider(f, "Smallest area", "min_area_um2", 0.1, 30, "%.1f", False, "µm²")
        self._slider(f, "Largest area of one cell", "max_area_um2", 1, 100, "%.1f", False, "µm²")
        self.typ_lbl = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.typ_lbl, foreground="#555", wraplength=WRAP, justify="left").pack(anchor="w")
        self.cut = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, variable=self.cut, text="Cut apart objects larger than the largest area",
                        command=self.redetect).pack(anchor="w", pady=(4, 0))
        ttk.Label(f, foreground="#555", wraplength=WRAP, justify="left", text=(
            "Area does not depend on which way a cone points. One object = one cone. Orange: larger than the "
            "largest area (counted as one, check in the review). Grey: smaller than the smallest or over "
            "twice the largest. Cutting can wrongly cut a single cone.")).pack(anchor="w")
        self._slider(self.flt_common, "Brightness at least (mean grey value)", "min_brightness", 0, 255, "%.0f", False)
        self._h(t, "Detection")
        self._slider(t, "Certainty needed (0 to 1)", "threshold", 0.05, 0.95, "%.2f", True)
        self._slider(t, "Trim dendrites by", "trim_um", 0, 6, "%.1f", True, "µm")
        self.auto_whole = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, variable=self.auto_whole, text="Search the whole image after every change",
                        command=self._auto_whole_toggled).pack(anchor="w", pady=(4, 0))
        r = ttk.Frame(t)
        r.pack(fill="x", pady=(2, 0))
        self.whole_btn = ttk.Button(r, text="Update whole image", command=self.update_whole)
        self.whole_btn.pack(side="left")
        self.stale_lbl = tk.StringVar(value="")
        ttk.Label(r, textvariable=self.stale_lbl, foreground="#b35900", wraplength=WRAP - 150,
                  justify="left").pack(side="left", padx=6)
        self._note(t, "Unticked: certainty, trim, split and long-shape changes only search the area in view "
                      "(blue box). Press Update whole image when happy.")
        self.show_out = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, variable=self.show_out, text="Also show what the filters removed (grey)",
                        command=self.viewer.request).pack(anchor="w", pady=(6, 0))
        self._note(t, "Yellow outlines are the cells that go to the review. Drag a slider or type a number "
                      "and press Enter. Hold H to hide the outlines.")
        self._h(t, "Fine-tuning tips")
        self._note(t, "Faint cells missed: lower the certainty (or paint a few of them as cells).\n"
                      "Background spots counted: raise the certainty, or raise the brightness or smallest size.\n"
                      "Two cells drawn as one: raise the certainty, or paint the gap with 'Between touching cells'.\n"
                      "One cell cut in two: lower the smallest size, or untick Split touching cells.\n"
                      "Outlines too tight or too loose do not change the count; only the number of cells matters.\n"
                      "With per-group settings from Check groups (tab 5), the sliders move every group together.")
        self._show_filter_set()

    def _show_filter_set(self):
        long_ = bool(self.elong.get())
        for fr in (self.flt_round, self.flt_long, self.flt_common):
            fr.pack_forget()
        (self.flt_long if long_ else self.flt_round).pack(fill="x", after=self._flt_hdr)
        self.flt_common.pack(fill="x", after=self.flt_long if long_ else self.flt_round)

    def elong_toggled(self):
        """Long shapes (cone outer segments): filter by width and length instead of size and roundness."""
        self._show_filter_set()
        if self.proj is not None:
            self.ui_to_settings()
            self.filters_changed(final=False)
            self.redetect()

    def _tab_review(self, t):
        self._h(t, "Check each group")
        self._note(t, "The app picks unpainted tiles in every group of the map. Correct them as in a review "
                      "(click wrong ROIs, click missed cells). From your corrections it sets the certainty "
                      "(and, with enough cells, the roundness, brightness and smallest size) for each group.")
        r = ttk.Frame(t)
        r.pack(fill="x")
        ttk.Label(r, text="Pass mark: count within").pack(side="left")
        self.pass_pct = tk.StringVar(value="5")
        ttk.Entry(r, textvariable=self.pass_pct, width=4).pack(side="left", padx=3)
        ttk.Label(r, text="%").pack(side="left")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=(3, 0))
        self.chk_btn = ttk.Button(r, text="Check groups", command=self.check_start)
        self.chk_btn.pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Paint more where it fails", command=self.check_paint_more).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.use_fit = tk.BooleanVar(value=True)
        r = ttk.Frame(t)
        r.pack(fill="x")
        ttk.Checkbutton(r, variable=self.use_fit, text="Use the settings fitted per group",
                        command=self._use_fit_toggled).pack(side="left")
        ttk.Button(r, text="Forget checks", command=self.check_forget).pack(side="right")
        self.chk_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.chk_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=(2, 0))
        self._h(t, "Review box by box")
        self.rv_box = tk.StringVar(value="500")
        self.rv_sur = tk.StringVar(value="10")
        self.rv_inf = tk.StringVar(value="70")
        self.rv_add = tk.StringVar(value="")
        self.rv_which = tk.StringVar(value="all")
        self.rv_pct = tk.StringVar(value="10")
        for txt, var in (("Box size (µm)", self.rv_box), ("Surround shown (µm)", self.rv_sur),
                         ("Draw ROIs larger by (%)", self.rv_inf), ("Added cell diameter (µm)", self.rv_add)):
            r = ttk.Frame(t)
            r.pack(fill="x", pady=1)
            ttk.Label(r, text=txt, width=24).pack(side="left")
            ttk.Entry(r, textvariable=var, width=7).pack(side="left")
        self._note(t, "Leave the added cell diameter empty to use the mean size of the cells found. The surround, "
                      "the ROI size and the added cell diameter can be changed during a review (cells you "
                      "already added take the new diameter).")
        for var in (self.rv_sur, self.rv_inf, self.rv_add):
            var.trace_add("write", lambda *a: self._rv_live())
        ttk.Label(t, text="Which boxes").pack(anchor="w")
        ttk.Radiobutton(t, variable=self.rv_which, value="all", text="Every box").pack(anchor="w")
        r = ttk.Frame(t)
        r.pack(fill="x")
        ttk.Radiobutton(r, variable=self.rv_which, value="sample", text="A sample spread evenly, covering").pack(side="left")
        ttk.Entry(r, textvariable=self.rv_pct, width=4).pack(side="left", padx=3)
        ttk.Label(r, text="%").pack(side="left")
        ttk.Radiobutton(t, variable=self.rv_which, value="choose", text="Boxes I click on the overview").pack(anchor="w")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=4)
        self.rv_start = ttk.Button(r, text="Start review", command=self.review_start)
        self.rv_start.pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Review an ROI zip...", command=self.review_load_zip).pack(side="left", expand=True, fill="x", padx=(3, 0))
        ttk.Button(t, text="Manual cell count", command=self.manual_count).pack(fill="x")
        self._note(t, "Manual cell count: the same box-by-box review, starting with no cells. Click every cell "
                      "to add it (no training or Find cells needed).")
        self.rv_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.rv_info, wraplength=WRAP, justify="left", font=("Helvetica", 12, "bold")).pack(anchor="w", pady=6)
        r = ttk.Frame(t)
        r.pack(fill="x")
        ttk.Button(r, text="< Back  [B]", command=lambda: self.review_step(-1)).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Next  [Space] >", command=lambda: self.review_step(1)).pack(side="left", expand=True, fill="x", padx=(3, 0))
        r = ttk.Frame(t)
        r.pack(fill="x", pady=3)
        ttk.Button(r, text="Undo  [Z]", command=self.review_undo).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Overview  [O]", command=self.review_overview).pack(side="left", expand=True, fill="x", padx=(3, 0))
        r = ttk.Frame(t)
        r.pack(fill="x")
        ttk.Button(r, text="Choose boxes  [C]", command=self.review_choose).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="Pause review", command=self.review_pause).pack(side="left", expand=True, fill="x", padx=(3, 0))
        r = ttk.Frame(t)
        r.pack(fill="x", pady=(3, 0))
        ttk.Button(r, text="Finish and save", command=self.review_finish).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="End and start over...", command=self.review_restart).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self._note(t, "Orange ROIs are possible clumps of two or more (long-shape mode).\n"
                      "Click a yellow ROI: mark it wrong (red). Click it again to restore it.\n"
                      "Right-click an ROI: remove it completely (for two cells drawn as one).\n"
                      "Click an empty spot: add a cell (green). Click a green cell to take it away.\n"
                      "Space / N / right arrow: next box.  B / left arrow: back.\n"
                      "Z: undo.  H: hide the ROIs.  O: overview (click a box to go to it).\n"
                      "C: choose boxes (click boxes on and off, then Enter).\n"
                      "Drag to move, scroll to zoom. It saves every time you change box, and can be resumed later.")

    def _tab_save(self, t):
        self._h(t, "Save")
        ttk.Button(t, text="Save ROI zip and measurements", command=self.save_rois).pack(fill="x")
        self._note(t, "Saved next to the image: an ImageJ ROI zip with the outline of every cell, and a table "
                      "with the position, area, diameter and mean brightness of each cell.")
        ttk.Button(t, text="Make a RetinaMap folder", command=self.make_retinamap).pack(fill="x", pady=(8, 0))
        self._note(t, "Makes a folder with the picture, the outline and the cells, ready to open in RetinaMap.")
        self._h(t, "Many images")
        ttk.Button(t, text="Run a saved model on a folder...", command=self.batch).pack(fill="x")
        self._note(t, "Finds the cells in every image of a folder with a saved model. Open each image "
                      "afterwards to review it.")
        self.save_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.save_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=8)

    # ------------------------------------------------------------------ tab 7: brightness
    def _tab_bright(self, t):
        self._h(t, "Brightness of each stain")
        self._note(t, "Each cell is coloured by its mean grey divided by that of the brightest cells of the same "
                      "stain, so 1 = as bright as the brightest cells. A high percentile is used rather than the "
                      "single brightest cell, so one very bright cell does not set the scale; cells above it are "
                      "drawn at 1.")
        self.br_stain = tk.StringVar(value="")
        self.br_pct = tk.DoubleVar(value=99.0)
        self.br_recon = tk.BooleanVar(value=True)
        self.br_grid = tk.BooleanVar(value=True)
        self.br_cmap = tk.StringVar(value="inferno")
        self.br_dot = tk.DoubleVar(value=6.0)
        self.br_folder = None
        self.br_data = []
        self.br_rec = None
        r = ttk.Frame(t)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Stain").pack(side="left")
        self.br_cb = ttk.Combobox(r, textvariable=self.br_stain, state="readonly", width=24, values=[])
        self.br_cb.pack(side="left", padx=6)
        self.br_cb.bind("<<ComboboxSelected>>", lambda e: self.bright_draw())
        r = ttk.Frame(t)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Brightest cells = percentile").pack(side="left")
        sp = ttk.Spinbox(r, from_=50, to=100, increment=0.5, width=6, textvariable=self.br_pct,
                         command=self.bright_draw)
        sp.pack(side="left", padx=6)
        sp.bind("<Return>", lambda e: self.bright_draw())
        sp.bind("<FocusOut>", lambda e: self.bright_draw())
        self._note(t, "99 is the default. 100 uses the single brightest cell.")
        self._h(t, "Reconstructed retina")
        ttk.Checkbutton(t, text="Show the RetinaMap reconstruction too", variable=self.br_recon,
                        command=self.bright_draw).pack(anchor="w")
        ttk.Checkbutton(t, text="Grid lines", variable=self.br_grid, command=self.bright_draw).pack(anchor="w")
        self.br_folder_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.br_folder_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=2)
        ttk.Button(t, text="Choose the RetinaMap folder...", command=self.bright_choose_folder).pack(fill="x")
        self._note(t, "The reconstruction comes from the image's RetinaMap folder (Save tab > Make a RetinaMap "
                      "folder, then mark the tears and reconstruct in RetinaMap). Without one, only the flat-mount "
                      "is shown.")
        self._h(t, "Display")
        r = ttk.Frame(t)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Colours").pack(side="left")
        from .brightness import CMAPS
        cb = ttk.Combobox(r, textvariable=self.br_cmap, state="readonly", width=10, values=list(CMAPS))
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.bright_draw())
        r = ttk.Frame(t)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Dot size").pack(side="left")
        ttk.Scale(r, from_=1, to=30, variable=self.br_dot, length=160,
                  command=lambda v: self._bright_later()).pack(side="left", padx=6)
        self._h(t, "Save")
        ttk.Button(t, text="Save this picture (PNG and PDF)", command=lambda: self.bright_save(False)).pack(fill="x")
        ttk.Button(t, text="Save every stain (pictures and a table)", command=lambda: self.bright_save(True)).pack(
            fill="x", pady=(4, 0))
        self._note(t, "Saved in <image>_cellcount_regions/Brightness. The table has each cell's mean grey, the "
                      "normalised value and, with a reconstruction, its position on the retina.")
        ttk.Button(t, text="Refresh (read the saved cells again)", command=self.bright_refresh).pack(fill="x", pady=(8, 0))
        self.br_info = tk.StringVar(value="")
        ttk.Label(t, textvariable=self.br_info, wraplength=WRAP, justify="left").pack(anchor="w", pady=8)

    def _show_bright(self, on):
        if on:
            if self.bright_area is None:
                from matplotlib.figure import Figure
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                self.bright_area = ttk.Frame(self.right_area)
                self.br_fig = Figure(figsize=(10, 6), dpi=100)
                self.br_canvas = FigureCanvasTkAgg(self.br_fig, master=self.bright_area)
                self.br_canvas.get_tk_widget().pack(fill="both", expand=True)
            if not self.bright_area.winfo_ismapped():
                self.viewer.c.pack_forget()
                self.view_bar.pack_forget()
                self.bright_area.pack(fill="both", expand=True)
            self.bright_refresh()
        elif self.bright_area is not None and self.bright_area.winfo_ismapped():
            self.bright_area.pack_forget()
            self.viewer.c.pack(fill="both", expand=True)
            self.view_bar.pack(fill="x")

    def bright_refresh(self):
        from . import brightness as B
        p = self.proj
        if p is None:
            self.br_info.set("Open an image first.")
            self.br_fig.clf()
            self.br_canvas.draw_idle()
            return
        try:
            if not p.cells:
                p.load_cells()
            self.br_data = B.gather(p)
        except Exception as e:
            traceback.print_exc()
            self.br_data = []
            self.br_info.set("Could not read the cells: %s" % e)
        names = [st["name"] for st in self.br_data]
        self.br_cb.configure(values=names)
        if names and self.br_stain.get() not in names:
            cur = [st["name"] for st in self.br_data if st["channel"] == p.channel]
            self.br_stain.set(cur[0] if cur else names[0])
        if self.br_folder is None or not getattr(self, "_br_folder_for", None) == p.image_path:
            self.br_folder = B.default_folder(p)
            self._br_folder_for = p.image_path
        self._bright_load_rec()
        self.bright_draw()

    def _bright_load_rec(self):
        from . import brightness as B
        self.br_rec = None
        f = self.br_folder
        if not f or not os.path.isdir(f):
            self.br_folder_info.set("No RetinaMap folder for this image yet.")
            return
        try:
            self.br_rec = B.load_reconstruction(f, app_dir())
        except Exception as e:
            traceback.print_exc()
            self.br_folder_info.set("%s\nCould not read the reconstruction: %s" % (os.path.basename(f), e))
            return
        self.br_folder_info.set("%s\n%s" % (os.path.basename(f), "Reconstructed." if self.br_rec is not None else
                                            "Not reconstructed yet (open it in RetinaMap and reconstruct)."))
        for st in self.br_data:
            st.pop("phi", None)
            st.pop("lam", None)
        try:
            H, W = self.proj.src.levels[0].shape[:2]
            iw = self.br_rec.image_wh if self.br_rec is not None else None
            if iw and (abs(iw[0] - W) > 0.01 * W or abs(iw[1] - H) > 0.01 * H):
                self.br_folder_info.set(self.br_folder_info.get() + "\nWarning: its picture is %d x %d px but this "
                                        "image is %d x %d px, so the cells may not sit in the right place on the "
                                        "reconstruction." % (iw[0], iw[1], W, H))
        except Exception:
            pass

    def bright_choose_folder(self):
        if self.proj is None:
            return
        d = filedialog.askdirectory(title="Choose the RetinaMap folder of this image",
                                    initialdir=os.path.dirname(self.br_folder or self.proj.image_path))
        if not d:
            return
        self.br_folder = d
        self._br_folder_for = self.proj.image_path
        self._bright_load_rec()
        self.bright_draw()

    def _bright_later(self):
        if getattr(self, "_br_after", None):
            self.root.after_cancel(self._br_after)
        self._br_after = self.root.after(250, self.bright_draw)

    def _bright_pct(self):
        try:
            v = float(self.br_pct.get())
        except Exception:
            v = 99.0
        v = min(100.0, max(1.0, v))
        return v

    def _bright_current(self):
        for st in self.br_data:
            if st["name"] == self.br_stain.get():
                return st
        return self.br_data[0] if self.br_data else None

    def bright_draw(self, fig=None):
        from . import brightness as B
        self._br_after = None
        if self.bright_area is None:
            return
        fig = fig or self.br_fig
        st = self._bright_current()
        if st is None:
            fig.clf()
            fig.text(0.5, 0.5, "No saved cells yet.\n\nFind and review the cells of a stain (tabs 4 and 5);\n"
                               "every stain with saved cells appears here.", ha="center", va="center", fontsize=12)
            self.br_canvas.draw_idle()
            if self.proj is not None:
                self.br_info.set("No saved cells yet.")
            return
        p = self.proj
        rec = self.br_rec if self.br_recon.get() else None
        try:
            ref = B.draw(fig, st, self._bright_pct(), contour=p.state.get("contour"), um_per_px=p.um_per_px,
                         rec=rec, app_dir_=app_dir(), cmap=self.br_cmap.get(), dot=float(self.br_dot.get()),
                         title="%s, %s" % (p.stem_image, st["name"]), grid=self.br_grid.get())
        except Exception as e:
            traceback.print_exc()
            fig.clf()
            fig.text(0.5, 0.5, "Could not draw the map:\n%s" % e, ha="center", va="center")
            self.br_canvas.draw_idle()
            return
        if fig is self.br_fig:
            self.br_canvas.draw_idle()
        nv = st["mean"] / ref
        ok = np.isfinite(nv)
        txt = "%s: %d cells. Brightest cells (%g%s percentile) = %.1f grey; median cell = %.2f of that." % (
            st["name"], int(ok.sum()), self._bright_pct(), B._ord(self._bright_pct()), ref,
            float(np.median(nv[ok])) if ok.any() else float("nan"))
        if (~ok).any():
            txt += "\n%d cells have no brightness (loaded from a ROI file) and are not shown." % int((~ok).sum())
        if rec is not None and "phi" in st:
            out = int((~np.isfinite(st["phi"]) & ok).sum())
            if out:
                txt += "\n%d cells are outside the RetinaMap outline and are only on the flat-mount." % out
        self.br_info.set(txt)

    def bright_save(self, every):
        from . import brightness as B
        from matplotlib.figure import Figure
        p = self.proj
        if p is None or not self.br_data:
            messagebox.showinfo(APP, "There are no saved cells to show yet.")
            return
        d = os.path.join(p.base, "Brightness")
        os.makedirs(d, exist_ok=True)
        pct = self._bright_pct()
        stains = self.br_data if every else [self._bright_current()]
        rec = self.br_rec if self.br_recon.get() else None
        written = []
        cur = self.br_stain.get()
        try:
            for st in stains:
                fig = Figure(figsize=(14, 7.5) if rec is not None else (9, 8), dpi=100)
                B.draw(fig, st, pct, contour=p.state.get("contour"), um_per_px=p.um_per_px, rec=rec,
                       app_dir_=app_dir(), cmap=self.br_cmap.get(), dot=float(self.br_dot.get()),
                       title="%s, %s" % (p.stem_image, st["name"]), grid=self.br_grid.get())
                base = os.path.join(d, "%s_%s_brightness_p%g" % (p.stem_image, B._safe(st["name"]), pct))
                fig.savefig(base + ".png", dpi=200, facecolor="white")
                fig.savefig(base + ".pdf", facecolor="white")
                written += [base + ".png", base + ".pdf"]
            if rec is not None:
                for st in self.br_data:
                    if "phi" not in st:
                        st["phi"], st["lam"] = B.to_sphere(rec, st["x"], st["y"])
            cp = os.path.join(d, "%s_brightness_p%g%s.csv" % (p.stem_image, pct,
                                                                "" if every else "_" + B._safe(cur)))
            B.write_csv(cp, stains, pct, p.um_per_px)
            written.append(cp)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror(APP, "Could not save:\n\n%s" % e)
            return
        self.br_info.set("Saved %d files in %s" % (len(written), d))
        self.say("Saved the brightness maps.")

    # ------------------------------------------------------------------ helpers
    def say(self, text):
        self.status.set(text)

    def progress(self, msg, frac):
        self.q.put(("progress", msg, frac))

    def run_job(self, fn, done=None, label="Working..."):
        """Run fn() in the background; done(result) is called in the window thread."""
        if self.busy:
            self.say("Still busy with the last step. Please wait.")
            return False
        self.busy = True
        self.say(label)
        self.root.config(cursor="watch")

        def work():
            try:
                res = fn()
                self.q.put(("done", done, res))
            except Exception as e:
                traceback.print_exc()
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()
        return True

    def _poll(self):
        redraw = False
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "progress":
                    if m[1]:
                        self.status.set(m[1])
                    self.pbar["value"] = m[2]
                elif m[0] == "done":
                    self.busy = False
                    self.root.config(cursor="")
                    self.pbar["value"] = 0
                    if m[1]:
                        m[1](m[2])
                    if (not self.busy and self._labels_dirty and self.auto.get() and self.mode == "train"
                            and self.proj is not None and self.proj.work is not None):
                        self.live_kick(True)
                elif m[0] == "error":
                    self.busy = False
                    self.root.config(cursor="")
                    self.pbar["value"] = 0
                    self.say("Something went wrong.")
                    messagebox.showerror(APP, m[1])
                elif m[0] == "tile":
                    redraw = True
                elif m[0] == "live_done":
                    self._live_running = False
                    redraw = True
                    if m[1]:
                        self.say(m[1])
                    self.update_label_info()
                    if self._live_dirty:
                        self._live_start()
        except queue.Empty:
            pass
        if redraw:
            self.viewer.request()
        self.root.after(80, self._poll)

    def _typing(self):
        w = self.root.focus_get()
        return isinstance(w, (tk.Entry, ttk.Entry, tk.Text, ttk.Spinbox, ttk.Combobox))

    def need_proj(self):
        if self.proj is None:
            messagebox.showinfo(APP, "Open an image first (tab 1).")
            return False
        return True

    def update_readout(self):
        p = self.proj
        if p is None:
            self.readout.set("")
            return
        v = self.viewer
        um = p.um_per_px or 0
        cw, _ = v.size()
        self.readout.set("zoom %.0f%%   view %.0f µm wide" % (v.scale * 100, cw / v.scale * um))

    def _contrast(self):
        self.viewer.lo = float(self.lo_s.get())
        self.viewer.hi = max(float(self.hi_s.get()), self.viewer.lo + 1)
        if self.proj is not None and not getattr(self, "_rng_loading", False):
            self.view_rng[self._slider_channel()] = (self.viewer.lo, self.viewer.hi)
        self.viewer.request()

    def auto_contrast(self):
        if self.proj is None:
            return
        lo, hi = self.proj.view_source(self._slider_channel()).display_range()
        self.lo_s.set(lo)
        self.hi_s.set(hi)
        self._contrast()

    # ---- which channel is shown (the channel being counted never changes here) ----
    OVERLAY_COLS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (255, 255, 0), (0, 255, 255))

    def _slider_channel(self):
        """The channel the dark / bright sliders act on."""
        p = self.proj
        return self.view_mode if isinstance(self.view_mode, int) else p.channel

    def _rng(self, ch):
        if ch not in self.view_rng:
            self.view_rng[ch] = self.proj.view_source(ch).display_range()
        return self.view_rng[ch]

    def view_channels(self):
        """[(source, colour or None, (dark, bright))] to draw now. On tab 5 a chosen z-slice of a stack
        takes the place of the flat picture (same channels, colours and dark / bright ranges)."""
        out = self._view_channels_flat()
        if self._slice_active():
            try:
                out = [(self.slice_view.source(src, self.zslice), col, rng) for src, col, rng in out]
            except Exception:
                traceback.print_exc()
        return out

    # ---------------- single z-slices while counting ----------------
    def _n_z(self):
        p = self.proj
        if p is None:
            return 1
        return int(p.src.info.get("n_z", p.src.info.get("n_other", 1)) or 1)

    def _slice_active(self):
        return self.zslice is not None and self.slice_view is not None

    def slice_setup(self):
        """Fill the Slice list for the image just opened."""
        if self.slice_view is not None:
            self.slice_view.close()
            self.slice_view = None
        self.zslice = None
        self._last_slice = 0
        nz = self._n_z()
        if nz <= 1:
            self.slice_cb.configure(values=[], state="disabled")
            self.slice_var.set("")
            self.slice_bar.pack_forget()
            return
        self.slice_bar.pack(fill="x", pady=(2, 0))
        self._slice_opts = [None] + list(range(nz))
        self.slice_cb.configure(values=["Flat picture"] + ["Slice %d of %d" % (z + 1, nz) for z in range(nz)])
        self.slice_var.set("Flat picture")
        self._slice_state()

    def _slice_state(self):
        if self._n_z() > 1:
            self.slice_cb.configure(state="readonly")

    def _slice_selected(self):
        i = self.slice_cb.current()
        self.viewer.c.focus_set()
        if i >= 0:
            self.set_slice(self._slice_opts[i])

    def set_slice(self, z):
        p = self.proj
        if p is None or self._n_z() <= 1:
            return
        if z is not None and self.slice_view is None:
            try:
                self.slice_view = sliceview.SliceView(p)
            except Exception as e:
                messagebox.showerror(APP, "Could not read the slices of this image: %s" % e)
                return
        nz = self._n_z()
        if z is not None:
            z = max(0, min(nz - 1, int(z)))
            self._last_slice = z
        self.zslice = z
        self.slice_var.set("Flat picture" if z is None else "Slice %d of %d" % (z + 1, nz))
        if z is None:
            self.say("Showing the flat picture.")
        else:
            um = self.slice_view.z_um
            self.say("Slice %d of %d (%.3g µm from slice 1). Page Up / Page Down (or Up / Down during a review) change "
                     "the slice, F goes back to the flat picture. The outline, painting and cells stay flat."
                     % (z + 1, nz, z * um))
        self.viewer.request()

    def slice_step(self, d):
        if self._n_z() <= 1:
            return
        z = self._last_slice if self.zslice is None else self.zslice + d
        self.set_slice(z)

    def slice_toggle(self):
        if self._n_z() <= 1:
            return
        self.set_slice(self._last_slice if self.zslice is None else None)

    def _view_channels_flat(self):
        p, vm = self.proj, self.view_mode
        if vm == "all":
            n = p.src.info["n_channels"]
            return [(p.view_source(c), self.OVERLAY_COLS[c % len(self.OVERLAY_COLS)], self._rng(c))
                    for c in range(n) if p.has_view_source(c)]
        if isinstance(vm, int) and vm != p.channel and p.has_view_source(vm):
            return [(p.view_source(vm), None, self._rng(vm))]
        return [(p.src, None, (self.viewer.lo, self.viewer.hi))]

    def view_setup(self):
        """Fill the View list for the image just opened."""
        p = self.proj
        self.view_mode = None
        self.view_rng = {}
        self.view_opts = [(None, "")]
        if p is not None and p.multi:
            n = p.src.info["n_channels"]
            names = load_channel_names(p.image_path, n)
            self.view_opts = [(None, "%s (counting)" % p.channel_name)]
            self.view_opts += [(c, names[c]) for c in range(n) if c != p.channel]
            cols = ("red", "green", "blue", "white", "yellow", "cyan")
            self.view_opts.append(("all", "All channels (overlay)"))
            self._overlay_key = ", ".join("%s %s" % (names[c], cols[c % len(cols)]) for c in range(n))
        self.view_cb.configure(values=[t for _, t in self.view_opts],
                               state="readonly" if len(self.view_opts) > 1 else "disabled")
        self.view_var.set(self.view_opts[0][1])
        self.slice_setup()

    def _view_selected(self):
        i = self.view_cb.current()
        self.viewer.c.focus_set()
        if 0 <= i < len(self.view_opts):
            self.set_view(self.view_opts[i][0])

    def cycle_view(self):
        if len(self.view_opts) < 2:
            return
        cur = [m for m, _ in self.view_opts].index(self.view_mode)
        self.set_view(self.view_opts[(cur + 1) % len(self.view_opts)][0])

    def set_view(self, mode):
        p = self.proj
        if p is None:
            return
        need = [c for c in (range(p.src.info["n_channels"]) if mode == "all" else [mode] if isinstance(mode, int) else [])
                if not p.has_view_source(c)]

        def show(_=None):
            self.view_mode = mode
            self.view_var.set(dict(self.view_opts).get(mode, ""))
            lo, hi = self._rng(self._slider_channel())
            self._rng_loading = True
            self.lo_s.set(lo)
            self.hi_s.set(hi)
            self._rng_loading = False
            self.viewer.lo, self.viewer.hi = lo, max(hi, lo + 1)
            self.viewer.request()
            if mode is None:
                self.say("Showing the channel being counted.")
            elif mode == "all":
                self.say("All channels: %s. Counting is still on %s (the dark / bright sliders act on it)." %
                         (self._overlay_key, p.channel_name))
            else:
                self.say("Showing %s. Painting, finding and review still use %s." %
                         (dict(self.view_opts)[mode], p.channel_name))
        if not need:
            show()
            return
        if self.busy or self._live_running:
            self.view_var.set(dict(self.view_opts).get(self.view_mode, ""))
            self.say("Busy: try again in a moment.")
            return

        def work():
            for c in need:
                p.view_source(c, self.progress)
            return True
        self.run_job(work, show, "Reading the other channel (first time only)...")

    def _tab_changed(self, _=None):
        key = list(self.tabs)[self.nb.index(self.nb.select())]
        if self.contour_edit is not None and key != "image":
            self.finish_contour()
        self.mode = key
        self._slice_state()
        self._show_bright(key == "bright")
        if key == "train" and self.proj is not None:
            self.update_label_info()
            self.view_changed()
        if key in ("review", "save") and self.proj is not None:
            self.ensure_cells((lambda: (self.review_refresh_info(), self.check_refresh_info())) if key == "review" else None)
        if key == "find" and self.proj is not None:
            self.update_find_info()
        if key == "map" and self.proj is not None:
            self.update_map_info()
        if key != "map" and self.mark_edit is not None:
            self.mark_edit = None
        self.viewer.c.config(cursor="crosshair" if key in ("train", "review") or self.contour_edit is not None else "fleur")
        self.viewer.request()

    # ------------------------------------------------------------------ image
    def open_image(self, path=None, channel=None, name=None, ask_stack=None, extra=False):
        """Open an image. channel + name given: open that channel without asking (used when re-opening).
        ask_stack: True = always show the z-stack window, None = only the first time."""
        if self.busy:
            return
        if path is None:
            path = filedialog.askopenfilename(
                title="Open an image", initialdir=S.get("last_dir") or os.path.expanduser("~"),
                filetypes=[("Images (TIFF, Zeiss CZI, Leica LIF)", "*.tif *.tiff *.czi *.lif *.TIF *.TIFF *.CZI *.LIF"),
                           ("TIFF images", "*.tif *.tiff *.TIF *.TIFF"), ("Zeiss CZI", "*.czi *.CZI"),
                           ("Leica LIF", "*.lif *.LIF"), ("All files", "*.*")])
            if not path:
                return
            if formats.ext(path) in formats.STACK_EXT:
                try:
                    imgs = formats.list_images(path)
                except Exception as e:
                    messagebox.showerror(APP, "Could not read %s: %s" % (os.path.basename(path), e))
                    return
                if imgs:
                    d = SeriesDialog(self.root, path, imgs)
                    if d.result is None:
                        return
                    path = formats.join(path, d.result)
        if not self.close_project():
            return
        S.put("last_dir", os.path.dirname(formats.real_path(path)))
        try:
            info = imageio.inspect(path)
        except Exception as e:
            messagebox.showerror(APP, str(e))
            return
        if channel is not None and name is not None:
            pass
        elif info["n_channels"] > 1 or load_extras(path, info["n_channels"]):
            d = ChannelDialog(self.root, path, info)
            if d.result is None:
                return
            channel, names, name, extra = d.result
        else:
            channel = 0
        n_z = int(info.get("n_z", info.get("n_other", 1)) or 1)
        base = imageio.default_project_dir(path)
        if n_z > 1 and (ask_stack or (ask_stack is None and not os.path.exists(stack.cfg_path(base)))):
            from .stackdialog import StackDialog
            names = load_channel_names(path, info["n_channels"]) if info["n_channels"] > 1 else ["Image"]
            if info.get("names"):
                names = [nm if not nm.startswith("Channel ") or i >= len(info["names"]) or not info["names"][i]
                         else info["names"][i] for i, nm in enumerate(names)]
            d = StackDialog(self.root, path, info, names, guide=channel)
            if d.result is None:
                if ask_stack:
                    self.say("The z-stack settings were not changed.")
                    return
                if not os.path.exists(stack.cfg_path(base)):
                    self.say("The image was not opened.")
                    return

        def work():
            p = Project(path, channel, name, progress=self.progress, extra=extra)
            return p

        def done(p):
            if not p.um_per_px:
                v = simpledialog.askfloat(APP, "This image has no scale saved in it.\n\nHow many µm is one pixel? "
                                          "(In ImageJ: Image > Properties > Pixel width.)", minvalue=0.001, maxvalue=1000,
                                          parent=self.root)
                if not v:
                    self.say("The image was not opened: the pixel size is needed.")
                    return
                p.state["um_per_px"] = float(v)
                p.src.um_per_px = float(v)
                p.save_state()
            self.proj = p
            mp = p.state.get("model_path")
            if mp and not os.path.exists(mp):      # the models folder was moved (e.g. new version of the app)
                alt = os.path.join(models_dir(), os.path.basename(mp))
                mp = alt if os.path.exists(alt) else mp
            if mp and os.path.exists(mp):
                try:
                    m = M.StainModel.load(mp)
                    saved = p.state.get("settings") or {}
                    m.settings.update({k: v for k, v in saved.items() if k not in ("cell_um", "stain")})
                    M.migrate(m.settings)
                    p.model = m
                except Exception:
                    pass
            self._prepare_then(self._opened)
        self.run_job(work, done, "Opening %s..." % formats.display_name(path))

    def _prepare_then(self, then):
        p = self.proj

        def work():
            p.prepare(self.progress)
            if p.model.rf is None and len(p.model.y) and not np.asarray(p.labels[::7, ::7]).any():
                p.train()            # a loaded model's own samples only (labels are trained once the image is open)
            elif p.model.rf is not None:
                p.model.rf.n_jobs = 1
                if p.gen == 0:
                    p.gen = 1
            return True
        self.busy = False
        self.run_job(work, lambda _: then(), "Preparing the image for the model...")

    def _opened(self):
        p = self.proj
        p.load_cells()
        self.rv = None
        self.contour_edit = None
        self._labels_dirty = False
        if p.work is not None and np.asarray(p.labels[::4, ::4]).any():
            # the saved prediction may come from an older model (or another version of the app):
            # hide it and train again from the labels, so what is shown always matches the labels
            self._labels_dirty = True
            p.gen = int(p.tile_gen.max()) + 1 if p.tile_gen is not None and p.tile_gen.size else 1
            if self.auto.get():
                self.root.after(600, lambda: self.live_kick(True))
        self._topup_unsaved = bool(p.model.path) and bool(np.asarray(p.labels[::5, ::5]).any()) and \
            os.path.basename(p.image_path) not in p.model.sources
        mx = float(np.iinfo(p.src.dtype).max) if np.issubdtype(p.src.dtype, np.integer) else float(p.src.display_range()[1] * 2)
        if p.src.dtype != np.uint8:
            mx = min(mx, float(np.asarray(p.src.levels[-1]).max()) * 1.05 + 1)
        for s in (self.lo_s, self.hi_s, self.fvars["min_brightness"][3]):
            s.configure(to=mx)
        self.view_setup()
        self.auto_contrast()
        self.viewer.fit()
        self.settings_to_ui()
        self.update_image_info()
        self.update_model_info()
        self.update_label_info()
        self.update_find_info()
        self.review_refresh_info()
        self.cur_tile = None
        self.mark_edit = None
        self.tile_info.set("")
        self.sug_info.set("")
        self.update_map_info()
        self.check_refresh_info()
        self.root.title("%s %s - %s" % (APP, __version__, formats.display_name(p.image_path)))
        if p.imported:
            p.imported = False
            self.say("Image open. The outline, settings and painted labels were brought over from CellCount 0.15. "
                     "Mark the optic nerve head and make the map (tab 2).")
        else:
            self.say("Image open. Draw the retina outline (tab 1), make the map (tab 2), then paint in the suggested tiles (tab 3).")
        if self._n_z() > 1 and stack.load_cfg(p.base)["mode"] == "slices":
            self.say("Image open (a z-stack). Look through the slices with the Slice list under the picture or "
                     "Page Up / Page Down; F goes back to the flat picture. Draw the outline on tab 1.")

    def close_project(self):
        """Save what needs saving before the image is closed. False = the user cancelled."""
        p = self.proj
        if p is None:
            return True
        if self.contour_edit is not None:
            self.finish_contour()
        if self.rv is not None:
            self.review_autosave()
        try:
            if p.work is not None and not p.detect_stale() and p.cells_stale():
                p.cells_from_detection()
        except Exception:
            traceback.print_exc()
        if self._topup_unsaved and p.model.path:
            a = messagebox.askyesnocancel(APP, "You added training on this image that is not in the saved model \"%s\".\n\n"
                                          "Add it to the model now?\n\n(No keeps the model as it was. The labels stay "
                                          "with this image either way.)" % os.path.basename(p.model.path))
            if a is None:
                return False
            if a:
                self._save_model_to(p.model.path, include=True)
        elif not p.model.path and p.work is not None and np.asarray(p.labels[::5, ::5]).any() and not getattr(self, "_asked_save", False):
            a = messagebox.askyesnocancel(APP, "The model you trained on this image has not been saved.\n\nSave it so it "
                                          "can be used on other images?")
            if a is None:
                return False
            if a:
                self.save_model()
        try:
            p.flush()
        except Exception:
            traceback.print_exc()
        if self.slice_view is not None:
            self.slice_view.close()
            self.slice_view = None
            self.zslice = None
        return True

    def on_close(self):
        if self.busy:
            if not messagebox.askyesno(APP, "A step is still running. Close anyway?"):
                return
        if not self.close_project():
            return
        self.root.destroy()

    def update_image_info(self):
        p = self.proj
        if p is None:
            self.img_info.set("No image open.")
            return
        um = p.um_per_px
        t = "%s\n%d x %d pixels, %.4g µm per pixel (%.2f x %.2f mm), %s" % (
            formats.display_name(p.image_path), p.src.width, p.src.height, um, p.src.width * um / 1000,
            p.src.height * um / 1000, str(p.src.dtype))
        if p.extra:
            t += "\nChannel %d, extra count: %s" % (p.channel + 1, p.channel_name)
        elif p.multi:
            t += "\nChannel %d: %s" % (p.channel + 1, p.channel_name)
        nz = int(p.src.info.get("n_z", p.src.info.get("n_other", 1)) or 1)
        if nz > 1:
            c = stack.load_cfg(p.base)
            if c["mode"] == "layer" and p.src.sig:
                t += "\nZ-stack of %d slices: following one layer (%.3g µm thick, moved %+.3g µm)." % (
                    nz, c["thick_um"], c["offset_um"])
            elif c["mode"] == "slices":
                t += "\nZ-stack of %d slices: look through them with the Slice list under the picture " \
                     "(Page Up / Page Down). Flat picture: maximum projection." % nz
            else:
                t += "\nZ-stack of %d slices: maximum projection." % nz
        self.img_info.set(t)
        c = p.state.get("contour")
        if c:
            a = roi_io.poly_area(np.asarray(c)) * um * um / 1e6
            self.contour_info.set("Outline: %d points, %.2f mm²." % (len(c), a))
        else:
            self.contour_info.set("No outline yet: the whole image is searched.")

    def change_scale(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        v = simpledialog.askfloat(APP, "µm per pixel (ImageJ: Image > Properties > Pixel width):",
                                  initialvalue=p.um_per_px, minvalue=0.001, maxvalue=1000, parent=self.root)
        if not v or abs(v - p.um_per_px) < 1e-9:
            return
        if not messagebox.askyesno(APP, "Changing the pixel size removes the labels, prediction and cells of this image, "
                                   "because they depend on it. Continue?"):
            return
        p.state["um_per_px"] = float(v)
        p.src.um_per_px = float(v)
        p.state["review"] = None
        p.cells = []
        for fn in os.listdir(p.dir):
            if fn.startswith(("work_", "labels_", "prob_", "probgen_", "candidates_", "cells")):
                try:
                    os.remove(os.path.join(p.dir, fn))
                except OSError:
                    pass
        p.work = None
        p.save_state()
        self._prepare_then(self._opened)

    def change_stack(self):
        """Show the z-stack window again; a new setting makes the flat picture again."""
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        n_z = int(p.src.info.get("n_z", p.src.info.get("n_other", 1)) or 1)
        if n_z <= 1:
            messagebox.showinfo(APP, "This image is not a z-stack (it has one plane per channel).")
            return
        sig = p.src.sig
        path, ch, nm, ex_ = p.image_path, p.channel, p.channel_name, p.extra
        if not self.close_project():
            return
        self.proj = None
        import gc
        gc.collect()
        self.viewer.request()
        self.open_image(path, ch, nm, ask_stack=True, extra=ex_)
        if self.proj is None and not self.busy:      # cancelled: open it again as it was
            self.open_image(path, ch, nm, ask_stack=False, extra=ex_)

    def change_channel(self):
        if not self.need_proj() or self.busy:
            return
        self.open_image(self.proj.image_path)

    # ------------------------------------------------------------------ contour
    def start_contour(self):
        if not self.need_proj():
            return
        if self.contour_edit is not None:
            self.finish_contour()
            return
        if self.proj.state.get("contour") and not messagebox.askyesno(APP, "Replace the outline that is already there?"):
            return
        self.contour_edit = []
        self.contour_btn.config(text="Finish outline  [Enter]")
        self.viewer.c.config(cursor="crosshair")
        self.say("Click round the retina edge. Double-click or Enter to finish, Backspace removes the last point.")
        self.viewer.request()

    def contour_undo(self):
        if self.contour_edit:
            self.contour_edit.pop()
            self.say("Point removed (%d left)." % len(self.contour_edit))
            self.viewer.request()

    def finish_contour(self):
        pts = self.contour_edit
        self.contour_edit = None
        self.contour_btn.config(text="Draw outline")
        self.viewer.c.config(cursor="fleur" if self.mode != "train" else "crosshair")
        if pts is not None and len(pts) >= 3:
            self._set_contour(pts)
        else:
            self.say("Outline not changed (it needs at least 3 points).")
        self.viewer.request()

    def _set_contour(self, pts):
        p = self.proj
        p.set_contour(pts)
        p.tile_gen[:] = np.where(p.tile_gen > 0, -1, 0)   # brightness reference changed: predict again
        self.update_image_info()
        self.cur_tile = None
        self.update_map_info()
        self.say("Outline saved as %s_contour.roi next to the image. Make the map again (tab 2) if you had one." % p.stem_image)

    def load_contour(self):
        if not self.need_proj():
            return
        path = filedialog.askopenfilename(title="Outline drawn in ImageJ", initialdir=os.path.dirname(self.proj.image_path),
                                          filetypes=[("ImageJ ROI", "*.roi *.zip"), ("All files", "*.*")])
        if not path:
            return
        try:
            P = roi_io.read_contour(path)
        except Exception as e:
            messagebox.showerror(APP, str(e))
            return
        p = self.proj
        if P[:, 0].max() > p.src.width * 1.05 or P[:, 1].max() > p.src.height * 1.05:
            messagebox.showwarning(APP, "This outline is larger than the image, so it was probably drawn on a different "
                                   "(larger) copy. It was not loaded.")
            return
        if P[:, 0].max() < p.src.width * 0.5 and P[:, 1].max() < p.src.height * 0.5:
            w = simpledialog.askinteger(APP, "This outline covers less than half of the image. If it was drawn on a smaller "
                                        "copy of the image, type that copy's width in pixels (or Cancel to use it as it is).",
                                        parent=self.root, minvalue=10)
            if w:
                P = P * (p.src.width / float(w))
        self._set_contour(P.tolist())
        self.viewer.request()

    def clear_contour(self):
        if self.proj is None:
            return
        if self.proj.state.get("contour") and messagebox.askyesno(APP, "Remove the outline?"):
            self.proj.set_contour(None)
            self.update_image_info()
            self.viewer.request()

    # ------------------------------------------------------------------ model
    def settings_to_ui(self):
        s = self.proj.model.settings if self.proj else M.DEFAULT_SETTINGS
        for k, (var, lbl, fmt, sc) in self.fvars.items():
            if k not in s:
                s[k] = M.DEFAULT_SETTINGS[k]
            if s[k] > float(sc.cget("to")):
                sc.configure(to=s[k])
            var.set(s[k])
            lbl.set(fmt % s[k])
        self.split.set(bool(s.get("split_touching", True)))
        self.cut.set(bool(s.get("cut_long", False)))
        self.elong.set(bool(s.get("elongated", False)))
        self._show_filter_set()
        self.cell_um.set("%g" % s["cell_um"])
        self._area_note()

    def _area_note(self):
        a = [math.pi * (float(self.fvars[k][0].get()) / 2) ** 2 for k in ("min_diam_um", "max_diam_um")]
        self.area_lbl.set("Size is the diameter of a circle of the same area: %.1f to %.0f µm²" % (a[0], a[1]))

    def ui_to_settings(self):
        if self.proj is None:
            return
        s = self.proj.model.settings
        for k, (var, _, _, _) in self.fvars.items():
            s[k] = float(var.get())
        s["split_touching"] = bool(self.split.get())
        s["cut_long"] = bool(self.cut.get())
        s["elongated"] = bool(self.elong.get())
        self._area_note()

    def update_model_info(self):
        p = self.proj
        if p is None:
            return
        m = p.model
        if m.path:
            t = "Model: %s  (training from %d image%s)" % (os.path.basename(m.path), len(m.sources),
                                                             "" if len(m.sources) == 1 else "s")
            if self._topup_unsaved:
                t += "\n+ top-up on this image (not saved in the model)"
        else:
            t = "New model (not saved yet)."
        self.model_info.set(t)

    def update_label_info(self):
        p = self.proj
        if p is None or p.work is None:
            self.label_info.set("")
            return
        c = p.label_counts()
        a = p.work_um ** 2
        t = "Painted: cell %.0f µm², background %.0f µm²" % (c[1] * a, (c[2] + c[3]) * a)
        t += (", between cells %.0f µm²." % (c[4] * a)) if c.get(4) else "."
        if not p.has_model():
            t += "\nPaint some cell bodies AND some background to get a first prediction."
        self.label_info.set(t)

    def apply_cell_um(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        try:
            v = float(self.cell_um.get())
            assert 0.5 <= v <= 100
        except Exception:
            messagebox.showerror(APP, "Type the diameter of the smallest cell body in µm (for example 6).")
            return
        if abs(v - p.model.settings["cell_um"]) < 1e-6:
            return
        if len(p.model.y):
            if not messagebox.askyesno(APP, "The saved model was trained for cells of %.4g µm. Changing this starts a new, "
                                       "empty model for this image (the saved model file is not touched). Continue?"
                                       % p.model.settings["cell_um"]):
                self.cell_um.set("%g" % p.model.settings["cell_um"])
                return
            st = dict(p.model.settings)
            p.model = M.StainModel(**st)
        p.model.settings["cell_um"] = v
        p.model.settings["min_diam_um"] = v
        p.model.rf = None
        p.cells = p.cells
        self._prepare_then(lambda: (self.settings_to_ui(), self.update_model_info(), self.update_label_info(),
                                    self.update_find_info(), self.viewer.request(),
                                    self.say("Cell size set. Labels were kept.")))

    def new_model(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        if not messagebox.askyesno(APP, "Start a new, empty model for this image? Your painted labels on this image are "
                                   "kept; training from other images is dropped (saved model files are not touched)."):
            return
        st = dict(p.model.settings)
        p.model = M.StainModel(**st)
        self._topup_unsaved = False
        self._labels_dirty = True
        self.update_model_info()
        self.live_kick(True, force=True)

    def open_model(self):
        if not self.need_proj() or self.busy:
            return
        path = filedialog.askopenfilename(title="Open a saved stain model", initialdir=models_dir(),
                                          filetypes=[("CellCount model", "*.ccmodel"), ("All files", "*.*")])
        if not path:
            return
        try:
            m = M.StainModel.load(path)
        except Exception as e:
            messagebox.showerror(APP, "Could not open the model:\n\n%s" % e)
            return
        p = self.proj
        p.model = m
        has = bool(np.asarray(p.labels[::5, ::5]).any()) if p.work is not None else False
        self._topup_unsaved = has
        self._labels_dirty = True

        def after():
            self.settings_to_ui()
            self.update_model_info()
            self.update_label_info()
            self.live_kick(True, force=True)
            self.say("Model opened. Look at the green prediction; paint corrections if this staining needs a top-up.")
        self._prepare_then(after)

    def save_model(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        self._asked_save = True
        has = bool(p.label_counts()[M.CELL])
        if p.model.path and has:
            d = SaveModelDialog(self.root, p.model, 0)
            if d.result is None or d.result == "no":
                return
            if d.result == "add":
                self._save_model_to(p.model.path, include=True)
                return
        elif p.model.path:
            self._save_model_to(p.model.path, include=False)
            return
        elif not has:
            messagebox.showinfo(APP, "There is nothing to save yet: paint some cells and background first.")
            return
        name = simpledialog.askstring(APP, "Name of the stain or cell type (for example Opn4, TH, c-Fos):",
                                      initialvalue=p.model.settings.get("stain") or (p.channel_name if p.named else ""),
                                      parent=self.root)
        if not name:
            return
        p.model.settings["stain"] = name.strip()
        path = filedialog.asksaveasfilename(title="Save the stain model", initialdir=models_dir(),
                                            initialfile=name.strip() + ".ccmodel", defaultextension=".ccmodel",
                                            filetypes=[("CellCount model", "*.ccmodel")])
        if not path:
            return
        self._save_model_to(path, include=True)

    def _save_model_to(self, path, include):
        p = self.proj
        self.ui_to_settings()
        try:
            if include:
                X, y = p.gather_samples()
                if len(y):
                    p.model.add_samples(X, y, os.path.basename(p.image_path))
                p.model.fit()
                if p.model.rf is not None:
                    p.model.rf.n_jobs = 1
            p.model.save(path)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror(APP, "Could not save the model:\n\n%s" % e)
            return
        self._topup_unsaved = False
        p.save_state()
        self.update_model_info()
        self.say("Model saved: %s" % path)

    # ------------------------------------------------------------------ live training
    def _auto_toggled(self):
        if self.auto.get() and self._labels_dirty:
            self.live_kick(True)

    def live_kick(self, train, force=False):
        p = self.proj
        if p is None or p.work is None or self.busy:
            return
        if train:
            self._live_train = True
        self._live_dirty = True
        if not self._live_running:
            self._live_start()

    def _live_start(self):
        p = self.proj
        self._live_running = True
        self._live_dirty = False
        do_train = self._live_train and self._labels_dirty
        self._live_train = False
        tiles = [t for t in self.viewer.view_tiles if p.tile_in_mask(*t)][:150]
        n_view = len(self.viewer.view_tiles)
        show = self.show_prob.get()

        def work():
            msg = ""
            try:
                if do_train:
                    self.q.put(("progress", "Updating the model...", 0))
                    t0 = time.time()
                    self._labels_dirty = False
                    ok = p.train()
                    if not ok:
                        self.q.put(("live_done", "Paint some cell bodies and some background to get a prediction."))
                        return
                    msg = "Model updated (%.1f s)." % (time.time() - t0)
                if p.has_model() and show:
                    p.predict_tiles(tiles, on_tile=lambda t: self.q.put(("tile",)), cancelled=lambda: self._live_dirty and self._live_train)
                    if n_view > len(tiles) + 4:
                        msg += " Prediction shown for the middle of the view; zoom in to see it everywhere."
            except Exception as e:
                traceback.print_exc()
                msg = "Could not update the model: %s" % e
            self.q.put(("live_done", msg))
        threading.Thread(target=work, daemon=True).start()

    def view_changed(self):
        """After moving the view: predict the newly visible part (debounced)."""
        if self._view_after is not None:
            self.root.after_cancel(self._view_after)
        self._view_after = self.root.after(350, self._view_settled)

    def _view_settled(self):
        self._view_after = None
        p = self.proj
        if (self.mode == "find" and p is not None and p.work is not None and p.objs and p.detect_stale()
                and not self.auto_whole.get() and not self.busy and not p.state.get("review")):
            pv = getattr(self, "preview", None)
            r = self._preview_rect()
            if pv is None or pv["key"] != self._cur_detect_key() or not (
                    pv["rect"][0] <= r[0] + 1 and pv["rect"][1] <= r[1] + 1 and pv["rect"][2] >= r[2] - 1
                    and pv["rect"][3] >= r[3] - 1):
                self.redetect()
            return
        if p is None or p.work is None or not p.has_model() or self.mode != "train" or not self.show_prob.get():
            return
        self.live_kick(False)   # new parts of the view get the current model's prediction (no retraining)

    def undo(self):
        if self.mode == "review":
            return self.review_undo()
        p = self.proj
        if p is None or p.work is None:
            return
        if p.undo_stroke():
            self._labels_changed()
            self.viewer.request()

    def _labels_changed(self):
        self._labels_dirty = True
        if self.proj.model.path:
            self._topup_unsaved = True
            self.update_model_info()
        if self.auto.get():
            self.live_kick(True)
        else:
            self.update_label_info()

    def clear_labels(self):
        if not self.need_proj() or self.proj.work is None:
            return
        if messagebox.askyesno(APP, "Remove every painted label on this image? (A saved model keeps its own training.)"):
            self.proj.clear_labels()
            self._labels_changed()
            self.viewer.request()

    # ------------------------------------------------------------------ find cells
    def find_cells(self):
        if not self.need_proj() or self.busy:
            return
        if self._live_running:   # the model is being updated in the background: wait for it
            self.say("Waiting for the model update to finish...")
            self.root.after(300, self.find_cells)
            return
        p = self.proj
        self.ui_to_settings()
        if p.state.get("review") and p.cells:
            if not messagebox.askyesno(APP, "A review of this image has been started. Finding the cells again replaces the "
                                       "reviewed cells. Continue?"):
                return

        def work():
            if self._labels_dirty or not p.has_model():
                self.progress("Updating the model...", 0)
                self._labels_dirty = False
                if not p.train():
                    raise RuntimeError("There is no trained model yet. Paint some cell bodies and some background on tab 3, "
                                       "or open a saved model.")
            p.predict_all(self.progress)
            p.detect(self.progress)
            p.state["find_sig"] = p.training_signature()   # which labels/model the cells were found with
            p.cells_from_detection()
            p.flush()
            return True

        def done(_):
            self.rv = None
            self.preview = None
            self._asked_refind = False
            self.update_find_info()
            self.review_refresh_info()
            self.viewer.request()
            self.say("Done. Adjust the filters if needed, then go to tab 5 to review.")
        self.run_job(work, done, "Finding cells...")

    def suggest_settings(self):
        """Certainty and filters suggested from the painted cells (judged by a model that did not see them)."""
        if not self.need_proj() or self.busy:
            return
        if self._live_running:
            self.say("Waiting for the model update to finish...")
            self.root.after(300, self.suggest_settings)
            return
        p = self.proj
        if p.work is None:
            return
        self.ui_to_settings()

        def work():
            return p.suggest_settings(self.progress)

        def done(res):
            sug, info = res
            st = p.model.settings
            names = {"threshold": ("Certainty needed", "%.2f", ""), "min_diam_um": ("Smallest size", "%.1f", " µm"),
                     "max_diam_um": ("Largest size", "%.1f", " µm"), "min_circ": ("Roundness at least", "%.2f", ""),
                     "min_brightness": ("Brightness at least", "%.0f", ""),
                     "min_area_um2": ("Smallest area", "%.1f", " µm²"), "max_area_um2": ("Largest area of one cell", "%.1f", " µm²")}
            lines = []
            for k, v in sug.items():
                nm, fmt, unit = names[k]
                lines.append("%s:  %s%s   (now %s)" % (nm, fmt % v, unit, fmt % float(st.get(k, 0))))
            msg = ("Tested on %d painted cells in %d tiles, with a model that had not seen them.\n\n" %
                   (info["n_cells"], info["n_tiles"])) + "\n".join(lines)
            msg += ("\n\nAt this certainty: %d painted cells found, %d missed, %d merged with a neighbour, "
                    "%d cut in pieces, %d objects on painted background." %
                    (info["tp"], info["miss"], info["merge"], info["frag"], info["fp"]))
            if "min_circ" not in sug and not st.get("elongated"):
                msg += "\nRoundness and brightness: left as they are (they did not separate cells from background here)."
            if "typical_diam" in info:
                msg += "\nTypical cell: %.1f µm across." % info["typical_diam"]
            if info["n_good"] < 10:
                msg += "\n\nToo few clean examples to suggest sizes: paint more cells (whole cell bodies) in more places."
            if info["n_cells"] < 30:
                msg += "\n\nOnly %d painted cells: the suggestion is rough. Painting more gives a better one." % info["n_cells"]
            if p.group_fit():
                msg += "\n\nPer-group settings from Check groups are in use; the certainty moves every group together."
            msg += "\n\nUse these settings?"
            if not messagebox.askyesno(APP, msg):
                return
            for k, v in sug.items():
                st[k] = float(v)
            self.settings_to_ui()
            self.update_find_info()
            if p.objs:
                self.filters_changed(final=False)
                self.redetect()
            self.say("Suggested settings applied. Press Find cells on the whole image%s." %
                     (" (or Update whole image)" if p.objs else ""))
        self.run_job(work, done, "Testing the settings on your painted cells...")

    def _cur_detect_key(self):
        return M.detect_key(self.proj.model.settings) if self.proj else None

    def _pv_key(self):
        pv = getattr(self, "preview", None)
        return pv["key"] if pv else None

    def preview_active(self):
        """A preview of new search settings in the area in view (the whole image still has the old ones)."""
        p, pv = self.proj, getattr(self, "preview", None)
        return bool(p is not None and pv is not None and p.objs and p.detect_stale()
                    and pv["key"] == self._cur_detect_key())

    def _preview_rect(self):
        """The area in view in working pixels, at most 1200 x 1200 working pixels around its centre."""
        p, v = self.proj, self.viewer
        f = p.f
        H, W = p.prob.shape
        x0, y0, x1, y1 = [q / f for q in v.view_rect()]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        cap = 1200
        if x1 - x0 > cap:
            c = (x0 + x1) / 2
            x0, x1 = c - cap / 2, c + cap / 2
        if y1 - y0 > cap:
            c = (y0 + y1) / 2
            y0, y1 = c - cap / 2, c + cap / 2
        return x0, y0, x1, y1

    def _auto_whole_toggled(self):
        if self.auto_whole.get() and self.proj is not None and self.proj.detect_stale():
            self.update_whole()

    def update_whole(self):
        self._redetect(whole=True)

    def redetect(self):
        """Certainty / trim / split / long-shape setting changed: search again from the saved prediction."""
        self._redetect(whole=bool(self.auto_whole.get()))

    def _redetect(self, whole):
        p = self.proj
        if p is None or p.work is None or not p.objs:
            return
        if self.busy:   # a search is running: search again with the newest settings when it ends
            self._redetect_pending = True
            return
        self._redetect_pending = False
        self.ui_to_settings()
        if p.state.get("review"):
            self.say("These settings are locked while a review is in progress (use Find cells to start again).")
            return
        if not p.detect_stale() and not whole:
            self.preview = None
            self.update_find_info()
            self.viewer.request()
            return
        if whole:
            def work():
                p.detect(self.progress)
                return True

            def done(_):
                self.preview = None
                self.update_find_info()
                self.viewer.request()
                self.say("Whole image searched with the new settings.")
                if getattr(self, "_redetect_pending", False):
                    self.redetect()
            self.run_job(work, done, "Searching the whole image with the new settings...")
            return
        rect = self._preview_rect()
        key = self._cur_detect_key()

        def work():
            objs, num = p.detect_region(rect)
            return dict(rect=rect, objs=objs, num=num, key=key)

        def done(pv):
            self.preview = pv
            self.update_find_info()
            self.viewer.request()
            self.say("Preview of the area in view. Press Update whole image to use these settings everywhere.")
            if getattr(self, "_redetect_pending", False):
                self.redetect()
        self.run_job(work, done, "Searching the area in view...")

    def ensure_cells(self, then=None):
        """Make the list of cells for the review from the current search and filters (if out of date)."""
        p = self.proj
        if p is None or p.work is None or not p.objs or p.state.get("review") or p.is_manual():
            return then() if then else None
        fg = p.state.get("find_sig")
        if (fg is not None and p.has_model() and not getattr(self, "_asked_refind", False)
                and fg != p.training_signature()):
            self._asked_refind = True
            if messagebox.askyesno(APP, "The model was trained more after the cells were found, so the cells (and "
                                   "the review) still come from the earlier prediction.\n\nFind the cells again "
                                   "with the current model now?"):
                self._asked_refind = False
                self.nb.select(self.tabs["find"])
                self.find_cells()
                return None
        if p.detect_stale():
            if not messagebox.askyesno(APP, "The search settings were changed and only tried on the area in view.\n\n"
                                       "Search the whole image with them now?\n\n(No keeps the cells found with "
                                       "the earlier settings.)"):
                self._revert_detect_settings()
            else:
                def work():
                    p.detect(self.progress)
                    p.cells_from_detection()
                    return True

                def done(_):
                    self.preview = None
                    self.update_find_info()
                    self.review_refresh_info()
                    self.viewer.request()
                    if then:
                        then()
                self.run_job(work, done, "Searching the whole image with the new settings...")
                return
        if not p.cells_stale():
            return then() if then else None

        def work2():
            p.cells_from_detection()
            return True

        def done2(_):
            self.review_refresh_info()
            self.viewer.request()
            if then:
                then()
        self.run_job(work2, done2, "Preparing the cells for the review...")

    def _revert_detect_settings(self):
        """Put back the search settings that the whole image was searched with."""
        p = self.proj
        old = p.state.get("detect_key")
        if not old:
            return
        for k, v in zip(M.DETECT_KEYS, old):
            p.model.settings[k] = bool(v) if k in ("split_touching", "elongated", "cut_long") else float(v)
        if len(old) > len(M.DETECT_KEYS):
            p.model.settings["max_area_um2"] = float(old[-1])
        self.preview = None
        self.settings_to_ui()
        self.update_find_info()

    def filters_changed(self, final=False):
        """Size / roundness / brightness sliders: only the picture and the counts change here; the
        list of cells for the review is made when the review (or Save) tab is opened."""
        p = self.proj
        if p is None or p.work is None:
            return
        self.ui_to_settings()
        self.update_find_info()
        self.viewer.request()
        if final and p.objs and p.detect_stale() and self._pv_key() != self._cur_detect_key():
            self.redetect()   # cutting large objects depends on the largest area

    def update_find_info(self):
        p = self.proj
        self.stale_lbl.set("")
        self.typ_lbl.set("")
        if p is None or p.work is None or not p.objs:
            self.find_info.set("No cells found yet.")
            return
        st = p.model.settings
        n = int(p.pass_mask().sum())
        t = "%d cells  (%d candidates before the filters)" % (n, len(p.objs))
        if st.get("elongated"):
            nc = int((p.clump_mask() & p.pass_mask()).sum())
            if nc:
                t += "\n%d possible clumps (orange)" % nc
            ok = p.pass_mask() & ~p.clump_mask()
            if ok.any():
                q = np.percentile(p.objs_num[ok, 2], [10, 50, 90])
                self.typ_lbl.set("Cells found now: half are under %.1f µm², 80%% are between %.1f and %.1f µm²." %
                                 (q[1], q[0], q[2]))
        if p.detect_stale():
            if self.preview_active():
                pv = self.preview
                pn = int(self.proj.pass_mask(pv["num"]).sum())
                t += "\nArea in view with the new settings: %d cells" % pn
                self.stale_lbl.set("New settings shown in the area in view only.")
            else:
                self.stale_lbl.set("Settings changed: press Update whole image.")
        elif p.group_fit() is not None:
            e = p.estimate()
            t += "\nSettings fitted per group in use."
            if e is not None:
                t += "\nEstimated total: %.0f (likely %.0f to %.0f)" % (e["total"], e["lo"], e["hi"])
        self.find_info.set(t)

    # ------------------------------------------------------------------ review
    # ------------------------------------------------------------------ check step
    def _pass_mark(self):
        try:
            return max(0.5, float(self.pass_pct.get()))
        except ValueError:
            return 5.0

    def check_refresh_info(self):
        p = self.proj
        if p is None or p.work is None:
            self.chk_info.set("")
            return
        gf = p.state.get("group_fit")
        self.use_fit.set(bool(gf and gf.get("use", True)))
        if not p.has_map():
            self.chk_info.set("Make the map first (tab 2).")
            return
        data = p.check_data()
        if not gf:
            self.chk_info.set("No groups checked yet." if not data else "%d areas checked, not fitted yet." % len(data))
            return
        pm = self._pass_mark()
        lines = []
        ex = p.excluded_groups()
        for g in range(p.n_groups()):
            v = gf["groups"].get(str(g))
            if g in ex:
                lines.append("Group %d: not counted." % (g + 1))
                continue
            if v is None:
                lines.append("Group %d: not checked." % (g + 1))
                continue
            if v.get("borrowed") is not None:
                lines.append("Group %d: not checked, uses group %d's settings." % (g + 1, v["borrowed"] + 1))
                continue
            ok = v["err"] * 100 <= pm
            lines.append("Group %d: %d areas, %d true cells, found %d (%+.0f%%), F1 %.2f.  Certainty %.2f, roundness "
                         "%.2f, brightness %.0f, smallest %.1f µm.  %s" % (
                             g + 1, len(v["tiles"]), v["truth"], v["found"], 100.0 * (v["found"] - v["truth"]) / max(v["truth"], 1),
                             v["f1"], v["threshold"], v["min_circ"], v["min_brightness"], v["min_diam_um"],
                             "PASS" if ok else "NEEDS WORK"))
        e = p.estimate() if p.objs and not p.detect_stale() else None
        if e is not None:
            lines.append("Estimated total: %.0f cells (likely %.0f to %.0f)." % (e["total"], e["lo"], e["hi"]))
        self.chk_info.set("\n".join(lines))

    def check_start(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        if not p.has_map():
            messagebox.showinfo(APP, "Make the map first (tab 2).")
            return
        if self.rv is not None and self.rv.get("kind") != "check":
            messagebox.showinfo(APP, "A review is open. Finish it (or close and reopen the image) before checking groups.")
            return
        if self.rv is not None:
            self.review_show()
            return
        if not p.cells:
            if p.objs:
                p.cells_from_detection()
            else:
                messagebox.showinfo(APP, "Find the cells first (tab 4).")
                return
        par = self._rv_params()
        if par is None:
            return
        _, sur, inf, add, _ = par
        sv = p.state.get("check_session")
        if sv and sv.get("tiles"):
            tiles = [t for t in sv["tiles"] if t < len(p.tiles)]
            done = set(sv.get("done", []))
            idx = sv.get("idx", 0)
        else:
            tiles = p.choose_check_tiles(2, seed=int(time.time()))
            done, idx = set(), 0
        if not tiles:
            messagebox.showinfo(APP, "There are no unpainted, unchecked tiles left to check.")
            return
        boxes = [list(p.tile_rect_image(t)) for t in tiles]
        self.rv = dict(boxes=boxes, fracs=[1.0] * len(boxes), sel=list(range(len(boxes))), idx=min(idx, len(boxes) - 1),
                       done=done, undo=[], sur=sur, inf=inf, add=add, box=0, kind="check", tiles=tiles)
        self.review_show()
        self.say("Check: correct this tile (group %d) completely, then Space for the next. %d tiles to check." % (
            int(p.tile_group[tiles[self.rv["idx"]]]) + 1, len(tiles)))

    def check_finish(self):
        p, r = self.proj, self.rv
        tiles = [r["tiles"][i] for i in sorted(r["done"])]
        self.rv = None
        p.state["check_session"] = None
        p.save_review_cells()
        if not tiles:
            self.say("Check closed: no tile was finished.")
            return
        p.record_check(tiles)

        def work():
            return p.fit_groups(self.progress)

        def done(fits):
            self.check_refresh_info()
            self.update_find_info()
            pm = self._pass_mark()
            bad = [g for g, v in fits.items() if v.get("borrowed") is None and v["err"] * 100 > pm]
            msg = self.chk_info.get()
            if messagebox.askyesno(APP, "Settings fitted for each group:\n\n%s\n\nFind the cells on the whole image with "
                                   "these settings now?" % msg):
                self.nb.select(self.tabs["find"])
                self.find_cells()
            elif bad:
                self.say("Group(s) %s missed the pass mark: paint more there, or check more tiles." % ", ".join(str(g + 1) for g in bad))
        self.run_job(work, done, "Fitting the settings...")

    def check_paint_more(self):
        p = self.proj
        if p is None or not p.has_map():
            return
        gf = p.state.get("group_fit")
        pm = self._pass_mark()
        bad = []
        if gf:
            bad = sorted([(v["err"], int(g)) for g, v in gf["groups"].items()
                          if v.get("borrowed") is None and v["err"] * 100 > pm], reverse=True)
        if not bad:
            self.say("Every checked group passes. Check more tiles if you want to be surer.")
            return
        g = bad[0][1]
        i = p.suggest_in_group(g)
        if i is None:
            self.say("Group %d has no unpainted tiles left." % (g + 1))
            return
        self._goto_tile(i, "Group %d missed the pass mark. " % (g + 1))

    def check_forget(self):
        p = self.proj
        if p is None:
            return
        if messagebox.askyesno(APP, "Forget all checked tiles and the settings fitted from them?"):
            p.forget_check()
            p.model.settings["fit_id"] = 0
            self.check_refresh_info()
            self.update_find_info()

    def _use_fit_toggled(self):
        p = self.proj
        if p is None:
            return
        p.set_use_fit(self.use_fit.get())
        self.check_refresh_info()
        self.update_find_info()
        self.say("Per-group settings %s. Find the cells again (tab 4) to apply." % ("on" if self.use_fit.get() else "off"))

    def review_box_rect(self):
        if self.mode != "review" or self.rv is None or self.rv.get("overview"):
            return None
        return self.rv["boxes"][self.rv["idx"]]

    def _rv_params(self):
        try:
            box = float(self.rv_box.get())
            sur = float(self.rv_sur.get())
            inf = float(self.rv_inf.get()) / 100.0
            add = float(self.rv_add.get()) if self.rv_add.get().strip() else None
            pct = float(self.rv_pct.get()) if self.rv_which.get() == "sample" else 100.0
            assert box > 5 and sur >= 0 and inf >= 0 and 0 < pct <= 100
        except Exception:
            messagebox.showerror(APP, "Check the review settings: they must be numbers (the sample between 0 and 100 %).")
            return None
        return box, sur, inf, add, pct

    def _rv_pct_sel(self):
        r = self.rv
        fr = r["fracs"]
        tot = sum((b[2] - b[0]) * (b[3] - b[1]) * f for b, f in zip(r["boxes"], fr))
        sel = sum((r["boxes"][i][2] - r["boxes"][i][0]) * (r["boxes"][i][3] - r["boxes"][i][1]) * fr[i] for i in r["sel"])
        return 100.0 * sel / tot if tot else 0.0

    def review_refresh_info(self):
        p = self.proj
        if p is None:
            self.rv_info.set("")
            return
        saved = p.state.get("review")
        if self.rv is None:
            if p.is_manual():
                self.rv_start.config(text="Resume review" if saved else "Start review")
                self.rv_info.set("Manual count%s: %d cells added so far." % (
                    " started (%d of %d boxes done)" % (len(saved.get("done", [])), len(saved.get("sel") or saved["boxes"]))
                    if saved else "", len([c for c in p.cells if c["status"] == "keep"])))
                return
            self.rv_start.config(text="Resume review" if saved and p.cells else "Start review")
            if saved and p.cells:
                self.rv_info.set("A review was started: %d of %d boxes done." % (len(saved.get("done", [])),
                                                                                 len(saved.get("sel") or saved["boxes"])))
            elif p.cells:
                self.rv_info.set("%d cells ready to review." % len(p.cells))
            else:
                self.rv_info.set("Find the cells first (tab 4), or review an ROI zip.")
            return
        c = p.counts()
        r = self.rv
        sel = r["sel"]
        if r.get("choosing"):
            self.rv_info.set("%d boxes chosen = %.1f%% of the retina.\nClick boxes on or off, then press Enter."
                             % (len(sel), self._rv_pct_sel()))
            return
        pos = sel.index(r["idx"]) + 1 if r["idx"] in sel else 0
        nd = len([i for i in sel if i in r["done"]])
        t = "Box %d of %d   (%d done)" % (pos, len(sel), nd)
        if len(sel) < len(r["boxes"]):
            t += "   %.1f%% of the retina" % self._rv_pct_sel()
        self.rv_info.set(t + "\nCells %d   wrong %d   removed %d   added %d" % (
            c["total"], c["rejected"], c["removed"], c["added"]))

    def review_load_zip(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        path = filedialog.askopenfilename(title="ROI zip to review", initialdir=os.path.dirname(p.image_path),
                                          filetypes=[("ImageJ ROI set", "*.zip *.roi"), ("All files", "*.*")])
        if not path:
            return
        if p.cells and not messagebox.askyesno(APP, "Replace the cells of this image with the ROIs in this file?"):
            return
        try:
            p.cells_from_roi_zip(path)
        except Exception as e:
            messagebox.showerror(APP, "Could not read the ROI file:\n\n%s" % e)
            return
        self.rv = None
        self.review_start()

    def manual_count(self):
        """Count by hand: the review boxes with no cells in them; every cell is added with a click."""
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        if self.rv is not None:
            messagebox.showinfo(APP, "A review is open. Use End and start over (or Pause review) first.")
            return
        if p.is_manual() and p.state.get("review"):
            self.review_start()          # carry on with the manual count already started
            return
        if p.cells or p.state.get("review"):
            if not messagebox.askyesno(APP, "Start a manual count of %s?\n\nThe cells found automatically (and any "
                                       "review of them) are set aside for this image. Find cells (tab 4) brings "
                                       "them back." % p.channel_name):
                return
        try:
            cur = float(self.rv_add.get()) if self.rv_add.get().strip() else None
        except ValueError:
            cur = None
        d = simpledialog.askfloat(APP, "Diameter of the circle drawn for each cell you add (µm)?\n\n"
                                  "(It can be changed during the count: Added cell diameter.)",
                                  initialvalue=cur or round(float(p.model.settings.get("cell_um", 6.0)) * 1.5, 1),
                                  minvalue=0.5, maxvalue=200, parent=self.root)
        if not d:
            return
        self.rv_add.set("%g" % d)
        p.cells_manual()
        self.update_find_info()
        self.review_start()
        self.say("Manual count: click every cell to add it (click again to take it away), Space for the next box.")

    def review_start(self):
        if not self.need_proj() or self.busy:
            return
        p = self.proj
        if self.rv is not None:
            if self.rv.get("choosing"):
                self.review_choose()
            else:
                self.review_show()
            return
        if not p.cells and not p.is_manual():
            if p.objs:
                p.cells_from_detection()
            else:
                messagebox.showinfo(APP, "There are no cells to review yet. Use Find cells (tab 4) first, "
                                    "or press Manual cell count.")
                return
        par = self._rv_params()
        if par is None:
            return
        box, sur, inf, add, pct = par
        saved = p.state.get("review")
        if saved and saved.get("boxes"):
            a = messagebox.askyesnocancel(APP, "A review of this image was started (%d boxes done).\n\nYes: carry on where "
                                          "you stopped.\nNo: start again with the settings on this tab (your marks so far "
                                          "are kept)." % len(saved.get("done", [])))
            if a is None:
                return
            if a:
                nb = len(saved["boxes"])
                self.rv = dict(boxes=saved["boxes"], fracs=saved.get("fracs") or [1.0] * nb,
                               sel=saved.get("sel") or list(range(nb)), idx=int(saved["idx"]),
                               done=set(saved.get("done", [])), undo=[], sur=sur, inf=inf, add=add,
                               box=saved.get("box", box))
                self.rv_box.set("%g" % saved.get("box", box))
                self.review_show()
                return
        boxes, fracs = p.make_boxes(box)
        if not boxes:
            messagebox.showinfo(APP, "No boxes to review.")
            return
        which = self.rv_which.get()
        if which == "sample":
            sel = p.sample_boxes(boxes, fracs, pct)
        elif which == "choose":
            sel = []
        else:
            sel = list(range(len(boxes)))
        self.rv = dict(boxes=boxes, fracs=fracs, sel=sel, idx=sel[0] if sel else 0, done=set(), undo=[], sur=sur,
                       inf=inf, add=add, box=box)
        if which == "all":
            self.review_show()
        else:
            self.review_choose(enter=True)

    def review_choose(self, enter=None):
        """Overview where a click switches a box on or off; Enter starts reviewing the chosen boxes."""
        r = self.rv
        if r is None or self.mode != "review":
            return
        if enter is None:
            enter = not r.get("choosing")
        if enter:
            r["choosing"] = True
            r["overview"] = True
            self.viewer.fit()
            self.review_refresh_info()
            self.say("Choose boxes: click a box to switch it on (white) or off (grey). Press Enter to start reviewing.")
            return
        if not r["sel"]:
            messagebox.showinfo(APP, "Click at least one box to review.")
            return
        r["choosing"] = False
        todo = [i for i in r["sel"] if i not in r["done"]]
        if r["idx"] not in r["sel"] or r["idx"] in r["done"]:
            r["idx"] = todo[0] if todo else r["sel"][0]
        self.review_autosave()
        self.review_show()

    def review_show(self):
        r = self.rv
        r["overview"] = False
        r["choosing"] = False
        x0, y0, x1, y1 = r["boxes"][r["idx"]]
        s = r["sur"] / self.proj.um_per_px
        self.viewer.fit((x0 - s, y0 - s, x1 + s, y1 + s))
        self.review_refresh_info()
        self.say("Click wrong ROIs, click missed cells, then Space for the next box.")

    def review_autosave(self):
        p, r = self.proj, self.rv
        if r is None:
            return
        if r.get("kind") == "check":
            p.state["check_session"] = dict(tiles=r["tiles"], done=sorted(r["done"]), idx=r["idx"])
            try:
                p.save_review_cells()
            except Exception:
                traceback.print_exc()
            return
        p.state["review"] = dict(boxes=r["boxes"], fracs=r["fracs"], sel=r["sel"], idx=r["idx"], done=sorted(r["done"]),
                                 sur=r["sur"], inf=r["inf"], add=r["add"], box=r.get("box", 500))
        try:
            p.save_review_cells()
            if len(p.cells) <= 5000:      # with very many ROIs the zip is written at Finish only
                p.export(reviewed=True)
        except Exception:
            traceback.print_exc()

    def review_step(self, d):
        r = self.rv
        if r is None or self.mode != "review":
            return
        if r.get("choosing"):
            self.review_choose(enter=False)
            return
        if r.get("overview"):
            self.review_show()
            return
        sel = r["sel"]
        pos = sel.index(r["idx"]) if r["idx"] in sel else 0
        if d > 0:
            r["done"].add(r["idx"])
        if d > 0 and pos == len(sel) - 1 and r.get("kind") == "check":
            self.review_autosave()
            self.check_finish()
            return
        if d > 0 and pos == len(sel) - 1:
            self.review_autosave()
            self.review_refresh_info()
            if messagebox.askyesno(APP, "That was the last box. Finish and save the review?"):
                self.review_finish()
            return
        r["idx"] = sel[max(0, min(len(sel) - 1, pos + d))]
        self.review_autosave()
        self.review_show()

    def review_overview(self):
        r = self.rv
        if r is None:
            return
        if r.get("overview"):
            if r.get("choosing"):
                self.review_choose(enter=False)
            else:
                self.review_show()
        else:
            r["overview"] = True
            self.viewer.fit()
            self.say("Overview: green boxes are done, white are still to do. Click a box to go to it, or press O to return.")

    def _rv_live(self):
        """Apply the surround / ROI size / added diameter fields to the open review straight away."""
        r, p = self.rv, self.proj
        if r is None or p is None:
            return
        try:
            sur = float(self.rv_sur.get())
            inf = float(self.rv_inf.get()) / 100.0
            add = float(self.rv_add.get()) if self.rv_add.get().strip() else None
            if sur < 0 or inf < 0 or (add is not None and add <= 0):
                return
        except ValueError:
            return            # half-typed number: wait for the rest
        moved = sur != r["sur"]
        r["sur"], r["inf"] = sur, inf
        if add != r.get("add"):
            r["add"] = add
            d = self._add_diam()
            for c in p.cells:
                if c.get("src") == "added" and c["status"] != "removed":
                    rad = d / 2 / p.um_per_px
                    c.update(outline=D.circle_outline(c["x"], c["y"], rad), area_um2=math.pi * (d / 2) ** 2,
                             diam_um=d, major_um=d, minor_um=d)
        if moved and not r.get("overview") and self.mode == "review":
            self.review_show()
        else:
            self.viewer.request()

    def review_restart(self):
        """End the review completely so it can be started again with new settings (e.g. another box size)."""
        p = self.proj
        if p is None or self.busy:
            return
        if self.rv is not None and self.rv.get("kind") == "check":
            messagebox.showinfo(APP, "This is a group check. Use Pause review, or Forget checks, instead.")
            return
        if self.rv is None and not p.state.get("review"):
            messagebox.showinfo(APP, "No review has been started on this image.")
            return
        a = messagebox.askyesnocancel(APP, "End this review and start again?\n\nYes: keep the corrections you made "
                                      "so far (wrong, removed and added cells).\nNo: throw them away and start "
                                      "from the cells as found.\n\nAfterwards change the settings (box size etc.) "
                                      "and press Start review.")
        if a is None:
            return
        self.rv = None
        p.state["review"] = None
        if not a:
            ns = p._n_static
            cells = [dict(c, status="keep") for c in p.cells[:ns]]
            p._xy = None
            p.cells = cells
        try:
            p.save_review_cells()
        except Exception:
            traceback.print_exc()
        self.review_refresh_info()
        self.check_refresh_info()
        self.viewer.request()
        self.say("Review ended%s. Change the settings, then press Start review." %
                 ("" if a else " and corrections cleared"))

    def review_pause(self):
        """Close the review for now; everything is saved and Start review carries on from the same box."""
        r = self.rv
        if r is None or self.busy:
            return
        self.review_autosave()
        self.rv = None
        self.review_refresh_info()
        self.check_refresh_info()
        self.viewer.request()
        if r.get("kind") == "check":
            self.say("Check paused. Press Check groups to carry on.")
        else:
            self.say("Review paused and saved. Change the settings if you like, then press Resume review.")

    def _add_diam(self):
        r = self.rv
        return r["add"] if r.get("add") else self.proj.mean_diam_um()

    def review_hit(self, x, y):
        """Index of the cell whose (enlarged) ROI contains image point (x, y), else None."""
        p, r = self.proj, self.rv
        k = 1.0 + r["inf"]
        cx, cy = p.xy()
        if not len(cx):
            return None
        d = np.hypot(cx - x, cy - y)
        reach = 2.5 * k * max(p.model.settings["max_diam_um"], 3 * p.mean_diam_um()) / p.um_per_px
        best, bd = None, 1e18
        for i in np.flatnonzero(d <= reach):
            c = p.cells[i]
            if c["status"] == "removed":
                continue
            rad = c["diam_um"] / 2 / p.um_per_px * k
            P = np.asarray(c["outline"])
            ctr = np.array([c["x"], c["y"]])
            Q = ctr + (P - ctr) * k
            inside = _point_in_poly(x, y, Q) or d[i] <= max(rad * 0.6, 4 / self.viewer.scale)
            if inside and d[i] < bd:
                best, bd = int(i), d[i]
        return best

    def review_click(self, x, y, right=False):
        p, r = self.proj, self.rv
        if r.get("overview"):
            for i, (x0, y0, x1, y1) in enumerate(r["boxes"]):
                if x0 <= x < x1 and y0 <= y < y1:
                    if r.get("choosing"):
                        if i in r["sel"]:
                            r["sel"].remove(i)
                        else:
                            r["sel"] = sorted(r["sel"] + [i])
                        self.review_refresh_info()
                        self.viewer.request()
                    elif not right:
                        if i not in r["sel"]:
                            r["sel"] = sorted(r["sel"] + [i])
                        r["idx"] = i
                        self.review_show()
                    return
            return
        i = self.review_hit(x, y)
        if right:
            if i is None:
                return
            c = p.cells[i]
            r["undo"].append(("status", i, c["status"]))
            c["status"] = "removed"
        elif i is None:
            if not (0 <= x < p.src.width and 0 <= y < p.src.height):
                return
            p.add_cell(x, y, self._add_diam())
            r["undo"].append(("add", len(p.cells) - 1, None))
        else:
            c = p.cells[i]
            r["undo"].append(("status", i, c["status"]))
            if c["src"] == "added":
                c["status"] = "removed"
            else:
                c["status"] = "rejected" if c["status"] == "keep" else "keep"
        self.review_refresh_info()
        self.viewer.request()

    def review_undo(self):
        p, r = self.proj, self.rv
        if r is None or not r["undo"]:
            return
        what, i, old = r["undo"].pop()
        if what == "add":
            if i == len(p.cells) - 1:
                p.cells.pop()
            else:
                p.cells[i]["status"] = "removed"
        else:
            p.cells[i]["status"] = old
        self.review_refresh_info()
        self.viewer.request()

    def review_finish(self):
        p, r = self.proj, self.rv
        if r is None or self.busy:
            return
        if r.get("choosing"):
            r["choosing"] = False
        if r.get("kind") == "check":
            self.review_autosave()
            self.check_finish()
            return
        left = len([i for i in r["sel"] if i not in r["done"]])
        if left > 0 and not messagebox.askyesno(APP, "%d chosen box%s not been reviewed yet. Finish anyway?"
                                                % (left, " has" if left == 1 else "es have")):
            return
        self.review_autosave()

        def work():
            self.progress("Writing the ROI zip...", 0.3)
            written = p.export(reviewed=True)
            log, st = p.write_review_log(r["boxes"], r["fracs"], r["done"])
            return written, log, st
        self.run_job(work, self._review_finished, "Saving the review...")

    def _review_finished(self, res):
        p = self.proj
        written, log, st = res
        c = p.counts()
        msg = "Saved %d cells (%d marked wrong, %d removed, %d added).\n\n%s\n%s" % (
            c["total"], c["rejected"], c["removed"], c["added"], "\n".join(os.path.basename(w) for w in written),
            os.path.basename(log))
        if p.is_manual() and st["n_done"] and st["pct"] < 99.0 and st["pct"] > 0:
            msg += ("\n\nManual count: %d cells in %d boxes = %.1f%% of the retina, so about %.0f cells on the "
                    "whole retina." % (st["final_in"], st["n_done"], st["pct"], st["final_in"] * 100.0 / st["pct"]))
        if st["n_done"] and st["pct"] < 99.0 and st["tot"]["auto"]:
            msg += ("\n\nYou reviewed %d boxes = %.1f%% of the retina.\nIn those boxes: %d found automatically, "
                    "%d after your review (x %.3f).\nWhole retina: %d found automatically, so about %.0f cells "
                    "after correction." % (st["n_done"], st["pct"], st["tot"]["auto"], st["final_in"], st["ratio"],
                                           st["n_auto_all"], st["estimate"]))
            msg += "\n\nThe ROI zip holds every cell found, with your corrections in the reviewed boxes only."
        self.save_info.set(msg)
        self.say("Review saved.")
        n_corr = c["rejected"] + c["removed"]       # added cells are not used: their circles do not fit the cells
        learn = False
        if n_corr and not p.is_manual() and p.work is not None and (p.has_model() or len(p.model.y)):
            learn = messagebox.askyesno(APP, msg + "\n\nUse the %d ROIs you marked wrong or removed to improve the model?\n\n"
                                        "(They become \"background\" labels on this image. Added cells are not used, because "
                                        "their circles do not match the real cell outlines. You then choose whether to save "
                                        "the model.)" % n_corr)
        else:
            messagebox.showinfo(APP, msg)
        if learn:
            n = p.corrections_to_labels()
            self._labels_dirty = True
            if p.model.path:
                self._topup_unsaved = True

            def work():
                self._labels_dirty = False
                p.train()
                return n

            def done(n):
                self.update_model_info()
                self.update_label_info()
                self.say("The model learned from %d corrections. Save the model (tab 3) to keep this." % n)
                self.save_model()
            self.run_job(work, done, "Learning from the corrections...")
        self.review_refresh_info()

    # ------------------------------------------------------------------ save
    def save_rois(self):
        if not self.need_proj():
            return
        p = self.proj
        if not p.cells:
            if p.objs:
                p.cells_from_detection()
            else:
                messagebox.showinfo(APP, "There are no cells yet. Use Find cells (tab 4) first.")
                return
        reviewed = bool(p.state.get("review"))
        try:
            w = p.export(reviewed=reviewed)
        except Exception as e:
            messagebox.showerror(APP, "Could not save:\n\n%s" % e)
            return
        c = p.counts()
        self.save_info.set("Saved %d cells%s:\n%s\n\nin %s" % (c["total"], "" if reviewed else " (not reviewed)",
                                                              "\n".join(os.path.basename(x) for x in w), p.roi_dir))
        self.say("Saved.")

    def make_retinamap(self):
        if not self.need_proj():
            return
        p = self.proj
        if not [c for c in p.cells if c["status"] == "keep"] and not p.named \
                and len(count_list(p.image_path, p.src.info["n_channels"])) == 1:
            messagebox.showinfo(APP, "There are no cells yet.")
            return
        tmp = os.path.join(p.dir, "for_RetinaMap")
        ranges = {c: r for c, r in self.view_rng.items()}      # each channel as it was last shown
        ranges[p.channel] = (self.viewer.lo, self.viewer.hi) if self.view_mode is None else ranges.get(p.channel)
        ranges = {c: r for c, r in ranges.items() if r}
        if self.busy:
            return
        self.run_job(lambda: p.export_for_retinamap(tmp, ranges, self.progress),
                     lambda ex: self._make_retinamap2(p, tmp, ex), "Making the files for RetinaMap...")

    def _copy_pictures(self, ex, out):
        import shutil
        if not ex.get("pictures"):
            return 0
        d = os.path.join(out, "pictures")
        os.makedirs(d, exist_ok=True)
        for f in ex["pictures"]:
            shutil.copyfile(f, os.path.join(d, os.path.basename(f)))
        return len(ex["pictures"])

    def _make_retinamap2(self, p, tmp, ex):
        groups = [q for q in ex["groups"] if q["rois"] and q["n"]]
        missing = [q["channel"] for q in ex["groups"] if not q["n"]]
        if not groups:
            messagebox.showinfo(APP, "There are no cells yet (in any channel).")
            return
        if not ex["contour"]:
            messagebox.showinfo(APP, "RetinaMap needs the retina outline. Draw it on tab 1 first.")
            return
        cols = ["#00a000", "#d02020", "#2060d0", "#c08000", "#a000a0", "#008080"]
        summary = "\n".join("  %s: %d cells" % (q["name"], q["n"]) for q in groups)
        if missing:
            summary += "\n\nNo cells saved yet for: %s" % ", ".join(missing)
        out = os.path.join(p.out_dir, "RetinaMap_" + p.stem_image)
        rm = S.get("retinamap_dir") or os.path.join(os.path.dirname(app_dir()), "RetinaMap")
        if not os.path.isdir(os.path.join(rm, "retinamap")) and os.path.isdir(os.path.join(os.path.dirname(app_dir()), "retinamap")):
            rm = os.path.dirname(app_dir())      # CellCount kept inside the RetinaMap folder
        try:
            if not os.path.isdir(os.path.join(rm, "retinamap")):
                raise ImportError("RetinaMap was not found next to CellCount")
            if rm not in sys.path:
                sys.path.insert(0, rm)
            try:
                import triangle  # noqa: F401  (only the reconstruction in RetinaMap needs it)
            except ImportError:
                import types
                stub = types.ModuleType("triangle")
                stub.triangulate = lambda *a, **k: (_ for _ in ()).throw(ImportError("triangle is not installed"))
                sys.modules["triangle"] = stub   # making a folder does not use it
            from retinamap import imagej_import as ij
            if os.path.exists(os.path.join(out, "outline.csv")):
                a = messagebox.askyesnocancel(APP, "The folder %s already exists.\n\nYes: put these cells in it as groups "
                                              "(tears and markup are kept; a group of the same name is replaced):\n%s\n\n"
                                              "No: rebuild the folder from scratch." % (os.path.basename(out), summary))
                if a is None:
                    return
                if a:
                    for i, q in enumerate(groups):
                        ij.add_cell_group(out, q["rois"], q["name"], cols[i % len(cols)], coords_in_um="px", replace=True)
                    if self._copy_pictures(ex, out):
                        summary += "\n\nPictures of every channel (and all channels together) are in it too: " \
                                   "choose one in RetinaMap with File > Choose picture."
                    self.save_info.set("Added to %s:\n%s" % (out, summary))
                    messagebox.showinfo(APP, "Added to the RetinaMap folder:\n\n%s\n\n%s" % (out, summary))
                    return
            ij.build_folder(out, ex["contour"], [(q["rois"], q["name"], cols[i % len(cols)]) for i, q in enumerate(groups)],
                            ex["um_per_px"], ex["png"], coords_in_um="px", overwrite_markup=True)
            if self._copy_pictures(ex, out):
                summary += "\n\nPictures of every channel (and all channels together) are in it too: choose " \
                           "one in RetinaMap with File > Choose picture."
            self.save_info.set("RetinaMap folder made:\n%s\n%s" % (out, summary))
            messagebox.showinfo(APP, "RetinaMap folder made:\n\n%s\n\n%s\n\nOpen it in RetinaMap to mark the tears "
                                "and reconstruct." % (out, summary))
        except Exception as e:
            traceback.print_exc()
            messagebox.showinfo(APP, "The files for RetinaMap are in:\n\n%s\n\nIn RetinaMap choose New folder and pick "
                                "contour.roi, cell_rois.zip and picture.png from there, with %.5g µm per pixel.\n\n"
                                "(A ready folder could not be made automatically: %s)" % (tmp, ex["um_per_px"], e))

    def batch(self):
        from .batch import BatchDialog
        BatchDialog(self)

    # ------------------------------------------------------------------ overlays
    def draw_overlays(self):
        p, v, c = self.proj, self.viewer, self.viewer.c
        if p is None:
            return
        x0, y0, x1, y1 = v.view_rect()
        # contour
        con = self.contour_edit if self.contour_edit is not None else p.state.get("contour")
        if con and (not self.hide_all or self.contour_edit is not None):
            pts = []
            for x, y in con:
                pts.extend(v.to_canvas(x, y))
            if self.contour_edit is None and len(con) >= 3:
                c.create_polygon(*pts, outline="#40c0ff", fill="", width=1, tags="ov")
            else:
                if len(con) >= 2:
                    c.create_line(*pts, fill="#40c0ff", width=2, tags="ov")
                for i in range(0, len(pts), 2):
                    c.create_rectangle(pts[i] - 2, pts[i + 1] - 2, pts[i] + 2, pts[i + 1] + 2, outline="#40c0ff", tags="ov")
        if self.hide_all:
            return
        if self.mode in ("image", "map"):
            for name, col, txt in (("onh", "#ffd21e", "optic nerve head"), ("dorsal", "#ff5ad0", "dorsal")):
                m = p.marks().get(name)
                if m:
                    q, r_ = v.to_canvas(m[0], m[1])
                    c.create_oval(q - 7, r_ - 7, q + 7, r_ + 7, outline=col, width=2, tags="ov")
                    c.create_line(q - 11, r_, q + 11, r_, fill=col, tags="ov")
                    c.create_line(q, r_ - 11, q, r_ + 11, fill=col, tags="ov")
                    c.create_text(q + 12, r_ - 12, text=txt, fill=col, anchor="w", tags="ov")
        if self.cur_tile is not None and p.work is not None and p.has_map() and self.mode in ("map", "train") \
                and self.cur_tile < len(p.tiles):
            a0, b0, a1, b1 = p.tile_rect_image(self.cur_tile)
            q0, r0 = v.to_canvas(a0, b0)
            q1, r1 = v.to_canvas(a1, b1)
            c.create_rectangle(q0, r0, q1, r1, outline="#ffffff", width=2, tags="ov")
        r = self.rv
        if self.mode in ("review", "save") and p.cells and r is not None and self.mode == "review":
            cw2, ch2 = v.size()[0] / 2, v.size()[1] / 2
            if r is not None and self.mode == "review":
                if r.get("overview"):
                    sel = set(r["sel"])
                    for i, (a0, b0, a1, b1) in enumerate(r["boxes"]):
                        q0, r0 = v.to_canvas(a0, b0)
                        q1, r1 = v.to_canvas(a1, b1)
                        if q1 < 0 or r1 < 0 or q0 > 2 * cw2 or r0 > 2 * ch2:
                            continue
                        if i in sel:
                            col = "#30ff60" if i in r["done"] else "#ffffff"
                            c.create_rectangle(q0 + 1, r0 + 1, q1 - 1, r1 - 1, outline=col,
                                               width=3 if (i == r["idx"] and not r.get("choosing")) else 2, tags="ov")
                        else:
                            col = "#707070"
                            c.create_rectangle(q0, r0, q1, r1, outline=col, width=1, tags="ov")
                        if q1 - q0 > 26:
                            c.create_text((q0 + q1) / 2, (r0 + r1) / 2, text=str(i + 1), fill=col, tags="ov")
                else:
                    a0, b0, a1, b1 = r["boxes"][r["idx"]]
                    q0, r0 = v.to_canvas(a0, b0)
                    q1, r1 = v.to_canvas(a1, b1)
                    c.create_rectangle(q0, r0, q1, r1, outline="#ffffff", width=1, tags="ov")

    def draw_cells(self, im):
        """Draw the found / reviewed cells straight into the picture (fast for 100,000 ROIs).
        Outlines are drawn at their true size; cells too small to outline at this zoom are drawn as
        rings or dots of their true size (at least 1 screen pixel)."""
        p, v = self.proj, self.viewer
        if self.hide_all or p is None:
            return
        from PIL import ImageDraw
        cw, ch = v.size()
        x0, y0, x1, y1 = v.view_rect()
        if self.mode == "find" and p.work is not None and len(p.objs_num):
            f = p.f
            A = p.objs_num
            ok = p.pass_mask()
            cl = p.clump_mask()
            objs = p.objs
            if self.preview_active():   # new settings in the preview area, the old ones elsewhere
                pv = self.preview
                rx0, ry0, rx1, ry1 = pv["rect"]
                out_ = ~((A[:, 0] >= rx0) & (A[:, 0] < rx1) & (A[:, 1] >= ry0) & (A[:, 1] < ry1))
                keep = np.flatnonzero(out_)
                A = np.concatenate([A[keep], pv["num"]])
                ok = np.concatenate([ok[keep], p.pass_mask(pv["num"])])
                cl = np.concatenate([cl[keep], p.clump_mask(pv["num"])])
                objs = [p.objs[i] for i in keep] + pv["objs"]
            X, Y = A[:, 0] * f, A[:, 1] * f
            m = 3 * float(np.median(A[:, 3])) / p.um_per_px if len(A) else 0
            vis = (X >= x0 - m) & (X <= x1 + m) & (Y >= y0 - m) & (Y <= y1 + m)
            if not self.show_out.get():
                vis &= ok
            idx = np.flatnonzero(vis)
            X, Y = X[idx], Y[idx]
            R = A[idx, 3] / 2 / p.um_per_px
            cols = np.where(ok[idx], np.where(cl[idx], 2, 0), 1)
            palette = [(255, 230, 25), (150, 150, 150), (255, 140, 0)]
            widths = np.ones(len(idx), int)

            def outline(j):
                return objs[idx[j]]["outline"] * f
        elif self.mode in ("review", "save") and p.cells:
            r = self.rv
            k = 1.0 + (r["inf"] if r and self.mode == "review" else 0.0)
            cells = p.cells          # one snapshot: the list can be swapped by a job while this draws
            CX, CY = p.xy()
            st = p.status_codes(cells)
            if len(CX) != len(cells) or len(st) != len(cells):
                return               # the list changed mid-draw; the next redraw shows the new one
            m = 3 * p.mean_diam_um() / p.um_per_px
            idx = np.flatnonzero((st != 2) & (CX >= x0 - m) & (CX <= x1 + m) & (CY >= y0 - m) & (CY <= y1 + m))
            X, Y = CX[idx], CY[idx]
            R = np.array([cells[i]["diam_um"] for i in idx], float) / 2 / p.um_per_px * k
            srcs = [cells[i]["src"] for i in idx]
            added = np.array([s_ == "added" for s_ in srcs], bool)
            clump = np.array([s_ == "clump" for s_ in srcs], bool)
            cols = np.where(st[idx] == 1, 1, np.where(added, 2, np.where(clump, 3, 0)))
            palette = [(255, 230, 25), (255, 48, 48), (48, 255, 96), (255, 140, 0)]
            widths = np.where(cols == 1, 2, 1)

            def outline(j):
                cl = cells[idx[j]]
                ctr = np.array([cl["x"], cl["y"]])
                return ctr + (np.asarray(cl["outline"]) - ctr) * k
        else:
            return
        if not len(idx):
            return
        s = v.scale
        sx = (X - v.cx) * s + cw / 2
        sy = (Y - v.cy) * s + ch / 2
        rad = R * s
        small = rad < 3.0
        if small.any():   # rings / dots of the true size, stamped straight into the pixels
            out = np.array(im)
            for c in np.unique(cols[small]):
                sel = small & (cols == c)
                rr = max(1, int(round(float(np.median(rad[sel])))))
                yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
                d = np.hypot(yy, xx)
                ring = ((d <= rr + 0.3) & (d > rr - 1.0)) if rr >= 2 else (d <= rr + 0.01)
                dy, dx = yy[ring], xx[ring]
                px = np.round(sx[sel]).astype(int)[:, None] + dx[None, :]
                py = np.round(sy[sel]).astype(int)[:, None] + dy[None, :]
                okp = (px >= 0) & (px < cw) & (py >= 0) & (py < ch)
                out[py[okp], px[okp]] = palette[c]
            im.paste(Image.fromarray(out))
        big = np.flatnonzero(~small)
        if len(big):
            dr = ImageDraw.Draw(im)
            off = np.array([v.cx, v.cy])
            half = np.array([cw / 2, ch / 2])
            for j in big:
                pts = [tuple(q) for q in ((outline(j) - off) * s + half).tolist()]
                pts.append(pts[0])
                dr.line(pts, fill=palette[cols[j]], width=int(widths[j]))

    def draw_preview_rect(self, im):
        if self.mode != "find" or not self.preview_active() or self.hide_all:
            return
        from PIL import ImageDraw
        v, f = self.viewer, self.proj.f
        cw, ch = v.size()
        x0, y0, x1, y1 = [q * f for q in self.preview["rect"]]
        s = v.scale
        a = ((x0 - v.cx) * s + cw / 2, (y0 - v.cy) * s + ch / 2)
        b = ((x1 - v.cx) * s + cw / 2, (y1 - v.cy) * s + ch / 2)
        ImageDraw.Draw(im).rectangle([a, b], outline=(60, 160, 255), width=2)

    # ------------------------------------------------------------------ mouse and keys
    def _painting(self, e=None):
        return (self.mode == "train" and self.proj is not None and self.proj.work is not None
                and self.contour_edit is None and not self._space and not (e is not None and e.state & 0x1))

    def on_press(self, e):
        self.viewer.c.focus_set()
        if self.proj is None:
            return
        if MAC and (e.state & 0x4):
            return
        self._drag = (e.x, e.y, e.x, e.y, False)
        if self._painting(e) and not self.busy:
            x, y = self.viewer.to_image(e.x, e.y)
            self.proj.begin_stroke()
            self._stroke = (x, y)
            self._paint_to(x, y, e.x, e.y, e.x, e.y)

    @staticmethod
    def brush_min(tool):
        """Smallest brush width (µm): 0.1 for 'between cells' (to separate single cones), 0.5 for the others."""
        return 0.1 if tool == M.BETWEEN else 0.5

    def _brush_moved(self, k, x):
        self.brush_lbls[k].set("%.1f" % float(x))

    def _brush_var(self):
        return self.brush_vars.get(self.tool.get(), self.brush_vars[M.CELL])

    def _brush_px(self):
        return max(0.05, float(self._brush_var().get()) / 2 / self.proj.um_per_px)

    def _paint_to(self, x, y, px0, py0, px1, py1):
        p = self.proj
        r = self._brush_px()
        v = int(self.tool.get())
        p.paint(self._stroke[0], self._stroke[1], x, y, r, v)
        self._stroke = (x, y)
        w = max(1.0, 2 * r * self.viewer.scale)
        col = LABEL_HEX.get(v, "#000000")
        self.viewer.c.create_line(px0, py0, px1 + 0.01, py1 + 0.01, width=w, fill=col, capstyle="round", tags=("ov", "stroke"))

    def on_motion(self, e):
        if self._drag is None or self.proj is None:
            return
        sx, sy, lx, ly, moved = self._drag
        if self._stroke is not None:
            x, y = self.viewer.to_image(e.x, e.y)
            self._paint_to(x, y, lx, ly, e.x, e.y)
            self._drag = (sx, sy, e.x, e.y, True)
            return
        if not moved and abs(e.x - sx) + abs(e.y - sy) < 5:
            return
        self.viewer.pan(e.x - lx, e.y - ly)
        self._drag = (sx, sy, e.x, e.y, True)

    def on_release(self, e):
        if self._drag is None or self.proj is None:
            return
        sx, sy, lx, ly, moved = self._drag
        self._drag = None
        if self._stroke is not None:
            self._stroke = None
            self._labels_changed()
            self.viewer.request()
            return
        if moved:
            self.view_changed()
            return
        x, y = self.viewer.to_image(e.x, e.y)
        if self.contour_edit is not None:
            self.contour_edit.append([x, y])
            self.viewer.request()
        elif self.mark_edit is not None:
            self._place_mark(x, y)
        elif self.mode == "map":
            i = self._tile_at(x, y)
            if i is not None:
                self.cur_tile = i
                self.tile_info.set(self._describe_tile(i))
                self.viewer.request()
        elif self.mode == "review" and self.rv is not None:
            self.review_click(x, y)

    def on_double(self, e):
        # Tk sends the second press of a quick pair here instead of to on_press
        if self.contour_edit is not None:
            if len(self.contour_edit) >= 2 and math.hypot(self.contour_edit[-1][0] - self.contour_edit[-2][0],
                                                           self.contour_edit[-1][1] - self.contour_edit[-2][1]) * self.viewer.scale < 4:
                self.contour_edit.pop()
            self.finish_contour()
            return
        self.on_press(e)

    def on_press2(self, e):
        self.viewer.c.focus_set()
        self._drag2 = (e.x, e.y, e.x, e.y, False)

    def on_motion2(self, e):
        d = getattr(self, "_drag2", None)
        if d is None or self.proj is None:
            return
        sx, sy, lx, ly, moved = d
        if not moved and abs(e.x - sx) + abs(e.y - sy) < 5:
            return
        self.viewer.pan(e.x - lx, e.y - ly)
        self._drag2 = (sx, sy, e.x, e.y, True)

    def on_release2(self, e):
        d = getattr(self, "_drag2", None)
        self._drag2 = None
        if d is None or self.proj is None:
            return
        if d[4]:
            self.view_changed()
            return
        if self.contour_edit is not None:
            self.contour_undo()
            return
        if self.mode == "review" and self.rv is not None:
            x, y = self.viewer.to_image(e.x, e.y)
            self.review_click(x, y, right=True)

    def on_wheel(self, e):
        d = e.delta
        if abs(d) >= 120:
            d = d / 120.0
        d = max(-3.0, min(3.0, d))
        self.viewer.zoom(1.12 ** d, e.x, e.y)

    def on_hover(self, e):
        pass

    def on_keyup(self, e):
        k = e.keysym.lower()
        if k == "h" and self.hide_all:
            self.hide_all = False
            self.viewer.request()
        if k == "space":
            self._space = False

    def on_key(self, e):
        if self._typing():
            return
        k = e.keysym
        kl = k.lower()
        v = self.viewer
        if self.proj is None:
            return
        if kl == "h":
            if not self.hide_all:
                self.hide_all = True
                v.request()
            return
        if self.contour_edit is not None:
            if k in ("Return", "KP_Enter"):
                self.finish_contour()
            elif k in ("BackSpace", "Delete") or kl == "z":
                self.contour_undo()
            elif k == "Escape":
                self.contour_edit = None
                self.contour_btn.config(text="Draw outline")
                v.request()
            return
        if self.mark_edit is not None and k == "Escape":
            self.mark_edit = None
            self.viewer.c.config(cursor="fleur")
            self.say("Cancelled.")
            return
        if kl == "v":
            self.cycle_view()
            return
        if kl == "t" and self.mode in ("map", "train"):
            self.next_tile()
            return
        if kl == "x" and self.mode == "map":
            self.toggle_cur_tile()
            return
        if kl == "m" and self.mode == "map":
            self.show_map.set(not self.show_map.get())
            v.request()
            return
        if k in ("Prior", "Next") and self._n_z() > 1:
            self.slice_step(-1 if k == "Prior" else 1)
            return
        if kl == "f" and self._n_z() > 1 and self.mode != "train":
            self.slice_toggle()
            return
        if k in ("plus", "equal", "KP_Add"):
            v.zoom(1.5)
            return
        if k in ("minus", "KP_Subtract"):
            v.zoom(1 / 1.5)
            return
        if self.mode == "review" and self.rv is not None:
            if k in ("space", "Right") or kl == "n":
                self.review_step(1)
            elif k == "Left" or kl == "b":
                self.review_step(-1)
            elif kl == "z":
                self.review_undo()
            elif k == "Up":
                self.slice_step(-1)
            elif k == "Down":
                self.slice_step(1)
            elif kl == "o":
                self.review_overview()
            elif kl == "c":
                self.review_choose()
            elif k in ("Return", "KP_Enter") and self.rv.get("choosing"):
                self.review_choose(enter=False)
            return
        step = 0.2 * min(v.size())
        if k in ("Left", "Right", "Up", "Down"):
            v.pan({"Left": step, "Right": -step}.get(k, 0), {"Up": step, "Down": -step}.get(k, 0))
            self.view_changed()
            return
        if k == "space":
            self._space = True
            return
        if self.mode == "train":
            if k in ("1", "2", "3"):
                self.tool.set(M.BETWEEN if k == "3" else int(k))
            elif kl == "e":
                self.tool.set(0)
            elif kl == "z":
                self.undo()
            elif kl == "u":
                self.live_kick(True, force=True)
            elif kl == "l":
                self.show_labels.set(not self.show_labels.get())
                v.request()
            elif kl == "p":
                self.show_prob.set(not self.show_prob.get())
                v.request()
                self.view_changed()
            elif k == "bracketleft":
                v_ = self._brush_var()
                v_.set(max(self.brush_min(self.tool.get()) if self.tool.get() in self.brush_vars else 0.5, v_.get() / 1.25))
                self.brush_lbls[self.tool.get() if self.tool.get() in self.brush_vars else M.CELL].set("%.1f" % v_.get())
            elif k == "bracketright":
                v_ = self._brush_var()
                v_.set(min(80.0, v_.get() * 1.25))
                self.brush_lbls[self.tool.get() if self.tool.get() in self.brush_vars else M.CELL].set("%.1f" % v_.get())


def _point_in_poly(x, y, P):
    px, py = P[:, 0], P[:, 1]
    qx, qy = np.roll(px, -1), np.roll(py, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((py > y) != (qy > y)) & (x < (qx - px) * (y - py) / (qy - py) + px)
    return bool(cross.sum() % 2)


def main(argv=None):
    root = tk.Tk()
    try:
        ttk.Style().theme_use("aqua" if MAC else ("vista" if sys.platform.startswith("win") else "clam"))
    except Exception:
        pass
    app = App(root)
    try:   # come to the front: a window started from Terminal can open behind other windows
        root.lift()
        root.attributes("-topmost", True)
        root.after(600, lambda: root.attributes("-topmost", False))
        root.focus_force()
    except Exception:
        pass
    args = [a for a in (argv or sys.argv[1:]) if not a.startswith("-") and a != "gui"]
    if args and os.path.exists(args[0]):
        root.after(300, lambda: app.open_image(args[0]))
    root.mainloop()
