"""The window that sets how a z-stack is made flat (see stack.py)."""
from __future__ import annotations

import os
import queue
import threading
import traceback
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from . import formats, imageio, stack

_KEEP = []
PV_W = 560      # preview picture size on screen
SIDE_H = 170    # side view height

PICKS = [(0, "the strongest peak"), (1, "1st layer counted from slice 1"), (2, "2nd layer counted from slice 1"),
         (3, "3rd layer counted from slice 1"), (-1, "1st layer counted from the last slice"),
         (-2, "2nd layer counted from the last slice"), (-3, "3rd layer counted from the last slice")]
METHODS = [("bright", "brightness"), ("sharp", "sharpness (in focus)")]


def _to8(a, lo=None, hi=None):
    a = np.asarray(a, np.float32)
    if lo is None:
        v = a[a > 0] if (a > 0).sum() > 100 else a.ravel()
        lo, hi = np.percentile(v, 1), np.percentile(v, 99.7)
    hi = max(hi, lo + 1e-6)
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


class StackDialog(tk.Toplevel):
    """Modal. self.result = the saved settings dict, or None when cancelled."""

    def __init__(self, parent, path, info, names, guide=None):
        super().__init__(parent)
        self.path, self.info, self.names = path, info, list(names)
        self.base = imageio.default_project_dir(path)
        self.result = None
        self.cfg = stack.load_cfg(self.base)
        if guide is not None and not __import__("os").path.exists(stack.cfg_path(self.base)):
            self.cfg["guide"] = int(guide)    # first time: find the layer in the channel being counted
        self.n_z = int(info.get("n_z") or info.get("n_other") or 1)
        self.title("Z-stack: %s" % formats.display_name(path))
        self.transient(parent)
        self.q = queue.Queue()
        self.busy = False
        self.sc = None          # scores of the guide channel
        self.surf = stack.load_depth(self.base)
        self.pv = {}            # channel -> preview stack
        self.row = None
        self._img = self._side = None
        self.rd = None
        try:
            self.rd = formats.open_reader(path)   # metadata only; pixel reading happens in the jobs
        except Exception as e:
            messagebox.showerror("CellCount", str(e), parent=parent)
            self.destroy()
            return
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.after(100, self._poll)
        self.after(200, self._start)
        self.grab_set()
        self.wait_window(self)

    # ------------------------------------------------------------------ layout
    def _build(self):
        c, rd = self.cfg, self.rd
        zs = stack.z_step(rd, c)
        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.grid(row=0, column=1, sticky="nsew")
        W = 430
        um = rd.um_per_px
        t = "This image is a z-stack of %d slices" % self.n_z
        t += (", %.3g µm apart (%.3g µm deep)." % (zs, zs * (self.n_z - 1))) if (c.get("z_um") or rd.z_um) else \
            " (the file does not say how far apart: type it below)."
        t += " Choose how to use it. Whichever you choose, the outline and the cells stay flat (2-D)."
        ttk.Label(left, text=t, wraplength=W, justify="left").pack(anchor="w")
        first_time = not os.path.exists(stack.cfg_path(self.base))
        self.mode = tk.StringVar(value="slices" if first_time else c["mode"])
        ttk.Radiobutton(left, variable=self.mode, value="slices", command=self._mode_changed,
                        text="Keep all slices to look through while counting (Slice list, Page Up / Page Down);\n"
                             "the flat picture is the maximum projection").pack(anchor="w", pady=(8, 0))
        ttk.Radiobutton(left, variable=self.mode, value="max", command=self._mode_changed,
                        text="Brightest value through the whole stack (maximum projection)").pack(anchor="w")
        ttk.Radiobutton(left, variable=self.mode, value="layer", command=self._mode_changed,
                        text="Follow one layer (e.g. the INL) as its depth changes").pack(anchor="w")
        self.lay = ttk.LabelFrame(left, text="Finding the layer", padding=8)
        self.lay.pack(fill="x", pady=(8, 0))
        g = self.lay
        r = 0
        ttk.Label(g, text="Find it in channel").grid(row=r, column=0, sticky="w")
        self.guide = ttk.Combobox(g, state="readonly", width=24,
                                  values=["%d: %s" % (i + 1, n) for i, n in enumerate(self.names)])
        self.guide.current(min(int(c["guide"]), len(self.names) - 1))
        self.guide.grid(row=r, column=1, sticky="w", pady=2)
        self.guide.bind("<<ComboboxSelected>>", lambda e: self._guide_changed())
        r += 1
        ttk.Label(g, text="Layer = slice with most").grid(row=r, column=0, sticky="w")
        self.method = ttk.Combobox(g, state="readonly", width=24, values=[t for _, t in METHODS])
        self.method.current([k for k, _ in METHODS].index(c["method"]) if c["method"] in dict(METHODS) else 0)
        self.method.grid(row=r, column=1, sticky="w", pady=2)
        self.method.bind("<<ComboboxSelected>>", lambda e: self.refind())
        r += 1
        ttk.Label(g, text="Use").grid(row=r, column=0, sticky="w")
        self.pick = ttk.Combobox(g, state="readonly", width=30, values=[t for _, t in PICKS])
        self.pick.current([k for k, _ in PICKS].index(int(c.get("pick", 0))) if int(c.get("pick", 0)) in dict(PICKS) else 0)
        self.pick.grid(row=r, column=1, sticky="w", pady=2)
        self.pick.bind("<<ComboboxSelected>>", lambda e: self.refind())
        r += 1
        ttk.Label(g, text="Look only in slices").grid(row=r, column=0, sticky="w")
        f = ttk.Frame(g)
        f.grid(row=r, column=1, sticky="w", pady=2)
        self.z_from = tk.IntVar(value=int(c.get("z_from") or 0) + 1)
        self.z_to = tk.IntVar(value=int(c["z_to"]) + 1 if c.get("z_to") is not None else self.n_z)
        for v, txt in ((self.z_from, None), (self.z_to, "to")):
            if txt:
                ttk.Label(f, text=" to ").pack(side="left")
            sp = ttk.Spinbox(f, from_=1, to=self.n_z, width=5, textvariable=v, command=self.refind)
            sp.pack(side="left")
            sp.bind("<Return>", lambda e: self.refind())
            sp.bind("<FocusOut>", lambda e: self.refind())
        r += 1
        ttk.Label(g, text="Region size (µm)").grid(row=r, column=0, sticky="w")
        self.region = tk.DoubleVar(value=float(c["region_um"]))
        sp = ttk.Spinbox(g, from_=20, to=1000, increment=20, width=7, textvariable=self.region, command=self.refind)
        sp.grid(row=r, column=1, sticky="w", pady=2)
        sp.bind("<Return>", lambda e: self.refind())
        r += 1
        ttk.Label(g, text="Smoothing (regions)").grid(row=r, column=0, sticky="w")
        self.smooth = tk.DoubleVar(value=float(c["smooth"]))
        sp = ttk.Spinbox(g, from_=0, to=10, increment=0.5, width=7, textvariable=self.smooth, command=self.refind)
        sp.grid(row=r, column=1, sticky="w", pady=2)
        sp.bind("<Return>", lambda e: self.refind())
        r += 1
        ttk.Label(g, text="µm between slices").grid(row=r, column=0, sticky="w")
        self.zum = tk.DoubleVar(value=round(zs, 4))
        sp = ttk.Spinbox(g, from_=0.05, to=100, increment=0.1, width=7, textvariable=self.zum, command=self._band_changed)
        sp.grid(row=r, column=1, sticky="w", pady=2)
        sp.bind("<Return>", lambda e: self._band_changed())
        r += 1
        ttk.Label(g, wraplength=W - 20, justify="left", foreground="#555", text=(
            "The layer's depth is found in every region and joined into a smooth surface. Pick the channel "
            "where the layer is clearest (e.g. the stain you count, or DAPI with 'Use: 2nd layer' to skip "
            "the GCL). Regions with no clear layer are filled in from their neighbours.")).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.band_f = ttk.LabelFrame(left, text="Slices used around the layer", padding=8)
        self.band_f.pack(fill="x", pady=(8, 0))
        g = self.band_f
        depth = max(zs * (self.n_z - 1), zs)
        ttk.Label(g, text="Move the layer (µm)").grid(row=0, column=0, sticky="w")
        self.offset = tk.DoubleVar(value=float(c["offset_um"]))
        ttk.Scale(g, from_=-depth / 2, to=depth / 2, variable=self.offset, length=180,
                  command=lambda v: self._band_changed()).grid(row=0, column=1, sticky="w")
        self.off_l = ttk.Label(g, width=8)
        self.off_l.grid(row=0, column=2, sticky="w")
        ttk.Label(g, text="Thickness (µm)").grid(row=1, column=0, sticky="w")
        self.thick = tk.DoubleVar(value=float(c["thick_um"]))
        ttk.Scale(g, from_=zs, to=max(depth, 2 * zs), variable=self.thick, length=180,
                  command=lambda v: self._band_changed()).grid(row=1, column=1, sticky="w")
        self.th_l = ttk.Label(g, width=8)
        self.th_l.grid(row=1, column=2, sticky="w")
        ttk.Label(g, text="Combine slices by").grid(row=2, column=0, sticky="w")
        self.combine = tk.StringVar(value=c["combine"])
        f = ttk.Frame(g)
        f.grid(row=2, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(f, text="brightest (max)", variable=self.combine, value="max",
                        command=self._band_changed).pack(side="left")
        ttk.Radiobutton(f, text="mean", variable=self.combine, value="mean",
                        command=self._band_changed).pack(side="left", padx=6)
        ttk.Label(g, wraplength=W - 20, justify="left", foreground="#555", text=(
            "Move shifts the layer up or down everywhere (minus = towards slice 1). Make the thickness about "
            "one cell body, so cells of the layers above and below are left out.")).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        bf = ttk.Frame(left)
        bf.pack(fill="x", pady=(10, 0))
        self.ok_b = ttk.Button(bf, text="Use this", command=self.ok)
        self.ok_b.pack(side="right")
        ttk.Button(bf, text="Cancel", command=self.cancel).pack(side="right", padx=6)
        self.msg = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.msg, wraplength=W, justify="left").pack(anchor="w", pady=(8, 0))
        self.pbar = ttk.Progressbar(left, maximum=1.0)
        self.pbar.pack(fill="x")
        # preview
        top = ttk.Frame(right)
        top.pack(fill="x")
        ttk.Label(top, text="Preview of").pack(side="left")
        self.show_ch = ttk.Combobox(top, state="readonly", width=20,
                                    values=["%d: %s" % (i + 1, n) for i, n in enumerate(self.names)])
        self.show_ch.current(min(int(c["guide"]), len(self.names) - 1))
        self.show_ch.pack(side="left", padx=4)
        self.show_ch.bind("<<ComboboxSelected>>", lambda e: self._show_changed())
        self.show = tk.StringVar(value="flat")
        for v, txt in (("flat", "flat picture"), ("depth", "layer depth"), ("max", "max projection")):
            ttk.Radiobutton(top, text=txt, variable=self.show, value=v, command=self.redraw).pack(side="left", padx=3)
        self.cv = tk.Canvas(right, width=PV_W, height=PV_W, bg="black", highlightthickness=0, cursor="crosshair")
        self.cv.pack(pady=(6, 0))
        self.cv.bind("<Button-1>", self._click)
        self.cv.bind("<B1-Motion>", self._click)
        self.side_l = tk.StringVar(value="Side view along the yellow line (click the picture to move it).")
        ttk.Label(right, textvariable=self.side_l, foreground="#555").pack(anchor="w", pady=(6, 0))
        self.sv = tk.Canvas(right, width=PV_W, height=SIDE_H, bg="black", highlightthickness=0)
        self.sv.pack()
        self._mode_changed(first=True)
        self._band_labels()

    # ------------------------------------------------------------------ settings
    def _read_cfg(self):
        c = dict(self.cfg)
        c["mode"] = self.mode.get()
        c["guide"] = max(0, self.guide.current())
        c["method"] = METHODS[max(0, self.method.current())][0]
        c["pick"] = PICKS[max(0, self.pick.current())][0]

        def num(v, d):
            try:
                return float(v.get())
            except (tk.TclError, ValueError):
                return d
        a = int(num(self.z_from, 1)) - 1
        b = int(num(self.z_to, self.n_z)) - 1
        a, b = max(0, min(self.n_z - 1, a)), max(0, min(self.n_z - 1, b))
        c["z_from"], c["z_to"] = min(a, b), max(a, b)
        c["region_um"] = max(10.0, num(self.region, 60.0))
        c["smooth"] = max(0.0, num(self.smooth, 1.0))
        z = num(self.zum, stack.z_step(self.rd))
        c["z_um"] = z if (z > 0 and (not self.rd.z_um or abs(z - self.rd.z_um) > 1e-6)) else None
        c["offset_um"] = round(num(self.offset, 0.0), 2)
        c["thick_um"] = round(num(self.thick, 8.0), 2)
        c["combine"] = self.combine.get()
        return c

    def _band_labels(self):
        try:
            self.off_l.config(text="%+.1f" % self.offset.get())
            self.th_l.config(text="%.1f" % self.thick.get())
        except tk.TclError:
            pass

    def _mode_changed(self, first=False):
        lay = self.mode.get() == "layer"
        for fr in (self.lay, self.band_f):
            for w in fr.winfo_children():
                try:
                    w.configure(state=("readonly" if isinstance(w, ttk.Combobox) else "normal") if lay else "disabled")
                except tk.TclError:
                    pass
                for w2 in w.winfo_children():
                    try:
                        w2.configure(state="normal" if lay else "disabled")
                    except tk.TclError:
                        pass
        if not first:
            if lay and self.sc is None and not self.busy:
                self._start()
            self.redraw()

    def _band_changed(self):
        self._band_labels()
        self.redraw()

    # ------------------------------------------------------------------ background jobs
    def _job(self, fn, done, label):
        if self.busy:
            return False
        self.busy = True
        self.msg.set(label)
        self.ok_b.state(["disabled"])

        def work():
            rd = None
            try:
                rd = formats.open_reader(self.path)
                res = fn(rd)
                self.q.put(("done", done, res))
            except Exception as e:
                traceback.print_exc()
                self.q.put(("error", str(e)))
            finally:
                if rd is not None:
                    rd.close()
        threading.Thread(target=work, daemon=True).start()
        return True

    def _progress(self, msg, frac):
        self.q.put(("progress", msg, frac))

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "progress":
                    if m[1]:
                        self.msg.set(m[1])
                    self.pbar["value"] = m[2]
                elif m[0] == "done":
                    self.busy = False
                    self.pbar["value"] = 0
                    self.ok_b.state(["!disabled"])
                    m[1](m[2])
                elif m[0] == "error":
                    self.busy = False
                    self.pbar["value"] = 0
                    self.ok_b.state(["!disabled"])
                    self.msg.set("Something went wrong: %s" % m[1])
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll)

    def _start(self):
        """Read the guide channel once (scores + preview), unless that was done before."""
        g = max(0, self.guide.current())
        sc = stack.load_scores(self.base, g, self.rd)
        pp = stack.preview_path(self.base, g)
        if sc is not None and os.path.exists(pp):
            self.sc = sc
            self.pv[g] = np.load(pp, mmap_mode="r")
            self.refind()
            return
        if self.mode.get() != "layer":
            self._show_changed()
            return

        def fn(rd):
            return stack.scan(rd, self.base, g, self._progress)

        def done(res):
            self.sc, self.pv[g] = res
            self.refind()
        self._job(fn, done, "Reading the stack of %s once (a few minutes for a large image)..." % self.names[g])

    def _guide_changed(self):
        self.sc = None
        self.surf = None
        self._start()

    def refind(self):
        if self.sc is None:
            return
        c = self._read_cfg()
        try:
            self.surf = stack.find_surface(self.sc, c, self.rd)
        except Exception as e:
            traceback.print_exc()
            self.msg.set("Could not find the layer: %s" % e)
            return
        u = self.surf["used"]
        d = self.surf["depth"]
        self.msg.set("Layer found in %d%% of the regions (the rest filled in). It lies between slices %.1f and %.1f."
                     % (round(100 * u.mean()), d.min() + 1, d.max() + 1))
        self.redraw()
        if getattr(self, "_ok_after", False):
            self._ok_after = False
            self.ok()

    def _show_changed(self):
        ch = max(0, self.show_ch.current())
        if ch in self.pv:
            self.redraw()
            return
        pp = stack.preview_path(self.base, ch)
        if os.path.exists(pp):
            a = np.load(pp, mmap_mode="r")
            if a.shape[0] == self.n_z:
                self.pv[ch] = a
                self.redraw()
                return

        def fn(rd):
            return stack.preview_stack(rd, self.base, ch, self._progress)

        def done(a):
            self.pv[ch] = a
            self.msg.set("")
            if self.mode.get() == "layer" and self.sc is None:
                self._start()
            self.redraw()
        self._job(fn, done, "Reading a small copy of %s for the preview..." % self.names[ch])

    # ------------------------------------------------------------------ drawing
    def _click(self, e):
        pv = self._cur_pv()
        if pv is None:
            return
        s = self._scale(pv)
        self.row = int(max(0, min(pv.shape[1] - 1, e.y / s)))
        self.redraw()

    def _cur_pv(self):
        ch = max(0, self.show_ch.current())
        if ch not in self.pv:
            return None
        return self.pv[ch]

    def _scale(self, pv):
        return min(PV_W / pv.shape[2], PV_W / pv.shape[1])

    def redraw(self):
        self._band_labels()
        self.cv.delete("all")
        self.sv.delete("all")
        pv = self._cur_pv()
        if pv is None:
            ch = max(0, self.show_ch.current())
            if not self.busy:
                self._show_changed()
            self.cv.create_text(PV_W / 2, PV_W / 2, fill="white", text="Reading %s..." % self.names[ch])
            return
        c = self._read_cfg()
        nz, h, w = pv.shape
        s = self._scale(pv)
        if self.row is None:
            self.row = h // 2
        lay = c["mode"] == "layer" and self.surf is not None
        show = self.show.get()
        if show == "depth" and lay:
            d = self.surf["depth"]
            col = _jet((d - d.min()) / max(1e-6, d.max() - d.min()))
            col[~self.surf["used"]] = (col[~self.surf["used"]] * 0.45).astype(np.uint8)
            im = Image.fromarray(col, "RGB").resize((int(w * s), int(h * s)), Image.NEAREST)
            self.side_l.set("Layer depth: blue = slice %.1f, red = slice %.1f; dimmed regions had no clear layer "
                            "and were filled in." % (d.min() + 1, d.max() + 1))
        else:
            mx = self._maxproj(pv)
            if show == "flat" and lay:
                a = stack.flatten_preview(pv, c, self.rd, self.surf["depth"], float(self.surf["region_px"]))
            else:
                a = mx
            lo, hi = self._range(pv, mx)
            im = Image.fromarray(_to8(a, lo, hi), "L").resize((int(w * s), int(h * s)), Image.BILINEAR)
            self.side_l.set("Side view along the yellow line (click the picture to move it). Depth is stretched; "
                            "slice 1 at the top.")
        self._img = ImageTk.PhotoImage(im)
        self.cv.create_image(0, 0, image=self._img, anchor="nw")
        y = self.row * s
        self.cv.create_line(0, y, w * s, y, fill="yellow")
        # side view
        sv = stack.side_view(pv, self.row)
        si = Image.fromarray(_to8(sv, *self._range(pv, self._maxproj(pv))), "L").resize((int(w * s), SIDE_H), Image.BILINEAR)
        self._side = ImageTk.PhotoImage(si)
        self.sv.create_image(0, 0, image=self._side, anchor="nw")
        if lay:
            f = stack.preview_factor(self.rd)
            S = stack.Surface(self.surf["depth"], float(self.surf["region_px"]) / f, h, w)
            zc = S.rows(self.row, self.row + 1)[0]
            off, half = stack.band(c, self.rd)
            zh = SIDE_H / nz

            def line(zv, colr, dash=None):
                xs = np.linspace(0, w - 1, min(w, 300)).astype(int)
                pts = []
                for x in xs:
                    pts += [x * s, (zv[x] + 0.5) * zh]
                self.sv.create_line(*pts, fill=colr, dash=dash)
            line(zc, "#3c9")
            line(zc + off - half, "#f55", (4, 2))
            line(zc + off + half, "#f55", (4, 2))
            self.side_l.set(self.side_l.get() + " Green = layer found, red = slices used.")

    def _maxproj(self, pv):
        """Maximum projection of a preview stack (kept, as it is the same every time)."""
        k = id(pv)
        mp = self.__dict__.setdefault("_mp", {})
        if k not in mp:
            mp[k] = np.asarray(pv).max(axis=0)
        return mp[k]

    def _range(self, pv, mx):
        """One dark / bright range per channel (from its max projection), so the flat picture and the
        max projection can be compared."""
        k = id(pv)
        rg = self.__dict__.setdefault("_rg", {})
        if k not in rg:
            v = mx[mx > 0] if (mx > 0).sum() > 100 else mx.ravel()
            rg[k] = (float(np.percentile(v, 1)), float(np.percentile(v, 99.7)))
        return rg[k]

    # ------------------------------------------------------------------ closing
    def ok(self):
        c = self._read_cfg()
        if c["mode"] == "layer":
            if self.surf is None:
                if self.busy:
                    self.msg.set("Please wait until the stack has been read.")
                    return
                self._ok_after = True
                self._start()
                return
            stack.save_depth(self.base, self.surf)
        stack.save_cfg(self.base, c)
        self.result = stack.load_cfg(self.base)
        self._close()

    def cancel(self):
        self.result = None
        self._close()

    def _close(self):
        _KEEP.append(self)     # a reading job may still hold this window: never let a worker thread free it
        del _KEEP[:-4]
        try:
            if self.rd is not None:
                self.rd.close()
        except Exception:
            pass
        self.grab_release()
        self.destroy()


def _jet(t):
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)
