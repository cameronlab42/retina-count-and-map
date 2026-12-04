"""Run saved models over every image in a folder (cells found, not yet reviewed)."""
from __future__ import annotations

import glob
import os
import threading
import traceback

from . import formats, imageio, roi_io
from . import model as M
from .project import Project, clean_extras, load_channel_names, load_extras, save_channel_names


def list_images(folder):
    """Every TIFF, .czi and .lif in the folder. A .lif project (or a .czi with several scenes) gives one
    entry per image in it. A z-stack is made flat the way it was set when the image was last opened in
    CellCount (maximum projection if it never was)."""
    out = []
    for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF", "*.czi", "*.CZI", "*.lif", "*.LIF"):
        out += glob.glob(os.path.join(folder, ext))
    res = []
    for f in sorted(set(out)):
        if formats.ext(f) in formats.STACK_EXT:
            try:
                imgs = formats.list_images(f)
            except Exception:
                imgs = []
            res += [formats.join(f, lab) for lab, _ in imgs] if imgs else [f]
        else:
            res.append(f)
    return res


def run_one(path, channel, name, model_path, progress=None, extra=False):
    """Find the cells of one channel of one image. Returns (n_cells, note)."""
    p = Project(path, channel, name, progress=progress, extra=extra)
    if not p.um_per_px:
        return None, "no pixel size saved in the image (open it once in CellCount to set it)"
    if p.state.get("review"):
        return None, "already being reviewed, left alone"
    m = M.StainModel.load(model_path)
    if m.rf is None:
        m.fit()
    if m.rf is None:
        return None, "the model has no training"
    p.model = m
    p.prepare(progress)
    if not p.state.get("contour"):
        cp = os.path.join(p.out_dir, p.stem_image + "_contour.roi")
        if os.path.exists(cp):
            p.set_contour(roi_io.read_contour(cp).tolist())
    m.rf.n_jobs = 1
    p.gen += 1
    p.predict_all(progress)
    p.detect(progress)
    p.cells_from_detection()
    p.export(reviewed=False)
    p.flush()
    return len(p.cells), "" if p.state.get("contour") else "no outline: whole image searched"


def run_batch(images, channel_models, names=None, progress=None, log=None, cancelled=None):
    """channel_models: {channel index: model path}, or {(channel index, extra count name): model path} for
    an extra count in a channel. names: channel names for the folder (or None)."""
    log = log or print
    results = []
    for k, path in enumerate(images):
        if cancelled and cancelled():
            break
        base = formats.display_name(path)
        try:
            info = imageio.inspect(path)
        except Exception as e:
            log("%s: could not be read (%s)" % (base, e))
            continue
        nm = load_channel_names(path, info["n_channels"])
        for key, mp in sorted(channel_models.items(), key=lambda kv: (kv[0] if isinstance(kv[0], tuple) else (kv[0], ""))):
            ch, exn = key if isinstance(key, tuple) else (key, None)
            if ch >= info["n_channels"]:
                log("%s: has no channel %d, skipped" % (base, ch + 1))
                continue
            name = exn or nm[ch]
            try:
                def pr(msg, frac, _b=base, _k=k):
                    if progress:
                        progress("%s (%d of %d): %s" % (_b, _k + 1, len(images), msg), frac)
                n, note = run_one(path, ch, name, mp, pr, extra=exn is not None)
                if n is None:
                    log("%s, %s: skipped, %s" % (base, name, note))
                else:
                    log("%s, %s: %d cells%s" % (base, name, n, (" (" + note + ")") if note else ""))
                    results.append((path, ch, n))
            except Exception as e:
                traceback.print_exc()
                log("%s, %s: failed (%s)" % (base, name, e))
    return results


def cli(args):
    if len(args) < 2:
        print("usage: python -m cellcount batch FOLDER MODEL.ccmodel [channel number, default 1]")
        return 2
    ch = int(args[2]) - 1 if len(args) > 2 else 0
    run_batch(list_images(args[0]), {ch: args[1]}, progress=lambda m, f: None)
    return 0


class BatchDialog:
    def __init__(self, app):
        import tkinter as tk
        from tkinter import ttk
        self.app, self.tk, self.ttk = app, tk, ttk
        self.win = w = tk.Toplevel(app.root)
        w.title("Run a saved model on a folder")
        w.geometry("820x540")
        self.folder = tk.StringVar()
        self.rows = []
        self.running = False
        self.stop = False
        f = ttk.Frame(w, padding=10)
        f.pack(fill="both", expand=True)
        r = ttk.Frame(f)
        r.pack(fill="x")
        ttk.Label(r, text="Folder of images").pack(side="left")
        ttk.Entry(r, textvariable=self.folder).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r, text="Choose...", command=self.choose).pack(side="left")
        self.info = tk.StringVar(value="Choose a folder. Every .tif, .czi and .lif in it is processed.")
        ttk.Label(f, textvariable=self.info, wraplength=600, justify="left").pack(anchor="w", pady=6)
        self.chan = ttk.LabelFrame(f, text="Channels: name each one and pick the model to run on it (or leave empty to skip it)",
                                   padding=8)
        self.chan.pack(fill="x")
        self.all = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, variable=self.all, text="Use these channel names for every image in the folder").pack(anchor="w", pady=4)
        r = ttk.Frame(f)
        r.pack(fill="x", pady=4)
        self.go = ttk.Button(r, text="Run", command=self.run)
        self.go.pack(side="left")
        ttk.Button(r, text="Stop after this image", command=lambda: setattr(self, "stop", True)).pack(side="left", padx=6)
        self.stat = tk.StringVar(value="")
        ttk.Label(r, textvariable=self.stat).pack(side="left", padx=6)
        self.log = tk.Text(f, height=12, wrap="word")
        self.log.pack(fill="both", expand=True, pady=(6, 0))
        if app.proj is not None:
            self.set_folder(os.path.dirname(app.proj.image_path))

    def choose(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(parent=self.win, title="Folder of images")
        if d:
            self.set_folder(d)

    def set_folder(self, d):
        tk, ttk = self.tk, self.ttk
        self.folder.set(d)
        imgs = list_images(d)
        for c in self.chan.winfo_children():
            c.destroy()
        self.rows = []
        if not imgs:
            self.info.set("No .tif, .czi or .lif images in this folder.")
            return
        n = 1
        for p in imgs[:40]:
            try:
                n = max(n, imageio.inspect(p)["n_channels"])
            except Exception:
                pass
        names = load_channel_names(imgs[0], n)
        self.info.set("%d images, up to %d channel%s." % (len(imgs), n, "" if n == 1 else "s"))
        for i in range(n):
            r = ttk.Frame(self.chan)
            r.pack(fill="x", pady=1)
            ttk.Label(r, text="Channel %d" % (i + 1), width=10).pack(side="left")
            nv = tk.StringVar(value=names[i])
            ttk.Entry(r, textvariable=nv, width=16).pack(side="left", padx=4)
            mv = tk.StringVar(value="")
            ttk.Entry(r, textvariable=mv, width=44).pack(side="left", padx=4)
            ttk.Button(r, text="Model...", command=lambda v=mv: self.pick(v)).pack(side="left")
            self.rows.append((nv, mv, i, None))
            for e in clean_extras(names, load_extras(imgs[0], n)).get(i, []):
                r = ttk.Frame(self.chan)
                r.pack(fill="x", pady=1)
                ttk.Label(r, text="  count:", width=10).pack(side="left")
                nv = tk.StringVar(value=e)
                ttk.Entry(r, textvariable=nv, width=16, state="readonly").pack(side="left", padx=4)
                mv = tk.StringVar(value="")
                ttk.Entry(r, textvariable=mv, width=44).pack(side="left", padx=4)
                ttk.Button(r, text="Model...", command=lambda v=mv: self.pick(v)).pack(side="left")
                self.rows.append((nv, mv, i, e))

    def pick(self, var):
        from tkinter import filedialog
        from .gui import models_dir
        p = filedialog.askopenfilename(parent=self.win, title="Saved stain model", initialdir=models_dir(),
                                       filetypes=[("CellCount model", "*.ccmodel")])
        if p:
            var.set(p)

    def run(self):
        from tkinter import messagebox
        if self.running:
            return
        d = self.folder.get().strip()
        imgs = list_images(d) if d else []
        cm = {(ch if ex is None else (ch, ex)): mv.get().strip() for nv, mv, ch, ex in self.rows if mv.get().strip()}
        if not imgs or not cm:
            messagebox.showinfo("CellCount", "Choose a folder and at least one model.", parent=self.win)
            return
        for mp in cm.values():
            if not os.path.exists(mp):
                messagebox.showerror("CellCount", "Model not found:\n%s" % mp, parent=self.win)
                return
        cur = self.app.proj.image_path if self.app.proj is not None else None
        imgs = [p for p in imgs if p != cur]
        mains = [r for r in self.rows if r[3] is None]
        names = [nv.get().strip() or "Channel %d" % (i + 1) for i, (nv, mv, ch, ex) in enumerate(mains)]
        if len(names) > 1 or names[0] != "Channel 1":
            if self.all.get():
                save_channel_names(imgs[0] if imgs else os.path.join(d, "x.tif"), names, True)
        self.running, self.stop = True, False
        self.go.state(["disabled"])
        if cur:
            self._log("(The image open in the main window is skipped: %s)" % os.path.basename(cur))

        def work():
            try:
                run_batch(imgs, cm, names, progress=lambda m, f: self.win.after(0, self.stat.set, m[:70]),
                          log=lambda s: self.win.after(0, self._log, s), cancelled=lambda: self.stop)
            finally:
                self.win.after(0, self._done)
        threading.Thread(target=work, daemon=True).start()

    def _log(self, s):
        self.log.insert("end", s + "\n")
        self.log.see("end")

    def _done(self):
        self.running = False
        self.go.state(["!disabled"])
        self.stat.set("Finished. Open each image to review its cells.")
