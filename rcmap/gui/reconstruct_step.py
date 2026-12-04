"""Step 3: fold the flat-mount back onto the eye cup (RetinaMap's Retistruct port), with RetinaMap's
Reconstruct-tab controls: the picture (warped onto the eye cup), the cells with their own colour and size,
grid, tears, mesh, scale bar and sizes.

The reconstruction is made once; afterwards the dorsal mark, eye and mirror options can change freely and
the views turn to match (core/recon.py). Changing the outline, tears or rim angle marks it out of date.
"""
from __future__ import annotations

import math
import os
import time

from PySide6 import QtCore, QtWidgets

from ..core import recon as RC
from .controls import Controls, Slider, scroll_panel
from .mapctx import ROI_COLOURS, save_figure
from .plot import Plot
from .zoomplot import Background, PictureSampler, PolarWarper, ZoomPan, render_flat

GRID_COLOURS = ["auto", "white", "black", "grey", "red", "blue", "cyan", "yellow", "magenta", "orange", "lime"]


class ReconstructStep(QtWidgets.QWidget):
    changed = QtCore.Signal()            # a new reconstruction was made
    editDorsal = QtCore.Signal()         # go to step 1 with the dorsal tool
    profileEdited = QtCore.Signal()      # the rim angle was changed here (Rim check)

    def __init__(self, jobs, ctx):
        super().__init__()
        self.jobs = jobs
        self.ctx = ctx
        self._stop = False
        self._running = False
        self._warp = None
        self._warp_key = None
        self.plot = Plot()
        self.zp = ZoomPan(self.plot)
        self.zp.viewChanged.connect(self._detail)
        self.bg = Background(self)
        self.bg.done.connect(self._detail_done)
        self._det_art = None
        self._det_tag = None
        self._det_warper = (None, None)
        self._zp_view = None
        self._rim = None
        ctx.cellsChanged.connect(lambda *_: self.refresh())

        c = self.c = Controls("rec.")
        c.changed.connect(lambda name, comp: self.redraw())
        c.sec("Reconstruction")
        self.state = c.label()
        self.state.setTextFormat(QtCore.Qt.RichText)
        row = c.buttons([("Reconstruct", self.run), ("Stop", self.stop)])
        self.run_btn, self.stop_btn = row
        from .style import primary
        primary(self.run_btn)
        self.stop_btn.setEnabled(False)
        self.quality = c.label()
        c.note("Deformation eL measures how much the flat-mount had to stretch to fit the eye cup (Sterratt et al. "
               "2013): below about 0.1 is good. A few flipped triangles are normal; many mean a tear is probably "
               "misplaced.")
        c.sec("Dorsal mark")
        c.note("The dorsal mark can be moved at any time, also now: the reconstruction and all maps turn to match "
               "without reconstructing again. The same goes for the eye (left/right) and the mirror options.")
        self.turn = c.label()
        c.button("Move the dorsal mark…", self.editDorsal.emit)

        c.sec("View")
        c.radio("view", "polar", (("polar", "Polar plot (reconstructed retina)"),
                                  ("flat", "Flat-mount with Retistruct gridlines"),
                                  ("rim", "Rim check map (run it below)")))
        c.note("Zoom like the picture in steps 1 and 2: pinch or scroll wheel zooms about the pointer, two-finger "
               "scroll or dragging moves, double-click or 0 shows it all. The picture is drawn at full resolution "
               "for the part you are looking at.")
        c.check("img", "Picture (warped in the polar view)", True)
        c.check("cells", "Cells", True)
        c.check("grid", "Gridlines", True)
        c.check("tears", "Tears (polar view)", True)
        c.check("mesh", "Mesh", False)
        c.check("sb", "Scale bar (flat-mount view)", True)
        c.check("dup", "Flat-mount: rotate so dorsal is at the top", True)
        c.check("glab", "Grid labels (30°, 60°...)", True)
        c.combo("gstep", "Grid spacing (°)", ["10", "15", "20", "30", "45"], "15")
        c.combo("gcol", "Grid colour", GRID_COLOURS, "auto")
        c.entry("title", "Title", "")
        c.sec("Sizes")
        c.slider("cell_size", "Marker size", 0.5, 10, 2.5, 0.5)
        c.slider("cell_alpha", "Marker opacity", 0.1, 1, 0.8, 0.05)
        c.slider("tear_lw", "Tear line width", 0.5, 6, 2.0, 0.5)
        c.slider("grid_alpha", "Grid opacity", 0.05, 1, 0.5, 0.05)
        c.slider("label_size", "N / D / T / V label size", 6, 30, 13, 1)
        c.slider("sb_fs", "Scale bar text size", 5, 30, 10, 1)
        c.slider("sb_lw", "Scale bar thickness", 1, 10, 3, 0.5)

        c.sec("Points to show: tick, colour, size")
        c.buttons([("All", lambda: self._all(True)), ("None", lambda: self._all(False))])
        self.group_box = QtWidgets.QWidget()
        self.group_lay = QtWidgets.QVBoxLayout(self.group_box)
        self.group_lay.setContentsMargins(0, 0, 0, 0)
        c.add(self.group_box)
        c.note("Size 0 = the Marker size above. Colours are the count's colour everywhere in the app.")
        self.rows = {}

        c.sec("Rim check: is peripheral retina missing?")
        c.note("The reconstruction fits the eye's size to the tissue, so it cannot see missing periphery by itself. "
               "Give it the eye's size and it estimates the rim angle the tissue reaches and, with the optic disc "
               "marked, which petals look trimmed.")
        from retinamap import rimcheck as RIM
        c.radio("rim_src", "published", (("published", "Published average: complete retina %.2f ± %.2f mm²"
                                          % (RIM.PUBLISHED_AREA_MM2, RIM.PUBLISHED_AREA_SD)),
                                         ("area", "Your complete-retina area (mm²)"),
                                         ("radius", "Your retina radius (mm, half the inner eye diameter)")))
        c.note(RIM.PUBLISHED_REF)
        c.entry("rim_area", "Complete-retina area (mm²)", "")
        c.entry("rim_radius", "Retina radius (mm)", "")
        c.entry("rim_full", "Whole eye's rim angle from the pole (°), blank = from the age", "")
        self.rim_age = c.note("")
        c.button("Check", self.rim_check, primary=True)
        self.rim_out = c.label()
        self.rim_use = c.button("Use the estimated rim angle and reconstruct", self.rim_use_est)
        self.rim_use.setEnabled(False)

        c.sec("Save")
        c.buttons([("PNG", lambda: self.save("png")), ("PDF", lambda: self.save("pdf")), ("SVG", lambda: self.save("svg"))])
        c.button("Save reconstructed picture (PNG)…", self.save_warped)
        c.button("Save wholemount + reconstruction side by side (PNG)…", self.save_pair)
        c.sec("Log")
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        c.add(self.log)
        c.end()
        c.lay.addStretch()

        split = QtWidgets.QSplitter()
        split.addWidget(self.plot)
        split.addWidget(scroll_panel(c, 410))
        split.setStretchFactor(0, 1)
        split.setSizes([880, 420])
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    # ------------------------------------------------------------------ project
    @property
    def project(self):
        return self.ctx.project

    @property
    def rec(self):
        return self.ctx.recon

    def set_project(self, p):
        self.c.bind(p.style if p else None)
        self._warp_key = None
        self.refresh()

    def refresh(self):
        self._rim_note()
        self._fill_groups()
        self._update_state()
        self.redraw()

    def _fill_groups(self):
        names = self.ctx.names() if self.project else []
        cols = self.ctx.colours() if self.project else {}
        st = self.project.style if self.project else None
        if [n for n in self.rows] == names:
            for n, r in self.rows.items():
                r["col"].blockSignals(True)
                i = r["col"].findText(cols.get(n, ""))
                if i < 0:
                    r["col"].addItem(cols.get(n, ""))
                    i = r["col"].count() - 1
                r["col"].setCurrentIndex(i)
                r["col"].blockSignals(False)
            return
        for r in self.rows.values():
            r["w"].hide()
            r["w"].deleteLater()
        self.rows = {}
        hidden = set(st.get("rec.hidden") or []) if st else set()
        sizes = dict(st.get("rec.sizes") or {}) if st else {}
        for n in names:
            w = QtWidgets.QWidget()
            g = QtWidgets.QGridLayout(w)
            g.setContentsMargins(0, 2, 0, 2)
            cb = QtWidgets.QCheckBox(n)
            cb.setChecked(n not in hidden)
            cb.toggled.connect(self._groups_changed)
            col = QtWidgets.QComboBox()
            cur = cols.get(n, "red")
            col.addItems(([cur] if cur not in ROI_COLOURS else []) + ROI_COLOURS)
            col.setCurrentText(cur)
            col.currentTextChanged.connect(lambda t, n=n: self._colour(n, t))
            sz = Slider(0, 10, float(sizes.get(n, 0)), 0.5)
            sz.released.connect(lambda *_: self._groups_changed())
            g.addWidget(cb, 0, 0)
            g.addWidget(col, 0, 1)
            if self.ctx.derived(n):
                x = QtWidgets.QPushButton("✕")
                x.setToolTip("Remove this group (made on the Co-localisation tab)")
                x.setMaximumWidth(30)
                x.clicked.connect(lambda *_, n=n: self._remove(n))
                g.addWidget(x, 0, 2)
            g.addWidget(QtWidgets.QLabel("size"), 1, 0, QtCore.Qt.AlignRight)
            g.addWidget(sz, 1, 1, 1, 2)
            self.group_lay.addWidget(w)
            self.rows[n] = dict(w=w, cb=cb, col=col, size=sz)

    def _groups_changed(self, *_):
        st = self.project.style if self.project else None
        if st is not None:
            st.set("rec.hidden", [n for n, r in self.rows.items() if not r["cb"].isChecked()], "retina")
            st.set("rec.sizes", {n: r["size"].value() for n, r in self.rows.items() if r["size"].value() > 0}, "retina")
            self.c.changed.emit("groups", False)
        self.redraw()

    def _colour(self, name, col):
        self.ctx.set_colour(name, col)
        self.ctx.cellsChanged.emit(name)

    def _remove(self, name):
        if QtWidgets.QMessageBox.question(self, "Remove group", "Remove the group %s?" % name) == QtWidgets.QMessageBox.Yes:
            self.ctx.remove_group(name)

    def _all(self, on):
        for r in self.rows.values():
            r["cb"].blockSignals(True)
            r["cb"].setChecked(on)
            r["cb"].blockSignals(False)
        self._groups_changed()

    def _update_state(self):
        p = self.project
        if p is None:
            self.state.setText("No retina open.")
            self.run_btn.setEnabled(False)
            return
        probs = RC.can_reconstruct(p)
        self.run_btn.setEnabled(not probs and not self._running)
        if self.rec is None:
            msg = "<b>Not reconstructed yet.</b>"
        else:
            why = self.rec.stale(p)
            msg = ("<b style='color:#b35900'>Out of date:</b> %s Click Reconstruct again." % why) if why else \
                  "<b style='color:#2da44e'>Up to date.</b>"
        if probs:
            msg += "<br><span style='color:#b35900'>Before reconstructing: %s</span>" % " ".join(probs)
        self.state.setText(msg)
        if self.rec is not None:
            m = self.rec.meta
            rec = self.ctx.rec()
            lines = ["Deformation eL: %.4f%s" % (self.rec.eL, "  (good)" if self.rec.eL < 0.1 else "  (high: check the tears)"),
                     "Flipped triangles: %d" % int(m.get("flipped", self.rec.saved.nflip)),
                     "Rim: %.1f° from the pole   radius: %.0f µm" % (m.get("rim_deg", math.degrees(self.rec.saved.phi0) + 90),
                                                                    self.rec.saved.R)]
            import numpy as np
            for g in (rec.groups if rec else []):
                n_in = int(np.isfinite(np.asarray(g["phi"], float)).sum())
                lines.append("%s: %d cells on the retina%s" % (g["name"], n_in,
                             "" if n_in == len(g["phi"]) else " (%d outside the outline)" % (len(g["phi"]) - n_in)))
            self.quality.setText("\n".join(lines))
            try:
                d = math.degrees(self.rec.rotation(p.profile, p.geometry))
                self.turn.setText("Turned by %.1f° from where the mark was when reconstructed." % d if abs(d) > 0.05 else
                                  "The mark is where it was when reconstructed.")
            except Exception:
                self.turn.setText("")
            try:
                with open(os.path.join(p.folder, "reconstruction", "report.txt"), encoding="utf-8") as fh:
                    self.log.setPlainText(fh.read())
            except OSError:
                pass
        else:
            self.quality.setText("")
            self.turn.setText("")

    # ------------------------------------------------------------------ running
    def run(self):
        p = self.project
        if p is None or self._running:
            return
        self._stop = False
        self._running = True
        self.stop_btn.setEnabled(True)
        self.run_btn.setEnabled(False)
        self.log.clear()
        t0 = time.time()

        def work(progress):
            return RC.run(p, progress=progress, should_stop=lambda: self._stop)

        def done(rec):
            self._running = False
            self.stop_btn.setEnabled(False)
            self.ctx.set_recon(rec)
            self._warp_key = None
            self.refresh()
            self.changed.emit()
            self.window().statusBar().showMessage("Reconstructed in %.0f s: eL %.4f" % (time.time() - t0, rec.eL), 15000)

        def failed(e):
            self._running = False
            self.stop_btn.setEnabled(False)
            self._update_state()
            if "Stopped" not in str(e):
                from .dialogs import show_error
                show_error(self, "Reconstruction failed", e)
        if not self.jobs.run(work, done, "Reconstructing...", on_error=failed):
            self._running = False
            self.stop_btn.setEnabled(False)
            self._update_state()
            QtWidgets.QMessageBox.information(self, "Reconstruct", "Another step is still running. Try again when it has finished.")

    def stop(self):
        self._stop = True

    # ------------------------------------------------------------------ drawing
    def _kw(self):
        c = self.c
        groups = [n for n, r in self.rows.items() if r["cb"].isChecked()]
        colours = {n: r["col"].currentText() for n, r in self.rows.items()}
        sizes = {n: r["size"].value() for n, r in self.rows.items() if r["size"].value() > 0}
        gcol = c.get("gcol")
        return groups, colours, sizes, (None if gcol == "auto" else gcol)

    def _step(self):
        return self.c.num("gstep", 15) or 15

    def _warped(self, rec):
        img = self.ctx.img()
        if img is None:
            return None
        k = (self.ctx._rec_key, self.ctx._img_key)
        if k != self._warp_key:
            from retinamap import figures as FG
            self._warp = FG.warp_image_polar(rec, img)
            self._warp_key = k
        return self._warp

    def draw_into(self, fig, view=None, title=None):
        from retinamap import figures as FG
        c = self.c
        rec = self.ctx.rec()
        groups, colours, sizes, gcol = self._kw()
        title = title if title is not None else (c.get("title") or None)
        view = view or c.get("view")
        if view == "rim":
            return self._draw_rim(fig, rec)
        if view == "polar":
            FG.draw_recon_polar(fig, rec, c.get("grid"), c.get("cells"), c.get("tears"), c.get("mesh"), title=title,
                                groups=groups, cell_size=c.num("cell_size", 2.5), cell_alpha=c.num("cell_alpha", 0.8),
                                colours=colours, tear_lw=c.num("tear_lw", 2), label_size=c.num("label_size", 13),
                                grid_alpha=c.num("grid_alpha", 0.5), sb=False,
                                warped=self._warped(rec) if c.get("img") else None, grid_step=self._step(),
                                grid_labels=c.get("glab"), sizes=sizes, grid_col=gcol)
        else:
            FG.draw_recon_flat(fig, rec, self.ctx.img() if c.get("img") else None, c.get("grid"), c.get("cells"),
                               c.get("mesh"), title=title, groups=groups, cell_size=c.num("cell_size", 2.5),
                               cell_alpha=c.num("cell_alpha", 0.8), colours=colours, grid_alpha=c.num("grid_alpha", 0.5),
                               sb=c.get("sb"), sb_fs=c.num("sb_fs", 10), sb_lw=c.num("sb_lw", 3), grid_step=self._step(),
                               sizes=sizes, grid_col=gcol, dorsal_up=c.get("dup"))

    def redraw(self, *_):
        if not self.isVisible():
            return
        p = self.project
        if p is None:
            return self.plot.message("Open a retina first.")
        if self.rec is None:
            return self.plot.message("No reconstruction yet.\nMark the outline, tears and dorsal edge in step 1,\nthen click Reconstruct.")
        fig = self.plot.fig
        fig.clear()
        self._det_art = None
        try:
            self.draw_into(fig)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self.plot.message("Could not draw the reconstruction:\n%s" % e)
        view = self.c.get("view")
        if fig.axes:
            self.zp.attach(fig.axes[0], keep=(view == self._zp_view))
        self._zp_view = view
        self.plot.draw()
        self._detail()

    # ------------------------------------------------------------------ full-resolution picture when zoomed
    def _detail(self):
        ax = self.zp.ax
        if self._det_art is not None:
            try:
                self._det_art.remove()
            except Exception:
                pass
            self._det_art = None
            self.plot.draw()
        view = self.c.get("view")
        chans = self.ctx.channels_fn() or []
        rec = self.ctx.rec()
        if ax is None or rec is None or not chans or not self.c.get("img") or view == "rim" or not self.zp.zoomed():
            self._det_tag = None
            return
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        bb = ax.bbox
        k = min(1.0, 1800.0 / max(bb.width, bb.height, 1))
        nw, nh = max(8, int(bb.width * k)), max(8, int(bb.height * k))
        sampler = PictureSampler(chans)
        if view == "polar":
            key = self.ctx._rec_key
            if self._det_warper[0] != key:
                self._det_warper = (key, PolarWarper(rec))
            w = self._det_warper[1]
            fn = lambda: w.render(sampler, x0, x1, y0, y1, nw, nh)
        else:
            Minv = self._flat_minv(rec) if self.c.get("dup") else None
            fn = lambda: render_flat(rec, sampler, Minv, x0, x1, y0, y1, nw, nh)
        tag = (view, x0, x1, y0, y1, id(ax))
        self._det_tag = tag
        self.bg.run(fn, tag)

    @staticmethod
    def _flat_minv(rec):
        import numpy as np
        from retinamap import density as D
        sc = rec.scale or 1.0
        fn_um, Mu, _ = D.flat_transform(rec, True, bool(getattr(rec, "LRflip", False)), bool(getattr(rec, "DVflip", False)))
        if fn_um is None:
            return None
        S, Si = np.diag([sc, sc, 1.0]), np.diag([1 / sc, 1 / sc, 1.0])
        return np.linalg.inv(Si @ Mu @ S)

    def _detail_done(self, tag, rgba):
        ax = self.zp.ax
        if rgba is None or tag != self._det_tag or ax is None or id(ax) != tag[5]:
            return
        if self._det_art is not None:
            try:
                self._det_art.remove()
            except Exception:
                pass
        _, x0, x1, y0, y1, _ = tag
        xl, yl = ax.get_xlim(), ax.get_ylim()
        self._det_art = ax.imshow(rgba, extent=[x0, x1, y0, y1], origin="upper", zorder=0.5,
                                  interpolation="nearest")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        self.plot.draw()

    # ------------------------------------------------------------------ rim check
    def _rim_full_default(self):
        from ..core.ages import AgeTable
        pr = self.project.profile
        if pr.rim_full_deg:
            return float(pr.rim_full_deg)
        try:
            return float(AgeTable().rim_angle(pr.age or None)[0])
        except Exception:
            from retinamap import rimcheck as RIM
            return RIM.DEFAULT_RIM_FULL

    def _rim_note(self):
        p = self.project
        if p is None:
            return
        t = "Whole eye's rim angle used: %.1f° (%s)." % (self._rim_full_default(),
                                                        "typed in step 1" if p.profile.rim_full_deg else "from the age")
        if not p.profile.adult():
            t += " This is not an adult retina: the published size is for adult eyes, so give your own size."
        self.rim_age.setText(t)

    def rim_check(self):
        import numpy as np
        from retinamap import rimcheck as RIM
        rec = self.ctx.rec()
        if rec is None:
            return QtWidgets.QMessageBox.information(self, "Rim check", "Reconstruct first.")
        c = self.c
        src = c.get("rim_src")
        try:
            rim_full = c.num("rim_full") or self._rim_full_default()
            area = c.num("rim_area") if src == "area" else None
            radius = c.num("rim_radius") if src == "radius" else None
            if (src == "area" and not area) or (src == "radius" and not radius):
                raise ValueError
        except ValueError:
            return QtWidgets.QMessageBox.information(self, "Rim check", "Type the eye's size (area or radius) first.")
        od = np.array([rec.od_flat]) if getattr(rec, "od_flat", None) is not None else None
        try:
            res = RIM.rim_check(rec, od, src, area, radius, rim_full)
        except Exception as e:
            from .dialogs import show_error
            return show_error(self, "Rim check failed", e)
        self._rim = res
        self.rim_out.setText(RIM.report_text(res))
        self.rim_use.setEnabled(res["missing_deg"] > 0.5 and not res["larger_than_expected"] and res["rim_est"] >= 60)
        c.set("view", "rim")
        self.redraw()

    def rim_use_est(self):
        res = self._rim
        if res is None:
            return
        new = round(res["rim_est"] * 2) / 2
        warn = ""
        if res["fraction"] < 0.75:
            warn = ("\n\nCaution: the tissue is only %.0f%% of the expected complete retina. Unless you know a lot "
                    "of periphery is missing, the eye is more likely just smaller than this eye size (e.g. a young "
                    "animal or another strain). Use a size measured on this eye." % (100 * res["fraction"]))
        if QtWidgets.QMessageBox.question(
                self, "Rim check", "Set the rim angle to %.1f° (what the tissue reaches) and the whole eye's rim angle "
                "to %g° (used for the visual field), and reconstruct again?%s" % (new, res["rim_full"], warn)) \
                != QtWidgets.QMessageBox.Yes:
            return
        pr = self.project.profile
        pr.set("rim_deg", float(new), "rim check")
        pr.set("rim_full_deg", float(res["rim_full"]), "rim check")
        self.profileEdited.emit()
        self.c.set("view", "polar")
        self.run()

    def _draw_rim(self, fig, rec):
        import numpy as np
        from retinamap import density as D
        res = self._rim
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.92])
        ax.set_aspect("equal")
        ax.axis("off")
        if res is None:
            ax.text(0.5, 0.5, "Click Check under Rim check.", ha="center", va="center", transform=ax.transAxes,
                    color="#5f6b73", fontsize=13)
            return
        O, cut = D.flat_outline_um(rec)
        O = O / 1000.0
        ax.plot(np.r_[O[:, 0], O[:1, 0]], np.r_[O[:, 1], O[:1, 1]], color="#bbb", lw=1)
        D.mirror_axes(ax, rec)
        for pt in res["petals"]:
            q = O[pt["idx"]]
            col = "#d62728" if pt["short"] else "#2ca02c"
            ax.plot(q[:, 0], q[:, 1], color=col, lw=3)
            m = q[len(q) // 2]
            ax.text(m[0], m[1], " %.0f µm\n %.0f%%" % (pt["median_um"], pt["pct_expected"]), color=col, fontsize=9,
                    fontweight="bold")
        if getattr(rec, "od_flat", None) is not None:
            cc = np.asarray(rec.od_flat, float) * (rec.scale or 1.0) / 1000.0
            ax.plot(cc[0], cc[1], "o", mfc="none", mec="#e000e0", ms=12, mew=2)
            ax.text(cc[0], cc[1], "  OD", color="#e000e0", fontweight="bold")
        fig.text(0.5, 0.98, "Retinal margin: green = complete, red = looks trimmed (distance from the optic disc)"
                 if res["petals"] else "Mark the optic disc in step 1 to check each petal", ha="center", va="top",
                 fontsize=10)

    def _folder(self):
        d = self.project.path("results")
        os.makedirs(d, exist_ok=True)
        return d

    def save(self, ext):
        if self.rec is None:
            return
        name = "reconstruction_%s_%s.%s" % (self.c.get("view"), self.project.profile.name or "retina", ext)
        p = save_figure(self, lambda fig: self.draw_into(fig), name, self._folder())
        if p:
            self.window().statusBar().showMessage("Saved " + p, 10000)

    def save_warped(self):
        if self.rec is None:
            return
        img = self.ctx.img()
        if img is None:
            return QtWidgets.QMessageBox.information(self, "Save", "This retina has no picture.")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save reconstructed picture",
                                                        os.path.join(self._folder(), "reconstructed_picture.png"), "PNG (*.png)")
        if path:
            from retinamap import figures as FG
            FG.save_warped_image(path, self.ctx.rec(), img)
            self.window().statusBar().showMessage("Saved " + path, 10000)

    def save_pair(self):
        if self.rec is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save side by side",
                                                        os.path.join(self._folder(), "wholemount_and_reconstruction.png"),
                                                        "PNG (*.png)")
        if not path:
            return
        from matplotlib.figure import Figure
        fig = Figure(figsize=(16, 8))
        fig.patch.set_facecolor("white")
        left, right = fig.subfigures(1, 2, wspace=0.02)
        t = self.c.get("title") or ""
        self.draw_into(left, "flat", (t + " - wholemount") if t else None)
        self.draw_into(right, "polar", (t + " - reconstruction") if t else None)
        fig.savefig(path, dpi=200, facecolor="white")
        self.window().statusBar().showMessage("Saved " + path, 10000)

    def showEvent(self, e):
        super().showEvent(e)
        if self.project is not None:
            self.refresh()
