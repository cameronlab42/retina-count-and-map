"""Step 4: maps and statistics. One tab per analysis, each with all of its own controls, as in RetinaMap:
Heatmap (strain-corrected / on the sphere / wholemount, binocular zone), Visual field (with a second eye and
the binocular zone), Co-localisation (add the pairs as a new group), Tiling, and Spatial statistics
(Sam Budoff's L-hat approach, core/stats.py). Every setting is kept with the retina."""
from __future__ import annotations

import math
import os

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core import stats as ST
from .controls import Controls, scroll_panel
from .mapctx import ROI_COLOURS, save_figure
from .plot import Plot

LUTS = ["inferno", "viridis", "magma", "plasma", "cividis", "turbo", "hot", "YlOrRd", "YlGnBu", "Blues", "Greens",
        "Reds", "Purples", "Spectral", "RdYlBu", "coolwarm", "gray", "jet"]


class Tab(QtWidgets.QWidget):
    """Plot on the left, scrolling controls on the right."""
    prefix = ""

    def __init__(self, step):
        super().__init__()
        self.step = step
        self.ctx = step.ctx
        self.jobs = step.jobs
        self.plot = Plot()
        self.c = Controls(self.prefix)
        self.c.changed.connect(self._changed)
        self.build(self.c)
        self.c.end()
        self.c.lay.addStretch()
        split = QtWidgets.QSplitter()
        split.addWidget(self.plot)
        split.addWidget(scroll_panel(self.c, 410))
        split.setStretchFactor(0, 1)
        split.setSizes([880, 420])
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    @property
    def project(self):
        return self.ctx.project

    def build(self, c):
        pass

    def bind(self):
        self.c.bind(self.project.style if self.project else None)

    def _changed(self, name, recompute):
        self.step.changed.emit(name)
        self.update_view(recompute)

    def groups_changed(self):
        pass

    def update_view(self, recompute=False):
        pass

    def _folder(self):
        d = self.project.path("results")
        os.makedirs(d, exist_ok=True)
        return d

    def _need_rec(self):
        if self.project is None:
            self.plot.message("Open a retina first.")
            return None
        if self.ctx.recon is None:
            self.plot.message("Reconstruct the retina first (step 3).")
            return None
        rec = self.ctx.rec()
        if not rec.groups:
            self.plot.message("No cells yet: count them in step 2, or import a count.")
            return None
        return rec

    def _fill_combo(self, combo, names, prefer=None):
        cur = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        for n in names:
            combo.addItem(n, n)
        for want in (cur, prefer):
            if want in names:
                combo.setCurrentText(want)
                break
        combo.blockSignals(False)

    def say(self, msg, ms=10000):
        self.window().statusBar().showMessage(msg, ms)


# =========================================================================================== heatmap
class HeatTab(Tab):
    prefix = "heat."

    def build(self, c):
        self._dm = None
        self._dm_key = None
        self._token = None
        c.sec("1. Data")
        self.group = c.combo("group", "Cell group", [], "", compute=True)
        c.sec("2. Density estimate")
        c.radio("method", "strain", (("strain", "Strain-corrected (recommended)"), ("sphere", "Uncorrected (on the sphere)"),
                                     ("flat", "Wholemount (flat-mount, as imaged)")), compute=True)
        c.slider("bw", "Smoothing width (µm)", 50, 1000, 300, 10, compute=True)
        c.slider("rim", "Exclude outer rim (µm)", 0, 300, 75, 5, compute=True)
        c.slider("grid", "Map resolution (pixels)", 60, 300, 160, 10, compute=True)
        c.sec("3. Colour scale")
        c.radio("scale_mode", "auto", (("auto", "Auto (lowest to highest)"), ("pct", "Percentile"), ("manual", "Manual")))
        c.slider("pmin", "Low percentile", 0, 50, 0, 0.5)
        c.slider("pmax", "High percentile", 50, 100, 99, 0.5)
        c.entry("vmin", "Manual min (cells/mm²)", "")
        c.entry("vmax", "Manual max (cells/mm²)", "")
        c.button("Fill manual min/max from data", self.fill_range)
        c.check("logscale", "Logarithmic scale", False)
        c.sec("4. Colour table (LUT)")
        c.combo("lut", "LUT", LUTS, "inferno")
        c.check("rev", "Reverse", False)
        c.slider("nlev", "Colour steps", 4, 256, 100, 1)
        c.sec("5. Overlays")
        c.check("points", "Show cells", True)
        c.check("pt_by_density", "Colour cells by local density (same colour table)", False)
        c.check("heat_show", "Show the heatmap behind the cells", True)
        c.combo("pt_edge", "Dot outline (density dots)", ["white", "black", "grey", "none"], "white")
        c.slider("pt_size", "Cell size", 0.5, 8, 2.0, 0.5)
        c.slider("pt_alpha", "Cell opacity", 0.1, 1, 0.6, 0.05)
        c.combo("pt_col", "Cell colour (single colour)", ["white", "black", "cyan", "lime", "red", "magenta", "yellow",
                                                           "grey", "group colour"], "white")
        c.check("outline", "Outline", True)
        c.check("poles", "N / D / T / V labels", True)
        c.slider("label_size", "N / D / T / V label size", 6, 30, 11, 1)
        c.check("grid_on", "Gridlines (polar views)", False)
        c.combo("grid_step", "Grid spacing (°)", ["10", "15", "20", "30", "45"], "30")
        c.check("grid_labels", "Grid labels (30°, 60°...)", True)
        c.slider("grid_alpha", "Grid opacity", 0.05, 1, 0.3, 0.05)
        c.combo("grid_col", "Grid colour", ["grey", "white", "black", "cyan", "red", "yellow"], "grey")
        c.check("seams", "Tear seams", False)
        c.combo("seam_col", "Seam colour", ["red", "white", "black", "cyan", "yellow", "magenta"], "red")
        c.check("bino", "Binocular zone", False)
        c.combo("bino_col", "Binocular zone colour", ["cyan", "white", "lime", "teal", "magenta", "yellow", "blue",
                                                       "red", "black", "grey"], "cyan")
        c.slider("bino_alpha", "Binocular zone opacity (0 = outline only)", 0, 1, 0.3, 0.05)
        c.note("The binocular zone uses the eye's aim set on the Visual field tab (optic axis or optic disc); the "
               "other eye is assumed to be its mirror image unless a second eye is chosen there. Colour and opacity "
               "also apply to the Visual field plots.")
        c.slider("contours", "Contour lines (0 = off)", 0, 20, 0, 1)
        c.check("scalebar", "Scale bar", True)
        c.slider("sb_len", "Scale bar length (x)", 0.5, 2.0, 1.0, 0.1)
        c.slider("sb_lw", "Scale bar thickness", 1, 10, 3.0, 0.5)
        c.slider("sb_fs", "Scale bar text size", 5, 30, 10, 1)
        c.note("Wholemount view only:")
        c.check("underlay", "Show the flat-mount picture underneath", False)
        c.slider("heat_alpha", "Heatmap opacity over the picture", 0.1, 1, 0.75, 0.05)
        c.check("dorsal_up", "Rotate so dorsal is at the top", True, compute=True)
        c.check("rimline", "Edge of counted area", True)
        c.sec("6. Labels and background")
        c.entry("title", "Title", "Cell density")
        c.entry("cb_label", "Colour-bar label", "cells/mm²")
        c.check("colorbar", "Show colour bar", True)
        c.combo("bg", "Background", ["white", "black", "transparent"], "white")
        c.sec("7. Export")
        c.slider("w", "Width (inches)", 3, 20, 8, 0.1)
        c.slider("h", "Height (inches)", 3, 20, 6.7, 0.1)
        c.slider("dpi", "PNG dpi", 72, 1200, 300, 1)
        c.buttons([("Save PNG…", lambda: self.export("png")), ("PDF…", lambda: self.export("pdf")),
                   ("SVG…", lambda: self.export("svg"))])
        c.button("Save grid CSV…", self.export_grid)
        c.button("Save PNG + PDF into the retina's results folder", self.export_here)
        self.stats = c.label()

    def _enable(self):
        c = self.c
        m = c.get("scale_mode")
        for k in ("pmin", "pmax"):
            c.enable(k, m == "pct")
        for k in ("vmin", "vmax"):
            c.enable(k, m == "manual")
        d = bool(c.get("pt_by_density"))
        c.enable("pt_col", not d)
        c.enable("pt_edge", d)

    def groups_changed(self):
        self._fill_combo(self.group, self.ctx.names(), self.c.get("group"))
        if self.group.currentText():
            self.c.v["group"] = self.group.currentText()

    def opts(self):
        from retinamap import density as D
        c = self.c
        o = dict(D.DEFAULT_OPTS)
        pc = c.get("pt_col")
        if pc == "group colour":
            pc = self.ctx.colours().get(c.get("group"), "white")
        o.update(scale_mode=c.get("scale_mode"), pmin=c.num("pmin", 0), pmax=c.num("pmax", 99), vmin=c.num("vmin"),
                 vmax=c.num("vmax"), logscale=c.get("logscale"), lut=c.get("lut"), rev=c.get("rev"),
                 nlev=int(c.num("nlev", 100)), points=c.get("points"), pt_size=c.num("pt_size", 2),
                 pt_alpha=c.num("pt_alpha", 0.6), pt_col=pc, pt_by_density=c.get("pt_by_density"),
                 heat_show=c.get("heat_show"), pt_edge=c.get("pt_edge"), outline=c.get("outline"), poles=c.get("poles"),
                 grid=c.get("grid_on"), grid_step=c.num("grid_step", 30), grid_col=c.get("grid_col"),
                 seams=c.get("seams"), grid_labels=c.get("grid_labels"), seam_col=c.get("seam_col"),
                 contours=int(c.num("contours", 0)), title=c.get("title") or "", cb_label=c.get("cb_label") or "",
                 colorbar=c.get("colorbar"), bg=c.get("bg"), scalebar=c.get("scalebar"), rimline=c.get("rimline"),
                 grid_alpha=c.num("grid_alpha", 0.3), label_size=c.num("label_size", 11), sb_len=c.num("sb_len", 1),
                 sb_lw=c.num("sb_lw", 3), sb_fs=c.num("sb_fs", 10), heat_alpha=c.num("heat_alpha", 0.75),
                 bino_col=c.get("bino_col"), bino_alpha=c.num("bino_alpha", 0.3))
        return o

    def key(self):
        c = self.c
        return (c.get("group"), c.get("method"), int(c.num("bw", 300)), int(c.num("rim", 75)), int(c.num("grid", 160)),
                bool(c.get("dorsal_up")), self.ctx._rec_key)

    def dm(self, rec):
        """The density map for the current settings, or None while it is being worked out."""
        from retinamap import density as D
        k = self.key()
        if k == self._dm_key and self._dm is not None:
            return self._dm
        if self._token == k:
            return None
        names = [g["name"] for g in rec.groups]
        gi = names.index(k[0]) if k[0] in names else 0
        method, bw, rim, grid, dup = k[1], k[2], k[3], k[4], k[5]
        self._token = k

        def work(progress):
            if method == "strain":
                return D.strain_corrected_map(rec, gi, bw, grid, rim)
            if method == "sphere":
                return D.sphere_map(rec, gi, bw, grid, rim)
            fn, M, dorsal = D.flat_transform(rec, dup, bool(rec.LRflip), bool(rec.DVflip))
            d = D.flat_density_map(rec, gi, bw, grid, rim, rotate=fn)
            d["dorsal"] = dorsal
            d["rot"] = M if fn is not None else None
            return d

        def done(d):
            if self._token != k:
                return
            self._dm, self._dm_key, self._token = d, k, None
            self.update_view()
            self.step.vis.update_view()

        def failed(e):
            self._token = None
            self.plot.message("The density map failed:\n%s" % e)
        if not self.jobs.run(work, done, "Density map...", main=False, on_error=failed):
            self._token = None
        return None

    def draw_into(self, fig, rec, dm):
        from retinamap import density as D, figures as FG, visual as VIS
        o = self.opts()
        if dm["kind"] == "flat" and self.c.get("underlay"):
            o["underlay"] = FG.heat_underlay(self.ctx.img(), rec, dm)
        if o["bg"] == "transparent" and fig is self.plot.fig:
            o["bg"] = "white"
        if self.c.get("bino"):
            try:
                vis = self.step.vis
                ax_el, ax_az, _ = VIS.eye_axis(rec, vis.opts(), self.ctx.od(rec))
                other = vis.other_axis()
                if dm["kind"] == "polar":
                    o["bino_mask"] = VIS.polar_zone_fn(rec, ax_el, ax_az, other)
                else:
                    o["bino_mask"] = VIS.flat_zone_fn(rec, ax_el, ax_az, dm.get("rot"), other=other)
            except Exception as e:
                self.say("Binocular zone not drawn: %s" % e)
        D.draw_map(fig, dm, rec, o)

    def update_view(self, recompute=False):
        if not self.isVisible():
            return
        self._enable()
        rec = self._need_rec()
        if rec is None:
            return
        if not self.c.get("group"):
            self.groups_changed()
        dm = self.dm(rec)
        if dm is None:
            return self.plot.message("Working out the density map…")
        fig = self.plot.fig
        fig.clear()
        self.draw_into(fig, rec, dm)
        self.plot.draw()
        from retinamap import density as D
        s = D.density_stats(dm)
        self.stats.setText(s if isinstance(s, str) else "\n".join(map(str, s)))

    def fill_range(self):
        if self._dm is None:
            return
        zz = self._dm["z"][np.isfinite(self._dm["z"])]
        if zz.size:
            self.c.set("vmin", str(int(round(zz.min()))))
            self.c.set("vmax", str(int(round(zz.max()))))
            self.c.set("scale_mode", "manual")
            self.update_view()

    def _fig_size(self):
        return self.c.num("w", 8), self.c.num("h", 6.7), self.c.num("dpi", 300)

    def export(self, ext):
        rec = self.ctx.rec()
        if self._dm is None or rec is None:
            return
        w, h, dpi = self._fig_size()
        name = "density_heatmap_%s_%s.%s" % (self.c.get("method"), self.c.get("group"), ext)
        p = save_figure(self, lambda fig: self.draw_into(fig, rec, self._dm), name, self._folder(), w, h, dpi, self.c.get("bg"))
        if p:
            self.say("Saved " + p)

    def export_here(self):
        rec = self.ctx.rec()
        if self._dm is None or rec is None:
            return
        from matplotlib.figure import Figure
        w, h, dpi = self._fig_size()
        for ext in ("png", "pdf"):
            fig = Figure(figsize=(w, h))
            self.draw_into(fig, rec, self._dm)
            p = os.path.join(self._folder(), "density_heatmap_%s_%s.%s" % (self.c.get("method"), self.c.get("group"), ext))
            fig.savefig(p, dpi=dpi, transparent=self.c.get("bg") == "transparent")
        self.say("Saved the PNG and PDF in %s" % self._folder())

    def export_grid(self):
        if self._dm is None:
            return
        from retinamap import density as D
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save grid CSV", os.path.join(self._folder(), "density_grid.csv"),
                                                     "CSV (*.csv)")
        if p:
            D.grid_csv(self._dm, p)
            self.say("Saved " + p)


# =========================================================================================== visual field
class VisualTab(Tab):
    prefix = "vis."

    def build(self, c):
        from retinamap import visual as VIS
        self._e2 = None
        self._dm2_val = self._dm2_key = self._tok2 = None
        c.note("The retina projected into visual space, as in Sterratt et al. 2013, Fig. 6.")
        c.sec("1. View")
        c.radio("projection", "ortho", (("ortho", "Front view (orthographic, Fig. 6C/D)"),
                                        ("sinus", "Whole visual field (sinusoidal, Fig. 6E)")))
        c.slider("centre_el", "Front view: centre elevation (°)", -90, 90, 0, 1)
        c.sec("2. Aim the eye by")
        c.radio("aim", "axis", (("axis", "Optic axis (Fig. 6C and E)"), ("od", "Optic disc (Fig. 6D)")))
        c.slider("axis_az", "Optic axis azimuth (°)", 0, 180, VIS.AXIS_DEFAULT[0], 0.5)
        c.slider("axis_el", "Optic axis elevation (°)", -90, 90, VIS.AXIS_DEFAULT[1], 0.5)
        c.slider("od_az", "Optic disc azimuth (°)", 0, 180, VIS.OD_DEFAULT[0], 0.5)
        c.slider("od_el", "Optic disc elevation (°)", -90, 90, VIS.OD_DEFAULT[1], 0.5)
        c.note("Azimuths are positive numbers; the sign is set by the eye (left eye in the left visual field). The "
               "optic disc is marked in step 1.")
        c.sec("3. Second eye (optional)")
        c.check("e2_on", "Add the other eye of the same animal", False)
        c.radio("e2_src", "folder", (("folder", "Its own retina folder (reconstructed)"), ("mirror", "This eye mirrored (for testing)")))
        c.button("Choose the other eye's retina folder…", self.choose_e2)
        self.e2_lbl = c.note("No folder chosen")
        self.e2_group = c.combo("e2_group", "Its cell group", [], "")
        c.combo("eye2_col", "Its dot colour", ["lime", "cyan", "white", "black", "orange", "magenta", "yellow", "red", "blue"],
                VIS.VIS_DEFAULTS["eye2_col"])
        c.combo("overlap", "Heatmap where both see", ["mean", "sum", ("first", "first eye on top")], "mean")
        c.note("Both eyes are aimed with the settings above (each in its own side of the head), share one colour "
               "scale, and the binocular zone uses the real second eye.")
        c.sec("4. Cells")
        self.group = c.combo("group", "Cell group", [], "")
        c.combo("show", "Show", [("both", "Dots and heatmap"), ("dots", "Dots only"), ("heat", "Heatmap only")], "both")
        c.combo("pt_col", "Dot colour", ["group colour", "white", "black", "cyan", "lime", "red", "magenta", "yellow"],
                "group colour")
        c.slider("pt_size", "Dot size", 0.5, 10, 2.5, 0.5)
        c.slider("pt_alpha", "Dot opacity", 0.05, 1, 0.85, 0.05)
        c.note("The heatmap uses the Heatmap tab's method (strain-corrected or uncorrected), smoothing, rim exclusion "
               "and colour settings. Densities are per mm² of retina.")
        c.sec("5. Overlays")
        c.check("grid", "Grid", True)
        c.combo("grid_step", "Grid spacing (°)", ["10", "15", "20", "30", "45"], "15")
        c.check("grid_labels", "Grid labels (30°, 60°...)", True)
        c.check("rim", "Edge of the eye's field (retinal rim)", True)
        c.check("tears", "Tears", True)
        c.check("labels", "N / D / T / V labels", True)
        c.check("pole", "Optic axis (*)", True)
        c.check("od_marker", "Optic disc", True)
        c.check("binocular", "Binocular zone (colour and opacity: Heatmap tab)", False)
        c.note("Binocular zone: where this eye's field overlaps the other eye's. With one eye, the other is assumed "
               "to be its mirror image (same optic-axis elevation, opposite azimuth).")
        c.check("side_labels", "Left / right field labels", True)
        c.check("left_on_left", "Left visual field on the left (as seen by the animal)", False)
        c.check("colorbar", "Colour bar", True)
        c.combo("bg", "Background", ["white", "black", "transparent"], "white")
        c.entry("title", "Title", "")
        c.sec("6. Export")
        c.slider("w", "Width (inches)", 3, 20, 9, 0.1)
        c.slider("h", "Height (inches)", 3, 20, 6.5, 0.1)
        c.slider("dpi", "PNG dpi", 72, 1200, 300, 1)
        c.buttons([("Save PNG…", lambda: self.export("png")), ("PDF…", lambda: self.export("pdf")),
                   ("SVG…", lambda: self.export("svg"))])
        c.button("Save cell coordinates (CSV)…", self.export_csv)
        self.info = c.label()

    def groups_changed(self):
        heat = self.step.heat.c.get("group")
        self._fill_combo(self.group, self.ctx.names(), self.c.get("group") or heat)
        if self.group.currentText():
            self.c.v["group"] = self.group.currentText()

    def opts(self):
        from retinamap import visual as VIS
        c, h = self.c, self.step.heat.c
        pc = c.get("pt_col")
        o = dict(VIS.VIS_DEFAULTS)
        o.update(projection=c.get("projection"), aim=c.get("aim"), centre_el=c.num("centre_el", 0),
                 axis_az=c.num("axis_az", VIS.AXIS_DEFAULT[0]), axis_el=c.num("axis_el", VIS.AXIS_DEFAULT[1]),
                 od_az=c.num("od_az", VIS.OD_DEFAULT[0]), od_el=c.num("od_el", VIS.OD_DEFAULT[1]), show=c.get("show"),
                 pt_col=None if pc == "group colour" else pc, pt_size=c.num("pt_size", 2.5),
                 pt_alpha=min(max(c.num("pt_alpha", 0.85), 0), 1), grid=c.get("grid"), grid_step=c.num("grid_step", 15),
                 grid_labels=c.get("grid_labels"), rim=c.get("rim"), tears=c.get("tears"), labels=c.get("labels"),
                 pole=c.get("pole"), od_marker=c.get("od_marker"), side_labels=c.get("side_labels"),
                 left_on_left=c.get("left_on_left"), binocular=c.get("binocular"), bino_col=h.get("bino_col"),
                 bino_alpha=h.num("bino_alpha", 0.3), colorbar=c.get("colorbar"), bg=c.get("bg"),
                 title=c.get("title") or "", eye2_col=c.get("eye2_col"),
                 dens_note="%s, %g µm smoothing" % ("uncorrected" if h.get("method") == "sphere" else "strain-corrected",
                                                    h.num("bw", 300)),
                 overlap=c.get("overlap"))
        return o

    # ---- second eye
    def choose_e2(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "The other eye's retina folder (reconstructed)",
                                                       os.path.dirname(self.project.folder) if self.project else "")
        if not d:
            return
        from ..core.project import RetinaProject
        from ..core import recon as RC
        try:
            p2 = RetinaProject.load(d)
            r2 = RC.Reconstructed.load(d)
        except Exception as e:
            return QtWidgets.QMessageBox.warning(self, "Second eye", "Could not read that retina folder:\n%s" % e)
        if r2 is None:
            return QtWidgets.QMessageBox.information(self, "Second eye", "That retina has no reconstruction yet. Open it, "
                                                     "reconstruct it, then choose it here.")
        from .plot import count_colours
        rec2 = r2.oriented(p2, colours=count_colours(p2))
        rf = p2.profile.rim_full_deg
        rec2.phi0_full = math.radians(float(rf) - 90) if rf else None
        from retinamap import visual as VIS
        od2 = None
        if getattr(rec2, "od_flat", None) is not None:
            try:
                od2 = VIS.od_retina(rec2, np.array([rec2.od_flat]))
            except Exception:
                od2 = None
        self._e2 = dict(folder=d, rec=rec2, od=od2)
        self._dm2_val = self._dm2_key = self._tok2 = None
        self._fill_combo(self.e2_group, [g["name"] for g in rec2.groups], self.c.get("group"))
        self.c.set("e2_group", self.e2_group.currentText())
        self.c.set("e2_src", "folder")
        self.c.set("e2_on", True)
        self.e2_lbl.setText("%s eye: %s" % (rec2.side, d))
        rec = self.ctx.rec()
        if rec is not None and rec2.side == rec.side:
            QtWidgets.QMessageBox.warning(self, "Second eye", "Both retinas are set as %s eyes. If this is the other eye, "
                                          "set its eye in step 1 of that retina." % rec2.side)
        self.update_view()

    def e2_active(self):
        from retinamap import visual as VIS
        rec = self.ctx.rec()
        c = self.c
        if rec is None or not c.get("e2_on"):
            return None
        names = [g["name"] for g in rec.groups]
        gi = names.index(c.get("group")) if c.get("group") in names else 0
        if c.get("e2_src") == "mirror":
            return dict(rec=VIS.mirror_eye(rec), gi=gi, od=VIS.mirror_od(self.ctx.od(rec)), label="mirror image of this eye",
                        mirror=True)
        if self._e2 is None:
            return None
        r2 = self._e2["rec"]
        n2 = [g["name"] for g in r2.groups]
        n = c.get("e2_group")
        return dict(rec=r2, gi=n2.index(n) if n in n2 else 0, od=self._e2["od"],
                    label=os.path.basename(self._e2["folder"].rstrip("/\\")), mirror=False)

    def other_axis(self):
        from retinamap import visual as VIS
        e2 = self.e2_active()
        if e2 is None:
            return None
        try:
            e, a, _ = VIS.eye_axis(e2["rec"], self.opts(), e2["od"])
            return e, a
        except Exception:
            return None

    def _dm2(self, e2, dm1):
        from retinamap import density as D, visual as VIS
        if e2["mirror"]:
            return VIS.mirror_dm(dm1)
        rec2 = e2["rec"]
        if not rec2.groups or not len(rec2.groups[e2["gi"]]["phi"]):
            return False
        h = self.step.heat.c
        method = "sphere" if h.get("method") == "sphere" else "strain"
        bw, rim, grid = int(h.num("bw", 300)), int(h.num("rim", 75)), int(h.num("grid", 160))
        key = (e2["gi"], method, bw, rim, grid, id(rec2))
        if self._dm2_key == key:
            return self._dm2_val
        if self._tok2 == key:
            return None
        self._tok2 = key
        gi = e2["gi"]

        def work(progress):
            return D.strain_corrected_map(rec2, gi, bw, grid, rim) if method == "strain" else D.sphere_map(rec2, gi, bw, grid, rim)

        def done(d):
            self._dm2_val, self._dm2_key, self._tok2 = d, key, None
            self.update_view()
        self.jobs.run(work, done, "Density (second eye)...", main=False)
        return None

    def _vis_dm(self, rec):
        """The polar density map (Heatmap tab's settings; wholemount falls back to strain-corrected)."""
        heat = self.step.heat
        if heat.c.get("method") in ("strain", "sphere") and heat.c.get("group") == self.c.get("group"):
            return heat.dm(rec)
        from retinamap import density as D
        h = heat.c
        method = "sphere" if h.get("method") == "sphere" else "strain"
        names = [g["name"] for g in rec.groups]
        gi = names.index(self.c.get("group")) if self.c.get("group") in names else 0
        bw, rim, grid = int(h.num("bw", 300)), int(h.num("rim", 75)), int(h.num("grid", 160))
        key = (gi, method, bw, rim, grid, self.ctx._rec_key)
        if getattr(self, "_vdm_key", None) == key:
            return self._vdm
        if getattr(self, "_vtok", None) == key:
            return None
        self._vtok = key

        def work(progress):
            return D.strain_corrected_map(rec, gi, bw, grid, rim) if method == "strain" else D.sphere_map(rec, gi, bw, grid, rim)

        def done(d):
            self._vdm, self._vdm_key, self._vtok = d, key, None
            self.update_view()
        self.jobs.run(work, done, "Density (visual field)...", main=False)
        return None

    def draw_into(self, fig, rec, dm, dm2=None, e2=None):
        from retinamap import visual as VIS
        o = self.opts()
        if o["bg"] == "transparent" and fig is self.plot.fig:
            o["bg"] = "white"
        names = [g["name"] for g in rec.groups]
        gi = names.index(self.c.get("group")) if self.c.get("group") in names else 0
        eye2 = dict(e2, dm=dm2 if (o["show"] != "dots" and dm2 is not False) else None) if e2 is not None else None
        VIS.draw_visual(fig, rec, o, gi, dm if o["show"] != "dots" else None, self.step.heat.opts(), od=self.ctx.od(rec),
                        eye2=eye2)

    def _ready(self):
        rec = self._need_rec()
        if rec is None:
            return None
        if not self.c.get("group"):
            self.groups_changed()
        o = self.opts()
        dm = dm2 = None
        if o["show"] != "dots":
            dm = self._vis_dm(rec)
            if dm is None:
                self.plot.message("Working out the density map…")
                return None
        e2 = self.e2_active()
        if e2 is not None and o["show"] != "dots":
            dm2 = self._dm2(e2, dm)
            if dm2 is None:
                self.plot.message("Working out the second eye's density map…")
                return None
        return rec, dm, dm2, e2

    def update_view(self, recompute=False):
        if not self.isVisible():
            return
        if self.c.get("e2_src") == "mirror" and not self.c.get("e2_on") and False:
            pass
        r = self._ready()
        if r is None:
            return
        fig = self.plot.fig
        fig.clear()
        try:
            self.draw_into(fig, *r)
        except Exception as e:
            return self.plot.message("Could not draw the visual field:\n%s" % e)
        self.plot.draw()

    def export(self, ext):
        r = self._ready()
        if r is None:
            return
        p = save_figure(self, lambda fig: self.draw_into(fig, *r), "visual_field_%s.%s" % (self.c.get("group"), ext),
                        self._folder(), self.c.num("w", 9), self.c.num("h", 6.5), self.c.num("dpi", 300), self.c.get("bg"))
        if p:
            self.say("Saved " + p)

    def export_csv(self):
        rec = self.ctx.rec()
        if rec is None:
            return
        from retinamap import visual as VIS
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save cell coordinates",
                                                     os.path.join(self._folder(), "cells_visual_field.csv"), "CSV (*.csv)")
        if p:
            note = VIS.write_cells_csv(p, rec, self.opts(), self.ctx.od(rec), eye2=self.e2_active())
            self.say("Saved %s (%s)" % (p, note))


# =========================================================================================== co-localisation
class ColocTab(Tab):
    prefix = "col."

    def build(self, c):
        self._res = None
        c.note("Pairs the cells of two counts that sit on the same cell (closest pairs first, each cell used once). "
               "Uses cells inside the outline of the reconstruction.")
        c.sec("Markers")
        self.a = c.combo("a", "Marker A", [], "")
        self.b = c.combo("b", "Marker B", [], "")
        c.slider("tol", "Tolerance (µm)", 0.5, 30, 5, 0.5)
        c.slider("n", "Chance repeats", 0, 1000, 200, 10)
        c.entry("title", "Title", "")
        c.check("shift", "Correct a constant shift between A and B (only if they were drawn on different pictures)", False)
        c.button("Find co-localised cells", self.run, primary=True)
        self.summary = c.label()
        c.sec("Add as a cell group")
        c.buttons([("A+ B+", lambda: self.add("pair")), ("A+ B-", lambda: self.add("A")), ("B+ A-", lambda: self.add("B"))])
        c.note("The new group is saved with the retina as a count of its own: it appears in every step (Reconstruct, "
               "Heatmap, Visual field, Tiling, Statistics, Export). Remove it with ✕ in step 3.")
        c.sec("Save")
        c.button("Save cell list (CSV)…", self.save_csv)
        c.button("Save ROI.zip of the pairs (for ImageJ)…", self.save_roi)
        c.button("Save figure…", self.save_fig)
        c.note("Tolerance: under half the smallest soma diameter keeps touching neighbours apart (5 µm for 8-20 µm "
               "somata). Check the histogram: true doubles form a peak near 0, chance pairs follow the red line.")

    def groups_changed(self):
        names = self.ctx.names()
        self._fill_combo(self.a, names, self.c.get("a"))
        self._fill_combo(self.b, names, self.c.get("b") or (names[1] if len(names) > 1 else None))
        self.c.v["a"], self.c.v["b"] = self.a.currentText(), self.b.currentText()

    def run(self):
        rec = self._need_rec()
        if rec is None:
            return
        from retinamap import colocalise as CL
        names = [g["name"] for g in rec.groups]
        a, b = self.c.get("a"), self.c.get("b")
        if a not in names or b not in names or a == b:
            return QtWidgets.QMessageBox.information(self, "Co-localisation", "Choose two different counts.")
        ga, gb = rec.groups[names.index(a)], rec.groups[names.index(b)]
        tol, n, shift = self.c.num("tol", 5), int(self.c.num("n", 200)), bool(self.c.get("shift"))

        def work(progress):
            return CL.colocalise(rec, ga, gb, tol_um=tol, correct_shift=shift, n_chance=n)

        def done(r):
            self._res = r
            self.summary.setText("\n".join(CL.summary_lines(r)))
            self.update_view()
            self.say("%s + %s: %d co-localised cells" % (a, b, r["n_pair"]))
        self.plot.message("Pairing %s with %s…" % (a, b))
        self.jobs.run(work, done, "Co-localisation...")

    def draw_into(self, fig):
        from retinamap import colocalise as CL
        rec = self.ctx.rec()
        r = self._res
        cols = self.ctx.colours()
        CL.draw(fig, r, rec, title=self.c.get("title") or None,
                colours=(cols.get(r["nameA"], "#1f77b4"), cols.get(r["nameB"], "#d62728"), "#00c853"))

    def update_view(self, recompute=False):
        if not self.isVisible():
            return
        if self._res is None:
            if self._need_rec() is not None:
                self.plot.message("Choose two counts and click\n'Find co-localised cells'.")
            return
        self.draw_into(self.plot.fig)
        self.plot.draw()

    def add(self, kind):
        r = self._res
        if r is None:
            return QtWidgets.QMessageBox.information(self, "Co-localisation", "Find co-localised cells first.")
        A, B = r["nameA"], r["nameB"]
        if kind == "pair":
            name, src, idx = "%s+ %s+" % (A, B), A, r["idxA"][r["ia"]]
        elif kind == "A":
            keep = np.ones(r["nA"], bool)
            keep[r["ia"]] = False
            name, src, idx = "%s+ %s-" % (A, B), A, r["idxA"][keep]
        else:
            keep = np.ones(r["nB"], bool)
            keep[r["ib"]] = False
            name, src, idx = "%s+ %s-" % (B, A), B, r["idxB"][keep]
        rows = self.ctx.rows_of(src)[np.asarray(idx, int)]
        used = {v.lower() for v in self.ctx.colours().values()}
        col = next((x for x in ("lime", "cyan", "magenta", "orange", "yellow", "purple", "brown", "red", "blue", "green")
                    if x not in used), "lime")
        self.ctx.add_group(name, "coloc", rows, col)
        self.say("Added the group %s (%d cells). It is saved with the retina; remove it with ✕ in step 3." % (name, len(rows)), 15000)

    def save_csv(self):
        r = self._res
        if r is None:
            return
        from retinamap import colocalise as CL
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save cell list", os.path.join(
            self._folder(), "colocalisation_%s_%s.csv" % (r["nameA"], r["nameB"])), "CSV (*.csv)")
        if p:
            CL.write_csv(r, p, self.ctx.rec().offset)
            self.say("Saved " + p)

    def save_roi(self):
        r = self._res
        if r is None or not r["n_pair"]:
            return
        from retinamap import colocalise as CL
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save ROI.zip", os.path.join(
            self._folder(), "colocalised_%s_%s_ROIs.zip" % (r["nameA"], r["nameB"])), "ImageJ ROI zip (*.zip)")
        if p:
            n = CL.write_roi_zip(r, p, self.ctx.rec().offset)
            self.say("Saved %d ROIs to %s" % (n, p))

    def save_fig(self):
        if self._res is None:
            return
        p = save_figure(self, self.draw_into, "colocalisation_%s_%s.png" % (self._res["nameA"], self._res["nameB"]),
                        self._folder(), 10, 8, 300)
        if p:
            self.say("Saved " + p)


# =========================================================================================== tiling
class TilingTab(Tab):
    prefix = "tile."

    def build(self, c):
        self._res = None
        c.note("Is a cell type a regular mosaic, and do its dendrites tile the retina? Voronoi domains, NNRI / VDRI "
               "against random patterns, density recovery profile and coverage.")
        c.sec("Cell groups (analysed separately)")
        self.gbox = QtWidgets.QWidget()
        self.glay = QtWidgets.QGridLayout(self.gbox)
        self.glay.setContentsMargins(0, 0, 0, 0)
        c.add(self.gbox)
        self.gchecks = {}
        c.check("together", "Also analyse the ticked groups together", False)
        c.sec("Settings")
        c.radio("view", "sphere", (("sphere", "Reconstructed retina (true areas on the eye)"), ("flat", "Wholemount (as imaged)")))
        c.slider("field", "Dendritic field diameter (µm)", 20, 1500, 300, 10)
        c.slider("n", "Random patterns", 0, 999, 99, 1)
        c.entry("title", "Title", "")
        c.button("Analyse tiling", self.run, primary=True)
        c.radio("show", "voronoi", (("voronoi", "Show Voronoi domains"), ("coverage", "Show coverage"), ("stats", "Show statistics")))
        c.buttons([("Save figure…", self.save_fig), ("Save all results…", self.save_all)])
        c.note("Random patterns give NNRI and VDRI of about 1.9; regular mosaics 3 or more. Coverage about 1 = "
               "dendrites tile without overlap. Grey domains (cut by the margin or a tear) are left out.")
        self.summary = c.label()

    def groups_changed(self):
        names = self.ctx.names()
        st = self.project.style if self.project else None
        ticked = set((st.get("tile.groups") if st else None) or names[:1])
        for w in self.gchecks.values():
            w.hide()
            w.deleteLater()
        self.gchecks = {}
        rec = self.ctx.rec() if self.ctx.recon is not None else None
        for i, n in enumerate(names):
            nin = ""
            if rec is not None:
                g = [x for x in rec.groups if x["name"] == n]
                if g:
                    nin = "  (n=%d)" % int(np.isfinite(np.asarray(g[0]["phi"], float)).sum())
            cb = QtWidgets.QCheckBox(n + nin)
            cb.setChecked(n in ticked)
            cb.toggled.connect(self._ticked)
            cb.setToolTip(n + nin)
            self.glay.addWidget(cb, i, 0)
            self.gchecks[n] = cb

    def _ticked(self, *_):
        if self.project:
            self.project.style.set("tile.groups", [n for n, cb in self.gchecks.items() if cb.isChecked()], "retina")

    def run(self):
        rec = self._need_rec()
        if rec is None:
            return
        from retinamap import tiling as TL
        names = [g["name"] for g in rec.groups]
        chosen = [n for n, cb in self.gchecks.items() if cb.isChecked() and n in names]
        if not chosen:
            return QtWidgets.QMessageBox.information(self, "Tiling", "Tick at least one cell group.")
        if len(chosen) > 4:
            return QtWidgets.QMessageBox.information(self, "Tiling", "Tick at most four groups.")
        groups = [rec.groups[names.index(n)] for n in chosen]
        view, field, n, both = self.c.get("view"), self.c.num("field", 300), int(self.c.num("n", 99)), bool(self.c.get("together"))

        def work(progress):
            return TL.analyse(rec, groups, view=view, field_um=field, n_random=n, progress=lambda m: progress(m, 0.5),
                              combined=both)

        def done(res):
            self._res = res
            self.summary.setText("\n".join(TL.summary_lines(res)))
            self.update_view()
        self.plot.message("Analysing…")
        self.jobs.run(work, done, "Tiling...")

    def draw_into(self, fig):
        from retinamap import tiling as TL
        TL.DRAWERS[self.c.get("show")](fig, self._res, title=self.c.get("title") or None)

    def update_view(self, recompute=False):
        if not self.isVisible():
            return
        if self._res is None:
            if self._need_rec() is not None:
                self.plot.message("Tick one or more cell groups\nand click 'Analyse tiling'.")
            return
        self.draw_into(self.plot.fig)
        self.plot.draw()

    def save_fig(self):
        if self._res is None:
            return
        p = save_figure(self, self.draw_into, "tiling_%s_%s.png" % (self.c.get("show"), self._res["view"]),
                        self._folder(), 12, 8, 300)
        if p:
            self.say("Saved " + p)

    def save_all(self):
        if self._res is None:
            return
        from retinamap import tiling as TL
        d = os.path.join(self._folder(), "Tiling")
        out = TL.save_all(self._res, d, title=self.c.get("title") or None)
        self.say("Saved %d files to %s" % (len(out), d))


# =========================================================================================== spatial statistics
class StatsTab(Tab):
    prefix = "stats."

    def build(self, c):
        self._res = None
        self._stop = False
        c.note("Is the pattern clustered, regular or random, and is any departure just a density gradient? "
               "Besag's L(r) − r on the flat-mount against random patterns in the same outline (after Sam "
               "Budoff's spatstat analysis). Works without a reconstruction.")
        c.sec("Cells")
        self.group = c.combo("group", "Cell group", [], "")
        c.sec("Settings")
        c.slider("margin", "Edge margin (µm)", 0, 500, 0, 5)
        c.note("Leaves out cells this close to the outline and shrinks the window to match. It can change the "
               "answer, so the result always states it.")
        c.slider("n_sim", "Random patterns", 19, 999, 999, 1)
        c.note("999 as in Sam's analysis (about 2 minutes for 28 000 cells); 99 for a quick look.")
        c.slider("bw", "Smoothing for the gradient (µm)", 50, 1000, 300, 10)
        c.note("Kernel width of the smooth density used by the inhomogeneous L. Keep it well below the distance over "
               "which the density changes (300 µm suits most retinas).")
        c.slider("rmax", "Largest distance (µm, 0 = automatic)", 0, 1000, 0, 5)
        c.check("inhom", "Also test with the density gradient allowed for (inhomogeneous L)", True)
        c.entry("title", "Title", "")
        row = c.buttons([("Run", self.run), ("Stop", self.stop)])
        from .style import primary
        primary(row[0])
        c.sec("Result")
        self.result = c.label()
        c.sec("Save")
        c.buttons([("Figure…", self.save_fig), ("Table (CSV)…", self.save_csv)])

    def groups_changed(self):
        self._fill_combo(self.group, self.ctx.names(), self.c.get("group"))
        if self.group.currentText():
            self.c.v["group"] = self.group.currentText()

    def stop(self):
        self._stop = True

    def run(self):
        p = self.project
        if p is None:
            return
        name = self.c.get("group") or self.group.currentText()
        P = p.cells.xy(p.cells.select(name))
        geo = p.geometry
        c = self.c
        margin, nsim, bw = c.num("margin", 0), int(c.num("n_sim", 999)), c.num("bw", 300)
        rmax = c.num("rmax", 0) or None
        inhom = bool(c.get("inhom"))
        self._stop = False

        def work(progress):
            return ST.analyse(geo.outline, P, margin=margin, nsim=nsim, bw=bw, rmax=rmax, od=geo.od, dorsal=geo.dorsal,
                              inhom=inhom, progress=progress, should_stop=lambda: self._stop)

        def done(res):
            res["name"] = name
            self._res = res
            self.result.setText("\n".join(res["verdict"]) + "\n\nL(r) − r above the band = clustered at that distance; "
                                "below = regularly spaced. Border-corrected L, %d random patterns, global envelope and "
                                "MAD / DCLF tests (Baddeley et al. 2015; Myllymäki et al. 2017)." % res["nsim"])
            self.update_view()

        def failed(e):
            self.plot.message("Stopped." if "Stopped" in str(e) else "Failed:\n%s" % e)
        self.plot.message("Simulating random patterns…  (Stop to cancel)")
        self.jobs.run(work, done, "Spatial statistics...", on_error=failed)

    def draw_into(self, fig):
        t = self.c.get("title") or "%s: %s" % (self.project.profile.name or "", self._res.get("name", ""))
        ST.draw(fig, self._res, title=t)

    def update_view(self, recompute=False):
        if not self.isVisible():
            return
        if self.project is None:
            return self.plot.message("Open a retina first.")
        if not self.ctx.names():
            return self.plot.message("No cells yet: count them in step 2, or import a count.")
        if self._res is None:
            return self.plot.message("Choose the cells and click Run.")
        self.draw_into(self.plot.fig)
        self.plot.draw()

    def save_fig(self):
        if self._res is None:
            return
        p = save_figure(self, self.draw_into, "spatial_statistics_%s.png" % self._res.get("name", ""), self._folder(), 11, 5, 300)
        if p:
            self.say("Saved " + p)

    def save_csv(self):
        if self._res is None:
            return
        import csv
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save table", os.path.join(
            self._folder(), "spatial_statistics_%s.csv" % self._res.get("name", "")), "CSV (*.csv)")
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8") as fh:
            fh.write("# " + " ".join(self._res["verdict"]) + "\n")
            csv.writer(fh).writerows(ST.table_rows(self._res))
        self.say("Saved " + p)


# =========================================================================================== the step
class ExploreStep(QtWidgets.QWidget):
    changed = QtCore.Signal(str)            # a setting changed (to save)

    def __init__(self, jobs, ctx):
        super().__init__()
        self.jobs = jobs
        self.ctx = ctx
        self.tabs = QtWidgets.QTabWidget()
        self.heat = HeatTab(self)
        self.vis = VisualTab(self)
        self.col = ColocTab(self)
        self.tile = TilingTab(self)
        self.stat = StatsTab(self)
        self.all = [self.heat, self.vis, self.col, self.tile, self.stat]
        for t, lab in zip(self.all, ("Heatmap", "Visual field", "Co-localisation", "Tiling", "Spatial statistics")):
            self.tabs.addTab(t, lab)
        self.tabs.currentChanged.connect(lambda i: self.all[i].update_view())
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 0, 0)
        lay.addWidget(self.tabs)
        ctx.cellsChanged.connect(lambda *_: self.groups_changed())
        ctx.reconChanged.connect(self.recon_changed)

    def set_project(self, p):
        for t in self.all:
            t.bind()
        self.recon_changed()

    def recon_changed(self):
        for t in (self.heat, self.vis):
            t._dm_key = None
        self.vis._vdm_key = None
        self.col._res = None
        self.tile._res = None
        self.groups_changed()

    def groups_changed(self):
        if self.ctx.project is None:
            return
        for t in self.all:
            t.groups_changed()
        cur = self.tabs.currentWidget()
        if cur is not None and self.isVisible():
            cur.update_view()

    def cells_changed(self):
        self.groups_changed()

    def showEvent(self, e):
        super().showEvent(e)
        if self.ctx.project is not None:
            self.groups_changed()
