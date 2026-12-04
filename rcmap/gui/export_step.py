"""Step 5: one page of tick boxes and one button. Writes into the retina's results/ folder with predictable names,
<retina>_<count>_<what>.<ext>: the summary table, the cell table with positions on the eye, a Summary PDF
(picture, cells, reconstruction and heatmaps on one page, then one page each), the figures as set up in steps 3
and 4, ImageJ ROI sets and a Retistruct / RetinaMap folder."""
from __future__ import annotations

import datetime
import math
import os
import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import summary as S
from .controls import Controls, scroll_panel


def _safe(s):
    return re.sub(r"[^A-Za-z0-9+\-_.]+", "_", str(s)).strip("_") or "x"


class ExportStep(QtWidgets.QWidget):
    def __init__(self, jobs, ctx, recon, explore, save_project):
        super().__init__()
        self.jobs, self.ctx, self.recon, self.explore = jobs, ctx, recon, explore
        self.save_project = save_project
        self._running = False

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        self.head = QtWidgets.QLabel("<h3>Export</h3>")
        self.head.setWordWrap(True)
        ll.addWidget(self.head)
        ll.addWidget(self.log, 1)
        b = QtWidgets.QPushButton("Open the results folder")
        b.clicked.connect(self.open_folder)
        ll.addWidget(b)

        c = self.c = Controls("export.")
        c.sec("Tables")
        c.check("summary", "Summary table: cells, density on the flat-mount and on the eye, quadrants, eccentricity "
                "bands (summary.csv)", True)
        c.check("cells", "Cell table with each cell's position on the eye (cells.csv)", True)
        c.check("rois", "ImageJ ROI set per count (circles of each cell's size, for Fiji)", True)
        c.sec("Report")
        c.check("pdf", "Summary PDF: picture, cells, wholemount and circle with gridlines, both heatmaps", True)
        self.pdf_count = c.combo("pdf_count", "Heatmaps of", [], "")
        c.sec("Figures (as set up in steps 3 and 4)")
        c.check("recon_polar", "Reconstruction, polar plot (step 3 settings)", True)
        c.check("recon_flat", "Flat-mount with Retistruct gridlines (step 3 settings)", True)
        c.check("heat", "Heatmap (Heatmap tab settings)", True)
        c.check("heat_all", "Heatmap of every count (otherwise the count chosen on the Heatmap tab)", False)
        c.check("vis", "Visual field (Visual field tab settings)", False)
        c.check("warped", "Reconstructed picture (PNG, transparent outside the retina)", False)
        c.sec("Formats for figures")
        c.check("png", "PNG", True)
        c.check("fpdf", "PDF", False)
        c.check("svg", "SVG", False)
        c.slider("dpi", "PNG resolution (dpi)", 100, 600, 300, 50)
        c.sec("Other")
        c.check("retistruct", "Retistruct / RetinaMap folder (to open in RetinaMap 1.27 or R Retistruct)", False)
        self.btn = c.button("Export", self.run, primary=True)
        self.where = c.note("")
        c.end()
        c.lay.addStretch()

        split = QtWidgets.QSplitter()
        split.addWidget(left)
        split.addWidget(scroll_panel(c, 410))
        split.setStretchFactor(0, 1)
        split.setSizes([880, 420])
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    @property
    def project(self):
        return self.ctx.project

    def set_project(self, p):
        self.c.bind(p.style if p else None)
        self.refresh()

    def refresh(self):
        p = self.project
        names = p.cells.counts() if p else []
        cur = self.c.get("pdf_count")
        self.pdf_count.blockSignals(True)
        self.pdf_count.clear()
        for n in names:
            self.pdf_count.addItem(n, n)
        k = self.pdf_count.findData(cur)
        self.pdf_count.setCurrentIndex(k if k >= 0 else (0 if names else -1))
        self.pdf_count.blockSignals(False)
        if names and self.pdf_count.currentData() != cur:
            self.c.set("pdf_count", self.pdf_count.currentData())
        if p is None:
            self.head.setText("<h3>Export</h3><p>Open a retina first.</p>")
            return
        rec = self.ctx.recon
        stale = rec.stale(p) if rec is not None else ""
        self.head.setText("<h3>Export: %s</h3><p style='color:#5f6b73'>Files go into %s, named &lt;retina&gt;_"
                          "&lt;count&gt;_&lt;what&gt;. %s</p>" % (
                              p.profile.name or os.path.basename(p.folder), p.path("results"),
                              "" if rec is not None and not stale else
                              ("<b style='color:#b35900'>Not reconstructed: only the flat-mount numbers, cells, ROIs "
                               "and the Retistruct folder can be written.</b>" if rec is None else
                               "<b style='color:#b35900'>The reconstruction is out of date (step 3).</b>")))

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def open_folder(self):
        p = self.project
        if p is not None:
            d = p.path("results")
            os.makedirs(d, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def say(self, msg):
        self.log.appendPlainText(msg)
        QtWidgets.QApplication.processEvents()

    # ------------------------------------------------------------------ the export
    def _formats(self):
        c = self.c
        return [e for e, k in (("png", "png"), ("pdf", "fpdf"), ("svg", "svg")) if c.get(k)] or ["png"]

    def run(self):
        p = self.project
        if p is None or self._running:
            return
        self.save_project()
        c = self.c
        rec = self.ctx.rec()
        out = p.path("results")
        os.makedirs(out, exist_ok=True)
        self.log.clear()
        self.say("Export %s  (%s)" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), out))
        heat = self.explore.heat
        hc = heat.c
        names = [g["name"] for g in rec.groups] if rec is not None else []
        need = {}                  # (count, kind) -> None, filled in the background
        if rec is not None:
            if c.get("heat"):
                for n in (names if c.get("heat_all") else [hc.get("group") or (names[0] if names else None)]):
                    if n:
                        need[(n, hc.get("method"))] = None
            if c.get("pdf") and c.get("pdf_count") in names:
                need[(c.get("pdf_count"), "strain")] = None
                need[(c.get("pdf_count"), "flat")] = None
            if c.get("vis"):
                vg = self.explore.vis.c.get("group") or (names[0] if names else None)
                if vg:
                    need[(vg, "sphere" if hc.get("method") == "sphere" else "strain")] = None
        bw, rim, grid, dup = int(hc.num("bw", 300)), int(hc.num("rim", 75)), int(hc.num("grid", 160)), bool(hc.get("dorsal_up"))
        self._running = True
        self.btn.setEnabled(False)

        def work(progress):
            from retinamap import density as D
            done = {}
            for i, (n, kind) in enumerate(need):
                progress("Density map %d of %d: %s" % (i + 1, len(need), n), i / max(1, len(need)))
                gi = names.index(n)
                if kind == "strain":
                    done[(n, kind)] = D.strain_corrected_map(rec, gi, bw, grid, rim)
                elif kind == "sphere":
                    done[(n, kind)] = D.sphere_map(rec, gi, bw, grid, rim)
                else:
                    fn, M, dorsal = D.flat_transform(rec, dup, bool(rec.LRflip), bool(rec.DVflip))
                    d = D.flat_density_map(rec, gi, bw, grid, rim, rotate=fn)
                    d["dorsal"] = dorsal
                    d["rot"] = M if fn is not None else None
                    done[(n, kind)] = d
            return done

        def finished(dms):
            try:
                self._write(p, rec, out, dms)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.say("Stopped by an error: %s" % e)
            self._running = False
            self.btn.setEnabled(True)

        def failed(e):
            self._running = False
            self.btn.setEnabled(True)
            self.say("The density maps failed: %s" % e)
        if not self.jobs.run(work, finished, "Export: density maps…", on_error=failed):
            self._running = False
            self.btn.setEnabled(True)
            self.say("Another step is still running. Try again when it has finished.")

    def _save_fig(self, draw, path_noext, w=10, h=8.3, bg="white"):
        from matplotlib.figure import Figure
        written = []
        for ext in self._formats():
            fig = Figure(figsize=(w, h))
            fig.patch.set_facecolor(bg if bg != "transparent" else "none")
            draw(fig)
            f = "%s.%s" % (path_noext, ext)
            fig.savefig(f, dpi=self.c.num("dpi", 300) if ext == "png" else None, facecolor=fig.get_facecolor(),
                        transparent=(bg == "transparent"))
            written.append(f)
        for f in written:
            self.say("  " + os.path.basename(f))

    def _write(self, p, rec, out, dms):
        c = self.c
        pr = p.profile
        stem = _safe(pr.name or os.path.basename(p.folder).replace("_retina", ""))
        base = lambda *parts: os.path.join(out, "_".join([stem] + [_safe(x) for x in parts]))
        hc = self.explore.heat.c
        if c.get("summary"):
            rows = S.retina_rows(p, rec)
            f = S.write_rows_csv(base("summary") + ".csv", rows, S.header_lines(p))
            self.say("Summary table: " + os.path.basename(f))
        if c.get("cells"):
            S.fill_eye_columns(p, rec)
            from .. import __version__
            f = base("cells") + ".csv"
            p.cells.write_csv(f, header_lines=S.header_lines(p, [
                "Positions: x_um, y_um in picture micrometres (Y down). On the eye: phi_deg latitude (-90 = optic pole), "
                "lambda_deg longitude, ecc_um distance from the pole along the eye, azimuth_deg 0 nasal / 90 dorsal / "
                "180 temporal / -90 ventral (same for both eyes)."]))
            self.say("Cell table: " + os.path.basename(f))
        if c.get("rois"):
            self._rois(p, base)
        if rec is not None:
            if c.get("recon_polar"):
                self.say("Reconstruction (polar):")
                self._save_fig(lambda fig: self.recon.draw_into(fig, "polar"), base("reconstruction_polar"))
            if c.get("recon_flat"):
                self.say("Flat-mount with gridlines:")
                self._save_fig(lambda fig: self.recon.draw_into(fig, "flat"), base("flatmount_grid"))
            if c.get("heat"):
                heat = self.explore.heat
                for (n, kind), dm in dms.items():
                    if kind != hc.get("method"):
                        continue
                    if not c.get("heat_all") and n != (hc.get("group") or n):
                        continue
                    self.say("Heatmap %s:" % n)
                    self._save_fig(lambda fig, dm=dm: heat.draw_into(fig, rec, dm), base(n, "heatmap", kind),
                                   hc.num("w", 8), hc.num("h", 6.7), hc.get("bg"))
            if c.get("vis"):
                vis = self.explore.vis
                vg = vis.c.get("group")
                dm = next((d for (n, k), d in dms.items() if n == vg and k in ("strain", "sphere")), None)
                self.say("Visual field %s:" % vg)
                try:
                    self._save_fig(lambda fig: vis.draw_into(fig, rec, dm, False, vis.e2_active()), base(vg, "visual_field"),
                                   vis.c.num("w", 9), vis.c.num("h", 6.5), vis.c.get("bg"))
                except Exception as e:
                    self.say("  could not be drawn: %s" % e)
            if c.get("warped"):
                img = self.ctx.img()
                if img is None:
                    self.say("Reconstructed picture: this retina has no picture.")
                else:
                    from retinamap import figures as FG
                    f = base("reconstructed_picture") + ".png"
                    FG.save_warped_image(f, rec, img)
                    self.say("Reconstructed picture: " + os.path.basename(f))
            if c.get("pdf"):
                n = c.get("pdf_count")
                if (n, "strain") in dms:
                    f = base(n, "summary") + ".pdf"
                    self.say("Summary PDF…")
                    self.summary_pdf(f, p, rec, dms[(n, "strain")], dms[(n, "flat")], n)
                    self.say("  " + os.path.basename(f))
        elif any(c.get(k) for k in ("recon_polar", "recon_flat", "heat", "vis", "warped", "pdf")):
            self.say("Figures and the Summary PDF need a reconstruction (step 3): skipped.")
        if c.get("retistruct"):
            from ..core import importers as I
            d = base("retistruct")
            k = 2
            while os.path.exists(d):
                d = base("retistruct%d" % k)
                k += 1
            I.to_retistruct(pr, p.geometry, p.cells, d)
            self.say("Retistruct folder: " + os.path.basename(d))
        self.say("Done.")

    def _rois(self, p, base):
        from cellcount import roi_io
        from cellcount.detect import circle_outline
        um = float(p.profile.um_per_px or 1.0)
        t = p.cells
        for n in t.counts():
            m = t.select(n)
            if not m.any():
                continue
            xy = t.xy(m) / um
            d = np.asarray(t.c["diameter_um"][m], float)
            d[~np.isfinite(d) | (d <= 0)] = 10.0
            outl = [circle_outline(x, y, dd / 2 / um) for (x, y), dd in zip(xy, d)]
            f = base(n, "ROIs") + ".zip"
            roi_io.write_zip(f, outl)
            self.say("ImageJ ROIs %s: %s (%d cells, picture pixels)" % (n, os.path.basename(f), len(outl)))

    # ------------------------------------------------------------------ Summary PDF
    def _picture_panel(self, fig, p, title, cells):
        ax = fig.add_axes([0.03, 0.03, 0.94, 0.88])
        img = self.ctx.img()
        um = float(p.profile.um_per_px or 1.0)
        if img is not None:
            arr, W, H = img
            ax.imshow(arr, extent=[0, W * um, H * um, 0], interpolation="bilinear")
        else:
            ax.set_facecolor("black")
        g = p.geometry
        O = np.asarray(g.outline, float)
        if len(O):
            ax.plot(np.r_[O[:, 0], O[:1, 0]], np.r_[O[:, 1], O[:1, 1]], color="yellow", lw=1)
        for k, tr in enumerate(g.tears):
            q = np.array([tr["a"], tr["apex"], tr["b"]], float)
            ax.plot(q[:, 0], q[:, 1], color="#ff4040", lw=1)
            ax.text(*tr["apex"], " %d" % (k + 1), color="#ff8080", fontsize=7)
        if g.od is not None:
            ax.plot(g.od["x"], g.od["y"], "o", mfc="none", mec="cyan", ms=9)
        if g.dorsal is not None:
            ax.plot(*g.dorsal, "o", color="lime", ms=6)
            ax.text(*g.dorsal, " D", color="lime", fontsize=9, fontweight="bold")
        if cells:
            cols = self.ctx.colours()
            t = p.cells
            for n in cells:
                xy = t.xy(t.select(n))
                ax.scatter(xy[:, 0], xy[:, 1], s=1.5, color=cols.get(n, "red"), lw=0, label=n)
            ax.legend(loc="lower right", fontsize=7, markerscale=5, framealpha=0.6)
        if len(O):
            pad = 0.03 * np.ptp(O, axis=0).max()
            ax.set_xlim(O[:, 0].min() - pad, O[:, 0].max() + pad)
            ax.set_ylim(O[:, 1].max() + pad, O[:, 1].min() - pad)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.suptitle(title, fontsize=11)

    def summary_pdf(self, path, p, rec, dpol, dflat, count):
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
        from retinamap import density as D, figures as FG
        from .. import __version__
        o = self.explore.heat.opts()
        o["title"] = ""
        o["bg"] = "white" if o.get("bg") == "transparent" else o.get("bg", "white")
        o_flat = dict(o)
        img = self.ctx.img()
        if img is not None:
            try:
                o_flat["underlay"] = FG.heat_underlay(img, rec, dflat)
            except Exception:
                pass
        groups = [n for n, r in self.recon.rows.items() if r["cb"].isChecked()] or [count]
        warped = self.recon._warped(rec)
        panels = [
            ("1. Picture, outline and tears", lambda f, t: self._picture_panel(f, p, t, [])),
            ("2. Picture and cells (%s)" % ", ".join(groups), lambda f, t: self._picture_panel(f, p, t, groups)),
            ("3. Wholemount with Retistruct gridlines and cells",
             lambda f, t: FG.draw_recon_flat(f, rec, img, True, True, False, t, groups=groups, cell_size=3,
                                             cell_alpha=0.9, dorsal_up=True)),
            ("4. Reconstructed retina with gridlines and cells",
             lambda f, t: FG.draw_recon_polar(f, rec, True, True, True, False, t, groups=groups, cell_size=3,
                                              cell_alpha=0.9, warped=warped)),
            ("5. Wholemount heatmap: %s" % count, lambda f, t: (D.draw_map(f, dflat, rec, o_flat), f.suptitle(t, fontsize=11))),
            ("6. Heatmap on the eye (strain-corrected): %s" % count,
             lambda f, t: (D.draw_map(f, dpol, rec, o), f.suptitle(t, fontsize=11))),
        ]
        rows = {r["count"]: r for r in S.retina_rows(p, rec)}
        r = rows.get(count, {})
        pr = p.profile
        rim, how = pr.rim_angle()
        info = [
            "Folder: %s" % p.folder,
            "Made %s with Retina Count and Map %s (reconstruction: port of Retistruct; cite Sterratt et al. 2013, "
            "PLoS Comput Biol 9:e1002921)" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), __version__),
            "Animal %s  |  age %s  |  %s eye%s  |  scale %s µm/px  |  rim %.1f° from the pole (%s)  |  radius %.0f µm  |  "
            "tears %d" % (pr.animal_id or "?", pr.age or "?", pr.eye or "?", ", mirrored L-R" if pr.mirror_lr else "",
                          ("%.4g" % pr.um_per_px) if pr.um_per_px else "?", rim, how, rec.R, len(p.geometry.tears)),
            "Deformation eL %.4f  |  flipped triangles %d  |  cells: %s" % (
                math.sqrt(max(rec.E_l, 0)), rec.nflip, ", ".join("%s %d" % (g["name"], len(g["phi"])) for g in rec.groups)),
            "%s: %d cells; %.0f cells/mm² on the flat-mount, %.0f on the eye; dorsal %.0f, ventral %.0f, nasal %.0f, "
            "temporal %.0f cells/mm². Heatmaps: smoothing %g µm, rim exclusion %g µm." % (
                count, r.get("cells", 0), r.get("flat_density_per_mm2", np.nan), r.get("eye_density_per_mm2", np.nan),
                r.get("dorsal_density_per_mm2", np.nan), r.get("ventral_density_per_mm2", np.nan),
                r.get("nasal_density_per_mm2", np.nan), r.get("temporal_density_per_mm2", np.nan),
                self.explore.heat.c.num("bw", 300), self.explore.heat.c.num("rim", 75)),
        ]
        with PdfPages(path) as pdf:
            fig = Figure(figsize=(16.5, 11.7))
            head, body = fig.subfigures(2, 1, height_ratios=[0.13, 0.87])
            head.text(0.5, 0.92, "Summary: %s" % (pr.name or os.path.basename(p.folder)), ha="center", va="top",
                      fontsize=16, fontweight="bold")
            head.text(0.01, 0.62, "\n".join(info), ha="left", va="top", fontsize=8.5, family="monospace")
            subs = np.ravel(body.subfigures(2, 3, wspace=0.02, hspace=0.03))
            for sf, (t, fn) in zip(subs, panels):
                try:
                    fn(sf, t)
                except Exception as e:
                    sf.text(0.5, 0.5, "%s\n\ncould not be drawn:\n%s" % (t, e), ha="center", va="center")
            pdf.savefig(fig)
            for t, fn in panels:
                fig = Figure(figsize=(11.7, 8.3))
                try:
                    fn(fig, t)
                except Exception as e:
                    fig.text(0.5, 0.5, "%s\n\ncould not be drawn:\n%s" % (t, e), ha="center", va="center")
                pdf.savefig(fig)
            d = pdf.infodict()
            d["Title"] = "Retina summary: %s" % (pr.name or "")
            d["Creator"] = "Retina Count and Map %s" % __version__
