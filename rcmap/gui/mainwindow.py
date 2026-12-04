"""The main window: a bar with the retina's details on top, the five steps down the left, the step's
canvas in the middle and its settings on the right."""
from __future__ import annotations

import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__
from ..core import importers as I
from ..core.project import RetinaProject, default_folder
from . import canvas as C
from . import dialogs as D
from .pictures import open_picture
from .count_step import CountStep
from .explore_step import ExploreStep
from .export_step import ExportStep
from .experiment_step import ExperimentStep
from .reconstruct_step import ReconstructStep
from .mapctx import MapContext
from .jobs import Jobs
from .retina_step import RetinaStep
from .viewer import ImageView, PyramidItem

STEPS = [("retina", "1  Retina", "Details, picture, outline, optic disc, dorsal mark and tears"),
         ("count", "2  Count", "Find and review cells, or bring in counts made elsewhere"),
         ("reconstruct", "3  Reconstruct", "Fold the flat-mount back onto the eye"),
         ("explore", "4  Explore", "Maps, distributions and statistics"),
         ("export", "5  Export", "Tables, figures, a report, ImageJ ROIs, a Retistruct folder"),
         ("experiment", "6  Experiment", "Many retinas in groups: maps on one scale, group means and differences, tests")]

DOT = {"done": "#2da44e", "todo": "#b0b0b0", "stale": "#e3a008", "problem": "#d1242f"}

PICTURE_FILTER = "Pictures (*.tif *.tiff *.czi *.lif *.png *.jpg *.jpeg);;All files (*)"


def _dot_icon(col):
    pm = QtGui.QPixmap(14, 14)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(QtGui.QColor(col))
    p.setPen(QtCore.Qt.NoPen)
    p.drawEllipse(2, 2, 10, 10)
    p.end()
    return QtGui.QIcon(pm)


class Placeholder(QtWidgets.QWidget):
    def __init__(self, title, text):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.addStretch()
        t = QtWidgets.QLabel("<h2>%s</h2><p style='color:#555'>%s</p>" % (title, text))
        t.setWordWrap(True)
        t.setAlignment(QtCore.Qt.AlignCenter)
        t.setMaximumWidth(620)
        lay.addWidget(t, 0, QtCore.Qt.AlignCenter)
        self.extra = QtWidgets.QVBoxLayout()
        lay.addLayout(self.extra)
        lay.addStretch()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Retina Count and Map %s" % __version__)
        self.settings = QtCore.QSettings("RetinaCountMap", "RetinaCountMap")
        self.project = None
        self.picture_path = None
        self.channels = []
        self.dirty = False
        self.last_saved = None

        # shared canvas
        self.view = ImageView()
        self.markup = C.Markup()
        self.view.scene().addItem(self.markup.item)
        self.cells_item = C.CellsItem()
        self.view.scene().addItem(self.cells_item)

        # top bar
        top = QtWidgets.QFrame()
        top.setObjectName("topbar")
        tl = QtWidgets.QHBoxLayout(top)
        tl.setContentsMargins(12, 6, 12, 6)
        self.title = QtWidgets.QLabel("<b>No retina open</b>")
        self.title.setTextFormat(QtCore.Qt.RichText)
        self.facts = QtWidgets.QLabel("")
        self.saved = QtWidgets.QLabel("")
        tl.addWidget(self.title)
        tl.addSpacing(18)
        tl.addWidget(self.facts, 1)
        tl.addWidget(self.saved)

        # rail
        self.rail = QtWidgets.QListWidget()
        self.rail.setFixedWidth(170)
        self.rail.setIconSize(QtCore.QSize(14, 14))
        self.rail.setObjectName("rail")
        for k, lab, tip in STEPS:
            it = QtWidgets.QListWidgetItem(_dot_icon(DOT["todo"]), lab)
            it.setToolTip(tip)
            it.setData(QtCore.Qt.UserRole, k)
            self.rail.addItem(it)
        self.rail.currentRowChanged.connect(self.show_step)

        # steps
        self.stack = QtWidgets.QStackedWidget()
        self.retina = RetinaStep(self.view, self.markup, self.cells_item)
        self.retina.geometryChanged.connect(self._changed)
        self.retina.profileChanged.connect(self._profile_changed)
        self.retina.channelsChanged.connect(self._channels_changed)
        self.retina.channelRenamed.connect(self._channel_renamed)
        self.jobs = Jobs(self)
        self.count = CountStep(self.view, self.jobs)
        self.count.also_hide.append(self.markup.item)
        self.count.cellsChanged.connect(self._cells_changed)
        self.count.countsChanged.connect(lambda: (self._changed("profile"), self.count.refresh_counts()))
        self.count.say.connect(lambda m: self.statusBar().showMessage(m, 15000))
        self.stack.addWidget(self.retina)
        self.stack.addWidget(self.count)
        self.ctx = MapContext(lambda: self.channels)
        self.ctx.cellsChanged.connect(self._ctx_cells)
        self.recon = ReconstructStep(self.jobs, self.ctx)
        self.recon.changed.connect(self._recon_changed)
        self.recon.c.changed.connect(lambda *_: self._changed("style"))
        self.recon.editDorsal.connect(self._edit_dorsal)
        self.recon.profileEdited.connect(self._recon_profile)
        self.stack.addWidget(self.recon)
        self.explore = ExploreStep(self.jobs, self.ctx)
        self.explore.changed.connect(lambda k: self._changed("style"))
        self.stack.addWidget(self.explore)
        self.export = ExportStep(self.jobs, self.ctx, self.recon, self.explore, self.maybe_save)
        self.export.c.changed.connect(lambda *_: self._changed("style"))
        self.stack.addWidget(self.export)
        self.experiment = ExperimentStep(self.jobs, self.settings)
        self.experiment.openRetina.connect(self._open_from_experiment)
        self._from_experiment = False
        self.stack.addWidget(self.experiment)

        mid = QtWidgets.QWidget()
        ml = QtWidgets.QHBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)
        ml.addWidget(self.rail)
        ml.addWidget(self.stack, 1)
        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(top)
        cl.addWidget(mid, 1)
        self.setCentralWidget(central)

        # status bar
        self.job_label = QtWidgets.QLabel()
        self.job_bar = QtWidgets.QProgressBar()
        self.job_bar.setRange(0, 1000)
        self.job_bar.setFixedWidth(160)
        self.job_bar.setTextVisible(False)
        self.job_bar.hide()
        self.statusBar().addPermanentWidget(self.job_label)
        self.statusBar().addPermanentWidget(self.job_bar)
        self.jobs.status.connect(self._job_status)
        self.jobs.failed.connect(lambda label, e: D.show_error(self, label.rstrip(".") or "Error", e))
        self.pos_label = QtWidgets.QLabel()
        self.zoom_label = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.pos_label)
        self.statusBar().addPermanentWidget(self.zoom_label)
        self.view.mouseMoved.connect(self._mouse)
        self.view.zoomChanged.connect(self._zoom)

        self._menus()
        self.autosave = QtCore.QTimer(self)
        self.autosave.setSingleShot(True)
        self.autosave.setInterval(3000)
        self.autosave.timeout.connect(self.save)
        self.rail.setCurrentRow(0)
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.resize(1440, 900)
        self._update_top()

    # ================================================================================== menus
    def _menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._act(f, "New retina from a picture…", self.new_from_picture, QtGui.QKeySequence.New)
        self._act(f, "Open retina…", self.open_retina, QtGui.QKeySequence.Open)
        self.recent_menu = f.addMenu("Open recent")
        self._fill_recent()
        f.addSeparator()
        imp = f.addMenu("Import")
        self._act(imp, "CellCount folder (…_cellcount_regions)…", lambda: self.import_folder("cellcount"))
        self._act(imp, "RetinaMap / Retistruct folder…", lambda: self.import_folder("retinamap"))
        self._act(imp, "CellCount and RetinaMap folders of one retina…", self.import_both)
        imp.addSeparator()
        self._act(imp, "MBF tracing (.asc or .svg)…", self.import_tracing)
        self._act(imp, "Many MBF tracings or folders at once…", self.batch_import)
        imp.addSeparator()
        self._act(imp, "Rename MBF markers…", self.rename_markers)
        f.addSeparator()
        self._act(f, "Choose picture…", self.choose_picture)
        self._act(f, "Save", self.save, QtGui.QKeySequence.Save)
        f.addSeparator()
        ex = f.addMenu("Export")
        self._act(ex, "Export page (tables, figures, Summary PDF)…", lambda: self.rail.setCurrentRow(4))
        self._act(ex, "Retistruct / RetinaMap folder…", self.export_retistruct)
        f.addSeparator()
        self._act(f, "New experiment…", lambda: (self.rail.setCurrentRow(5), self.experiment.new()))
        self._act(f, "Open experiment…", lambda: (self.rail.setCurrentRow(5), self.experiment.open_dialog()))
        f.addSeparator()
        self._act(f, "Quit", self.close, QtGui.QKeySequence.Quit)

        e = mb.addMenu("&Edit")
        u = self.markup.undo.createUndoAction(self, "Undo")
        u.setShortcut(QtGui.QKeySequence.Undo)
        r = self.markup.undo.createRedoAction(self, "Redo")
        r.setShortcut(QtGui.QKeySequence.Redo)
        e.addAction(u)
        e.addAction(r)

        v = mb.addMenu("&View")
        self._act(v, "Fit retina in window", self.fit, "0")
        self._act(v, "Zoom in", lambda: self.view.zoom_by(1.25), QtGui.QKeySequence.ZoomIn)
        self._act(v, "Zoom out", lambda: self.view.zoom_by(0.8), QtGui.QKeySequence.ZoomOut)
        a = self._act(v, "Show cells", lambda on: self.cells_item.setVisible(on))
        a.setCheckable(True)
        a.setChecked(True)
        v.addSeparator()
        for i, (k, lab, _) in enumerate(STEPS):
            self._act(v, lab.split()[-1], lambda i=i: self.rail.setCurrentRow(i), "Ctrl+%d" % (i + 1))

        h = mb.addMenu("&Help")
        self._act(h, "Picture speed…", self.speed_report)
        self._act(h, "About", lambda: QtWidgets.QMessageBox.about(
            self, "Retina Count and Map", "Retina Count and Map %s\nCellCount and RetinaMap in one app.\n"
            "Reconstruction is a port of Retistruct (Sterratt et al. 2013), CC BY-NC-SA 4.0." % __version__))

    def _act(self, menu, text, fn, shortcut=None):
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def _fill_recent(self):
        self.recent_menu.clear()
        rec = [r for r in (self.settings.value("recent", []) or []) if os.path.isdir(r)]
        for r in rec[:12]:
            self._act(self.recent_menu, os.path.basename(r), lambda _=False, r=r: self.load_project(r))
        if not rec:
            self.recent_menu.addAction("(none yet)").setEnabled(False)

    def _remember(self, folder):
        rec = [r for r in (self.settings.value("recent", []) or []) if r != folder]
        self.settings.setValue("recent", [folder] + rec[:15])
        self._fill_recent()

    def _start_dir(self):
        return self.settings.value("last_dir", os.path.expanduser("~"))

    def _set_dir(self, p):
        self.settings.setValue("last_dir", os.path.dirname(os.path.abspath(p)))

    # ================================================================================== steps
    def show_step(self, row):
        if row < 0:
            return
        prev = self.stack.currentIndex()
        if prev == 1 and row != 1:
            self.count.leave_view()
        if self.project is not None:
            self.project.geometry = self.markup.g
        if row == 5:
            self.maybe_save()          # the experiment reads the retina folders from disk
            if self._from_experiment:  # back from a retina opened in the experiment: read it again
                self._from_experiment = False
                self.experiment.reload()
            else:                      # a retina may have been changed in steps 1 to 5: read only what changed
                self.experiment.refresh_changed()
        self.stack.setCurrentIndex(row)
        self.cells_item.setVisible(row != 1)
        if row == 0:
            self.retina.take_view()
        elif row == 1:
            self.count.picture_box.layout().addWidget(self.retina.chlist)     # channels shown here too
            self.count.take_view()
            if self.project:
                self.count.geometry_changed()
                self.count.refresh_counts()
        self._update_rail()

    def _recon_changed(self):
        self._update_rail()

    def _recon_profile(self):
        if self.project is not None:
            self.retina.form.load(self.project.profile)
            self._profile_changed("rim_deg")

    def _ctx_cells(self, name):
        # a group was added or removed in Reconstruct/Explore (e.g. co-localised cells)
        p = self.project
        if p is None:
            return
        self.cells_item.set_cells(p.cells, p.profile.counts)
        self.retina.counts.refresh()
        self._changed("cells")

    def _edit_dorsal(self):
        self.rail.setCurrentRow(0)
        self.retina.set_tool("dorsal")
        self.statusBar().showMessage("Click the dorsal edge of the retina. The reconstruction turns to match; "
                                     "no need to reconstruct again.", 15000)

    def _job_status(self, msg, frac):
        if frac < 0:
            self.job_bar.hide()
            self.job_label.setText("")
            return
        self.job_label.setText(msg)
        self.job_bar.show()
        self.job_bar.setValue(int(1000 * max(0.0, min(1.0, frac))))

    def _cells_changed(self, name):
        p = self.project
        if p is None:
            return
        p.cells_version = getattr(p, "cells_version", 0) + 1
        self.recon.refresh()
        self.explore.groups_changed()
        self.cells_item.set_cells(p.cells, p.profile.counts)
        self.retina.counts.refresh()
        self._changed("cells")

    def _update_rail(self):
        if self.project is not None:
            self.project.geometry = self.markup.g
        st = self.project.status() if self.project else {}
        for i, (k, lab, tip) in enumerate(STEPS):
            s, why = st.get(k, ("todo", ""))
            it = self.rail.item(i)
            it.setIcon(_dot_icon(DOT.get(s, DOT["todo"])))
            it.setToolTip(tip + ("\n" + why if why else ""))

    def _update_top(self):
        p = self.project
        if p is None:
            self.title.setText("<b>No retina open</b> &nbsp; <span style='color:#9fb3c1'>File ▸ New retina "
                               "from a picture, or File ▸ Open retina / Import</span>")
            self.facts.setText("")
            self.saved.setText("")
            return
        pr = p.profile
        self.title.setText("<b>%s</b>" % (pr.name or os.path.basename(p.folder)))
        rim, why = pr.rim_angle()
        bits = [pr.age or "age ?", (pr.eye + " eye") if pr.eye else "eye ?",
                ("%.4g µm/px" % pr.um_per_px) if pr.um_per_px else "scale ?",
                "rim %.1f°" % rim]
        if pr.mirror_lr:
            bits.append("mirrored")
        n = len(p.cells)
        if n:
            bits.append("%d cells" % n)
        self.facts.setText("   ·   ".join(bits))
        self.saved.setText(("Saved %s" % self.last_saved) if not self.dirty and self.last_saved else
                           ("Unsaved changes" if self.dirty else ""))

    def _changed(self, what="geometry"):
        if not self.project:
            return
        self.dirty = True
        self.autosave.start()
        self._update_rail()
        self._update_top()

    def _profile_changed(self, k):
        self.retina.show_problems()
        self._changed("profile")

    def _channels_changed(self):
        if self.view.picture is not None:
            self.view.picture.refresh()
        if self.project and self.channels:
            self.project.style.set("picture.colours", [c.colour for c in self.channels], "retina")
            self._changed("style")

    def _channel_renamed(self, k, name):
        p = self.project
        if p is None:
            return
        pr = p.profile
        ch = list(pr.channels) + [c.name for c in self.channels[len(pr.channels):]]
        old = ch[k] if k < len(ch) else None
        ch[k] = name
        if k < len(self.channels):
            self.channels[k].name = name
        pr.set("channels", ch, "typed")
        # the channel's first count is named after the channel (as in CellCount) until it has cells
        first = [c for c in pr.counts if c.get("channel") == k]
        if first and old and first[0]["name"] == old and not (len(p.cells) and np.any(p.cells["count"] == old)):
            first[0]["name"] = name
        if self.picture_path and not self.picture_path.lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                self.count._cc_names()
            except Exception:
                pass
        self.count.refresh_counts()
        self._changed("profile")

    def _mouse(self, x, y):
        um = self.project.profile.um_per_px if self.project else None
        self.pos_label.setText("x %.0f µm, y %.0f µm" % (x, y) + (("   (%.0f, %.0f px)" % (x / um, y / um)) if um else ""))

    def _zoom(self, s):
        self.zoom_label.setText("  %.3g screen px per µm  " % s)

    def fit(self):
        g = self.markup.g
        if len(g.outline) >= 3:
            lo, hi = g.outline.min(0), g.outline.max(0)
            self.view.fit(QtCore.QRectF(lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]))
        else:
            self.view.fit()

    # ================================================================================== project
    def maybe_save(self):
        if self.project and self.dirty:
            self.save()
        return True

    def save(self):
        p = self.project
        if p is None:
            return
        try:
            p.geometry = self.markup.g
            if len(p.cells) and len(p.geometry.outline) >= 3:
                p.cells.c["inside_outline"] = p.geometry.contains(p.cells.xy())
            p.save()
            self.dirty = False
            self.last_saved = time.strftime("%H:%M")
        except Exception as e:
            D.show_error(self, "Could not save", e)
        self._update_top()
        self._update_rail()

    def set_project(self, p):
        self.count.close_count()
        self.maybe_save()
        self.project = p
        self.markup.set_geometry(p.geometry)
        self.cells_item.set_cells(p.cells, p.profile.counts)
        self.retina.counts.refresh()
        self.retina.form.load(p.profile)
        self.retina.show_problems()
        self.dirty = False
        self.autosave.stop()
        self._load_picture()
        self.count.set_project(p, self.picture_path)
        self.ctx.set_project(p)
        self.recon.set_project(p)
        self.explore.set_project(p)
        self.export.set_project(p)
        self.fit()
        self._remember(p.folder)
        self.rail.setCurrentRow(0)
        self.show_step(0)
        self._update_top()
        self._update_rail()
        self.statusBar().showMessage("Retina folder: %s" % p.folder, 8000)

    def _load_picture(self):
        self.view.set_picture(None)
        self.channels = []
        try:
            path, chans = D.run_with_progress(self, "Opening the picture", lambda prog: open_picture(self.project, prog))
        except Exception as e:
            D.show_error(self, "Could not open the picture", e)
            path, chans = None, []
        self.picture_path, self.channels = path, chans
        pr = self.project.profile
        if chans and not path.lower().endswith((".png", ".jpg", ".jpeg")):
            names = list(pr.channels)
            if len(names) < len(chans):        # names the file gives (e.g. Zeiss stain labels) fill the gaps
                pr.set("channels", names + [c.name for c in chans[len(names):]], "picture metadata")
            for c, nm in zip(chans, pr.channels):
                c.name = nm or c.name
        if chans:
            um = self.project.profile.um_per_px or chans[0].src.um_per_px or 1.0
            if not self.project.profile.um_per_px:
                QtWidgets.QMessageBox.warning(self, "Scale unknown", "The picture does not say how big its pixels are. "
                                              "Type the scale (µm per pixel) in Retina details; until then 1 px = 1 µm.")
            item = PyramidItem(chans, um)
            self.view.set_picture(item)
            g = self.markup.g
            if g.image_size_um is None:
                g.image_size_um = (chans[0].src.width * um, chans[0].src.height * um)
        self.retina.chlist.set_channels(chans)

    def load_project(self, folder):
        try:
            p = RetinaProject.load(folder)
        except Exception as e:
            D.show_error(self, "Could not open this retina", e)
            return
        self.set_project(p)

    def _open_from_experiment(self, folder):
        """A retina picked in step 6 opens in steps 1 to 5 (as File > Open retina would)."""
        self._set_dir(folder)
        self.load_project(folder)
        if self.project is not None and os.path.normpath(self.project.folder) == os.path.normpath(folder):
            self._from_experiment = True
            self.rail.setCurrentRow(0)

    def open_retina(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Open a retina folder (…_retina)", self._start_dir())
        if not d:
            return
        self._set_dir(d)
        if not os.path.exists(os.path.join(d, "retina.json")):
            # be kind: an old folder picked here is imported instead
            try:
                kind, parts = I.open_any(d)
            except Exception:
                QtWidgets.QMessageBox.warning(self, "Not a retina folder", "This folder has no retina.json. Use "
                                              "File ▸ Import for CellCount and RetinaMap folders.")
                return
            return self._finish_import(d, parts, kind)
        self.load_project(d)

    def _target_folder(self, suggested):
        """Where the new retina folder goes; asks when one is already there."""
        if os.path.exists(os.path.join(suggested, "retina.json")):
            b = QtWidgets.QMessageBox.question(
                self, "Retina folder already there", "%s already exists.\n\nOpen it as it is (Yes), or replace "
                "it with this import (No)?" % os.path.basename(suggested),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if b == QtWidgets.QMessageBox.Yes:
                self.load_project(suggested)
                return None
            if b == QtWidgets.QMessageBox.Cancel:
                return None
        return suggested

    def _finish_import(self, src, parts, kind):
        prof = parts[0]
        if kind == "cellcount" and prof.image_path:
            target = default_folder(prof.image_path)
        else:
            base = os.path.normpath(src)
            target = (os.path.splitext(base)[0] if os.path.isfile(base) else base) + "_retina"
        target = self._target_folder(target)
        if not target:
            return
        prof.sources["imported_from"] = os.path.abspath(src)
        p = RetinaProject.from_import(target, parts)
        p.save()
        self.set_project(p)
        D.show_report(self, "Imported", p.import_report, "Imported %s into %s." % (os.path.basename(src), target))

    def import_folder(self, kind):
        title = "CellCount folder (…_cellcount_regions)" if kind == "cellcount" else "RetinaMap / Retistruct folder"
        d = QtWidgets.QFileDialog.getExistingDirectory(self, title, self._start_dir())
        if not d:
            return
        self._set_dir(d)
        try:
            parts = D.run_with_progress(self, "Importing", lambda prog: I.from_cellcount(d) if kind == "cellcount" else I.from_retinamap(d))
        except Exception as e:
            return D.show_error(self, "Could not import", e)
        self._finish_import(d, parts, kind)

    def import_both(self):
        a = QtWidgets.QFileDialog.getExistingDirectory(self, "1 of 2: the CellCount folder (…_cellcount_regions)", self._start_dir())
        if not a:
            return
        b = QtWidgets.QFileDialog.getExistingDirectory(self, "2 of 2: the RetinaMap folder of the same retina", os.path.dirname(a))
        if not b:
            return
        try:
            parts = D.run_with_progress(self, "Importing", lambda prog: I.merge(I.from_cellcount(a), I.from_retinamap(b)))
        except Exception as e:
            return D.show_error(self, "Could not import", e)
        parts[0].sources["imported_from_retinamap"] = os.path.abspath(b)
        self._finish_import(a, parts, "cellcount")

    def import_tracing(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "MBF tracing", self._start_dir(), "MBF tracings (*.asc *.svg)")
        if not f:
            return
        self._set_dir(f)
        naming = I.MarkerNaming()
        if not D.ask_marker_names(self, [f], naming):
            return
        try:
            parts = I.from_tracing(f, naming)
        except Exception as e:
            return D.show_error(self, "Could not import", e)
        self._finish_import(f, parts, "tracing")

    def rename_markers(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "A tracing with the markers to rename", self._start_dir(),
                                                     "MBF tracings (*.asc *.svg)")
        if f:
            D.ask_marker_names(self, [f], I.MarkerNaming(), always=True)

    def batch_import(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "MBF tracings to import", self._start_dir(),
                                                          "MBF tracings (*.asc *.svg)")
        if not files:
            return
        self._set_dir(files[0])
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the new retina folders", os.path.dirname(files[0]))
        if not out:
            return
        naming = I.MarkerNaming()
        if not D.ask_marker_names(self, files, naming):
            return
        try:
            res = D.run_with_progress(self, "Importing %d tracings" % len(files),
                                      lambda prog: I.batch_import(files, out, naming, prog))
        except Exception as e:
            return D.show_error(self, "Batch import stopped", e)
        D.BatchResults(self, res).exec()

    def new_from_picture(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Picture of the flat-mounted retina", self._start_dir(), PICTURE_FILTER)
        if not f:
            return
        self._set_dir(f)
        target = self._target_folder(default_folder(f))
        if not target:
            return
        from ..core.profile import RetinaProfile
        prof = RetinaProfile(name=os.path.splitext(os.path.basename(f))[0], image_path=os.path.abspath(f))
        if not f.lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                from cellcount import imageio
                info = imageio.inspect(f)
                if info.get("um_per_px"):
                    prof.set("um_per_px", float(info["um_per_px"]), "picture metadata")
                names = list(info.get("names") or [])
                prof.channels = [names[k] if k < len(names) and names[k] else "Channel %d" % (k + 1) for k in range(info["n_channels"])]
            except Exception as e:
                return D.show_error(self, "Could not read the picture", e)
        p = RetinaProject(target, prof)
        p.save()
        self.set_project(p)

    def choose_picture(self):
        if not self.project:
            return
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Picture for this retina", self._start_dir(), PICTURE_FILTER)
        if not f:
            return
        self.project.profile.set("image_path", os.path.abspath(f), "chosen")
        self.count.close_count()
        self._load_picture()
        self.count.set_project(self.project, self.picture_path)
        self._changed("profile")

    def export_retistruct(self):
        p = self.project
        if not p:
            return
        self.save()
        probs = p.geometry.check()
        if probs and QtWidgets.QMessageBox.question(self, "Export anyway?", "\n".join(probs) + "\n\nExport anyway?") != QtWidgets.QMessageBox.Yes:
            return
        if not p.profile.um_per_px:
            return QtWidgets.QMessageBox.warning(self, "Scale needed", "Type the scale (µm per pixel) in Retina details first.")
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Parent folder for the Retistruct / RetinaMap folder", os.path.dirname(p.folder))
        if not d:
            return
        out = os.path.join(d, "RetinaMap_" + (p.profile.name or "retina"))
        try:
            cols = {c["name"]: c.get("colour") for c in p.profile.counts}
            names = [c["name"] for c in p.profile.counts] or (list(p.cells.counts()) if len(p.cells) else [])
            I.to_retistruct(p.profile, p.geometry, p.cells, out, counts=names, colours=cols)
        except Exception as e:
            return D.show_error(self, "Could not export", e)
        QtWidgets.QMessageBox.information(self, "Exported", "Wrote %s.\nOpen it in RetinaMap 1.27 to reconstruct." % out)

    def speed_report(self):
        it = self.view.picture
        if it is None:
            return QtWidgets.QMessageBox.information(self, "Picture speed", "No picture open.")
        QtWidgets.QMessageBox.information(
            self, "Picture speed", "Last redraw: %.1f ms at zoom level %s.\nTiles in memory: %d (%.0f MB).\n"
            "Picture: %d × %d px, %d channel(s), %d zoom levels." % (
                it.stats.get("ms", 0), it.stats.get("level", "?"), len(it.cache), it.cache_bytes / 1e6,
                it.W, it.H, len(it.channels), it.nlev))

    def eventFilter(self, obj, e):
        """Hotkeys (H, Z, T, Space, 1/2/3 ...) work wherever the mouse is, without clicking in the
        picture first, unless a text box has the keyboard."""
        t = e.type()
        if t not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            return False
        if QtWidgets.QApplication.activeModalWidget() is not None:
            return False
        fw = QtWidgets.QApplication.focusWidget()
        if fw is None or fw.window() is not self:
            return False
        if fw is self.view or fw is self.view.viewport():
            return False
        if isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit)):
            return False
        if isinstance(fw, QtWidgets.QComboBox) and fw.isEditable():
            return False
        if e.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier | QtCore.Qt.AltModifier):
            return False
        if obj is not fw or not self.view.isVisible():
            return False
        k = e.key()
        hot = (e.text() and (e.text().isalnum() or e.text() in "[]+-=")) or k in (
            QtCore.Qt.Key_Space, QtCore.Qt.Key_Left, QtCore.Qt.Key_Right, QtCore.Qt.Key_Escape,
            QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Backspace)
        if not hot:
            return False
        if t == QtCore.QEvent.KeyPress:
            self.view.keyPressEvent(e)
        else:
            self.view.keyReleaseEvent(e)
        return True

    def closeEvent(self, e):
        if self.jobs.busy and QtWidgets.QMessageBox.question(self, "Close", "A step is still running. Close anyway?") != QtWidgets.QMessageBox.Yes:
            e.ignore()
            return
        self.count.close_count()
        if self.project and self.dirty:
            self.save()
        self.jobs.wait(3000)
        e.accept()
