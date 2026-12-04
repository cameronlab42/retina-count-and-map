"""Step 6: an experiment. Many retinas with group labels (e.g. light pulse vs dark), one count, analysed together:
every retina's map on one colour scale, group means, the difference between two groups with a corrected
test at every point of the eye, eccentricity and axis profiles, and tables for R or Prism."""
from __future__ import annotations

import math
import os

import matplotlib
import numpy as np
from PySide6 import QtCore, QtWidgets

# Saved SVG and PDF keep text as text (editable in Illustrator), not outlines
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42

from ..core import experiment as EX
from ..core import summary as S
from .controls import Controls, scroll_panel
from .mapctx import save_figure
from .plot import Plot

GROUP_COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
VIEWS = (("small", "Every retina (same colour scale)"), ("means", "Group means"),
         ("diff", "Difference between two groups"), ("stats", "Test at every point (corrected)"),
         ("ecc", "Eccentricity profile"), ("dv", "Dorsal-ventral profile"), ("nt", "Nasal-temporal profile"),
         ("regions", "Regions per retina (quadrants, eccentricity)"))


# ====================================================================================== drawing
def _polar_panel(ax, xs, z, cmap, norm, title="", grid_step=30, labels=True, nt=True, label_size=10,
                 sig=None, rim_deg=None, grid_col="#666", nasal_right=True, title_size=None):
    import matplotlib.patches as mp
    ext = [xs[0], xs[-1], xs[0], xs[-1]]
    im = ax.imshow(np.ma.masked_invalid(z.T), origin="lower", extent=ext, cmap=cmap, norm=norm,
                   interpolation="bilinear")
    R = xs[-1]
    ax.add_patch(mp.Circle((0, 0), R, fill=False, lw=1.0, color="black"))
    if grid_step:
        for d in np.arange(grid_step, 181, grid_step):
            r = EX.rho_of_deg(d)
            if r < R * 0.999:
                ax.add_patch(mp.Circle((0, 0), r, fill=False, lw=0.5, color=grid_col, alpha=0.6))
        for a in range(0, 360, 45):
            ax.plot([0, R * math.cos(math.radians(a))], [0, R * math.sin(math.radians(a))], lw=0.4, color=grid_col,
                    alpha=0.5)
    if rim_deg:
        ax.add_patch(mp.Circle((0, 0), EX.rho_of_deg(rim_deg), fill=False, lw=0.8, ls=":", color="#333"))
    if sig is not None and np.any(sig):
        ax.contour(xs, xs, sig.T.astype(float), levels=[0.5], colors="black", linewidths=1.6)
    if labels:
        o = R * 1.09
        ax.text(0, o, "D", ha="center", va="bottom", fontsize=label_size, fontweight="bold")
        ax.text(0, -o, "V", ha="center", va="top", fontsize=label_size, fontweight="bold")
        if nt:
            n, t = ("N", "T") if nasal_right else ("T", "N")
            ax.text(o, 0, n, ha="left", va="center", fontsize=label_size, fontweight="bold")
            ax.text(-o, 0, t, ha="right", va="center", fontsize=label_size, fontweight="bold")
    ax.set_xlim(-R * 1.22, R * 1.22)
    ax.set_ylim(-R * 1.22, R * 1.22)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ts = title_size or label_size
        ax.set_title(title, fontsize=ts, pad=label_size * (2.0 if labels else 0.6))
    return im


class ExperimentStep(QtWidgets.QWidget):
    openRetina = QtCore.Signal(str)     # folder of a retina to open in steps 1 to 5

    def __init__(self, jobs, settings):
        super().__init__()
        self.jobs = jobs
        self.qs = settings
        self.exp = None
        self.data = {}           # folder -> RetinaData
        self.data_gen = 0        # goes up whenever retinas are read again: part of the maps' key
        self.res = None
        self.res_key = None
        self.test = None
        self.test_key = None
        self.rows = None         # summary rows
        self.tests = None
        self._busy = False
        self.plot = Plot()

        # ------------------------------------------------ retina table
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(6, 6, 6, 0)
        self.title = QtWidgets.QLabel("<b>No experiment open</b>")
        self.title.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        tl.addWidget(self.title)
        for buttons in (
                (("New…", self.new, "Start a new experiment file"),
                 ("Open…", self.open_dialog, "Open an experiment file"),
                 ("Save", self.save, "Save the experiment file"),
                 ("Reload", self.reload, "Open every retina again (after you change one in steps 1 to 5)"),
                 ("Open selected retina", self.open_selected, "Open the selected retina in steps 1 to 5 "
                                                             "(or double-click its row). Come back with step 6.")),
                (("Add retinas…", self.add_dialog, "Add retina folders one by one"),
                 ("Add a folder…", self.add_tree, "Add every retina folder inside a folder"),
                 ("Set group…", self.set_group, "Type one group name for all the selected retinas"),
                 ("Flip N/T", self.flip_selected, "Swap nasal and temporal for the selected retinas"),
                 ("Remove", self.remove_selected, "Take the selected retinas out of the experiment "
                                                  "(their folders are not touched)"))):
            bar = QtWidgets.QHBoxLayout()
            bar.setSpacing(4)
            for text, fn, tip in buttons:
                b = QtWidgets.QPushButton(text)
                b.setToolTip(tip)
                b.setSizePolicy(QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Fixed)
                b.clicked.connect(lambda *_, fn=fn: fn())
                bar.addWidget(b)
            bar.addStretch(1)
            tl.addLayout(bar)
        self.table = QtWidgets.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Use", "Retina", "Group", "Eye", "Flip N/T", "Reconstruction",
                                              "Count used", "Folder"])
        self.table.horizontalHeaderItem(4).setToolTip(
            "Tick to swap nasal and temporal for this retina, for example when its eye is labelled wrongly. "
            "You can also correct the eye in step 1.")
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(7, QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemChanged.connect(self._item_changed)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        tl.addWidget(self.table)
        self.table_note = QtWidgets.QLabel("Groups: type in the Group column, or select rows and press Set group. "
                                           "Double-click a retina's name to open it.")
        self.table_note.setToolTip("Type each retina's group in the Group column (for example dark, light, ND0), or "
                                   "select several rows and press Set group. Tick Flip N/T for a retina whose nasal "
                                   "and temporal are the wrong way round. Retinas that are not reconstructed are "
                                   "left out.")
        self.table_note.setStyleSheet("color:#5f6b73")
        self.table_note.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        tl.addWidget(self.table_note)

        # ------------------------------------------------ controls
        c = self.c = Controls("")
        c.changed.connect(self._changed)
        c.sec("1. What to map")
        self.count = c.combo("count", "Count", [], "", compute=True)
        c.radio("method", "strain", (("strain", "Density on the eye, strain-corrected (recommended)"),
                                     ("sphere", "Density on the eye, uncorrected")), compute=True)
        c.slider("bw", "Smoothing width (µm)", 50, 1000, 300, 10, compute=True)
        c.slider("rim", "Exclude outer rim (µm)", 0, 300, 75, 5, compute=True)
        c.slider("grid", "Map resolution (points across)", 60, 200, 120, 10, compute=True)
        c.check("relative", "Relative to each retina's own mean (100 = its mean): compares the pattern, not the "
                "number of cells", False, compute=True)
        c.check("mirror", "Put left eyes in the right-eye layout (nasal on the right) so both eyes pool", True,
                compute=True)
        c.sec("2. View")
        c.radio("view", "small", VIEWS)
        c.sec("Every retina: what each panel shows")
        c.radio("space", "polar", (("polar", "Reconstructed eye (polar map)"),
                                   ("flat", "Wholemount (flat-mount), dorsal up, all at the same scale")))
        c.radio("panel", "heat", (("heat", "Heatmap"), ("heatcells", "Heatmap with the cells on top"),
                                  ("cells", "Cells on the grid (no heatmap)"),
                                  ("cellsheat", "Cells coloured by density (heatmap colours)")))
        c.combo("pt_col", "Cell colour", ["black", "white", "red", "magenta", "cyan", "lime", "yellow", "orange",
                                          "blue", "grey", "group colour"], "black")
        c.slider("pt_size", "Cell marker size", 0.5, 12, 2.5, 0.5)
        c.slider("pt_alpha", "Cell opacity", 0.1, 1, 0.9, 0.05)
        c.check("pt_edge", "Thin white edge round each cell", False)
        c.note("More cell groups on top (cells views): each in its own colour, matched by name in every retina.")
        self.extra = []
        for k, col in ((2, "cyan"), (3, "magenta"), (4, "lime")):
            self.extra.append(c.combo("count%d" % k, "Also show cells of", ["(none)"], "(none)"))
            c.combo("pt_col%d" % k, "  in colour", ["black", "white", "red", "magenta", "cyan", "lime", "yellow", "orange", "blue", "grey"], col)
        c.check("legend", "Legend of cell groups", True)
        c.sec("Every retina: layout and titles")
        c.radio("layout", "auto", (("auto", "Grid that fills the figure"), ("row", "All in one row"),
                                   ("col", "All in one column"), ("cols", "Set the number of columns")))
        c.slider("ncol", "Columns", 1, 12, 4, 1)
        c.radio("ptitle", "group", (("group", "Title: group"), ("name", "Title: retina name"),
                                    ("both", "Title: group and retina name"), ("none", "No titles")))
        c.slider("title_fs", "Panel title size", 5, 30, 10, 1)
        self.ga = c.combo("ga", "Group A", [], "", compute=False)
        self.gb = c.combo("gb", "Group B (A minus B)", [], "", compute=False)
        c.radio("diffmode", "abs", (("abs", "Difference in cells/mm²"), ("pct", "Difference as % of group B")))
        c.slider("min_n", "Group means: show points covered by at least this many retinas", 1, 20, 2, 1)
        c.slider("n_perm", "Permutations for the test", 100, 20000, 5000, 100)
        c.check("each", "Profiles: also draw each retina (thin lines)", True)
        c.sec("3. Look")
        c.combo("lut", "Colour table", ["viridis", "magma", "inferno", "plasma", "cividis", "turbo", "jet",
                                        "hot", "Greys_r"], "viridis")
        c.radio("scale", "auto", (("auto", "Colour range: lowest to highest of all maps shown"),
                                  ("pct", "Colour range: 1st to 99th percentile"), ("manual", "Manual")))
        c.entry("vmin", "Manual min", "")
        c.entry("vmax", "Manual max", "")
        c.combo("dlut", "Difference colours", ["RdBu_r", "coolwarm", "PuOr_r", "BrBG", "seismic"], "RdBu_r")
        c.combo("gstep", "Grid every (° from the pole)", ["0", "15", "30", "45"], "30")
        c.combo("font", "Font (all text)", ["Arial", "Helvetica", "Calibri", "Times New Roman", "Georgia",
                                            "Verdana", "Courier New", "DejaVu Sans"], "Arial")
        c.check("labels", "D / V / N / T labels", True)
        c.slider("label_size", "Label size", 6, 24, 10, 1)
        c.entry("title", "Title", "")
        c.slider("w", "Figure width (in)", 4, 24, 12, 0.5)
        c.slider("h", "Figure height (in)", 3, 20, 8, 0.5)
        c.slider("dpi", "Figure resolution (dpi)", 100, 600, 300, 50)
        c.sec("4. Results")
        self.out = c.label("")
        c.note("The retina is the unit: each retina counts once in every test. The point-by-point test permutes the "
               "retinas' group labels and compares each point's Welch t with the largest |t| anywhere on the map, "
               "so p is corrected for testing the whole eye (Nichols & Holmes 2002). With few retinas the "
               "smallest possible p is large: 3 against 3 cannot go below 0.1.")
        c.sec("5. Save")
        c.buttons([("Figure PNG…", lambda: self.save_fig("png")), ("PDF…", lambda: self.save_fig("pdf")),
                   ("SVG…", lambda: self.save_fig("svg"))])
        c.button("Save tables (summary, tests, cells)…", self.save_tables)
        c.button("Save everything into the experiment's results folder", self.save_all, primary=True)
        c.end()
        c.lay.addStretch()

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(top)
        right.addWidget(self.plot)
        right.setSizes([300, 560])
        right.setChildrenCollapsible(False)
        self.table.setMinimumHeight(110)
        split = QtWidgets.QSplitter()
        split.addWidget(right)
        split.addWidget(scroll_panel(c, 410))
        split.setStretchFactor(0, 1)
        split.setSizes([880, 420])
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self._show_table()
        self.plot.message("File ▸ New experiment, or open one, then add retina folders.")

    # ================================================================== experiment file
    def _start(self):
        return os.path.dirname(self.exp.path) if self.exp and self.exp.path else (
            self.qs.value("last_dir", os.path.expanduser("~")))

    def new(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "New experiment", os.path.join(self._start(), "experiment.json"),
                                                     "Experiment (*.json)")
        if not p:
            return
        if not p.lower().endswith(".json"):
            p += ".json"
        e = EX.Experiment(p)
        e.name = os.path.splitext(os.path.basename(p))[0]
        e.save()
        self.set_experiment(e)

    def open_dialog(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open experiment", self._start(), "Experiment (*.json)")
        if p:
            self.open(p)

    def open(self, path):
        try:
            e = EX.Experiment.load(path)
        except Exception as ex:
            from .dialogs import show_error
            return show_error(self, "Could not open the experiment", ex)
        self.set_experiment(e)

    def set_experiment(self, e):
        self.exp = e
        self.qs.setValue("last_experiment", e.path)
        self.data = {}
        self.res = self.test = None
        self.res_key = self.test_key = None
        self.c.bind(e)
        self.reload()

    def save(self):
        if self.exp is None:
            return
        try:
            self.exp.save()
            self.window().statusBar().showMessage("Saved " + self.exp.path, 6000)
        except Exception as ex:
            from .dialogs import show_error
            show_error(self, "Could not save the experiment", ex)

    def _autosave(self):
        if self.exp is not None and self.exp.path:
            try:
                self.exp.save()
            except Exception:
                pass

    def showEvent(self, e):
        super().showEvent(e)
        if self.exp is None:
            last = self.qs.value("last_experiment", "")
            if last and os.path.exists(last):
                self.open(last)

    # ================================================================== retinas
    def add_dialog(self):
        if self.exp is None:
            self.new()
            if self.exp is None:
                return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Add a retina folder", self._start())
        if not d:
            return
        found = EX.find_retina_folders(d, 0) or EX.find_retina_folders(d)
        self._add(found)

    def add_tree(self):
        if self.exp is None:
            self.new()
            if self.exp is None:
                return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Add every retina folder in…", self._start())
        if d:
            self._add(EX.find_retina_folders(d))

    def _add(self, folders):
        if not folders:
            return QtWidgets.QMessageBox.information(self, "Add retinas", "No retina folders (with a retina.json) found there.")
        n = 0
        for f in folders:
            parent = os.path.basename(os.path.dirname(f))
            n += bool(self.exp.add(f, group=""))
        self._autosave()
        self.window().statusBar().showMessage("Added %d retina(s). Give each a group (Group column or Set group)."
                                              % n, 10000)
        self.reload()

    def _selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def open_selected(self):
        rows = self._selected_rows()
        if self.exp is None or not rows:
            return QtWidgets.QMessageBox.information(self, "Open a retina", "Select a retina in the table first.")
        self._open_row(rows[0])

    def _double_clicked(self, row, col):
        if col in (1, 3, 5, 7):          # the other columns are edited by clicking
            self._open_row(row)

    def _open_row(self, row):
        if self.exp is None or row >= len(self.exp.retinas):
            return
        f = self.exp.abs_folder(self.exp.retinas[row])
        if not os.path.exists(os.path.join(f, "retina.json")):
            return QtWidgets.QMessageBox.warning(self, "Open a retina", "This retina's folder is missing:\n%s" % f)
        self.openRetina.emit(f)

    def set_group(self):
        if self.exp is None:
            return
        rows = self._selected_rows()
        if not rows:
            return QtWidgets.QMessageBox.information(self, "Set group", "Select the retinas first (click a row; "
                                                     "Shift or Cmd/Ctrl-click for more).")
        old = self.exp.retinas[rows[0]]["group"]
        g, ok = QtWidgets.QInputDialog.getText(self, "Set group", "Group for the %d selected retina(s):" % len(rows),
                                               text=old)
        if not ok:
            return
        for i in rows:
            self.exp.retinas[i]["group"] = g.strip()
        self._after_edit()

    def flip_selected(self):
        if self.exp is None:
            return
        rows = self._selected_rows()
        if not rows:
            return QtWidgets.QMessageBox.information(self, "Flip N/T", "Select the retinas first.")
        on = not all(self.exp.retinas[i].get("flip") for i in rows)
        for i in rows:
            self.exp.retinas[i]["flip"] = on
        self._after_edit()

    def _after_edit(self):
        self._autosave()
        self._invalidate()
        self._show_table()
        self._fill_groups()
        self.update_view(True)

    def remove_selected(self):
        if self.exp is None:
            return
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.exp.retinas[r]
        self._autosave()
        self._invalidate()
        self._show_table()

    def reload(self, tries=0):
        """Open every retina (in the background) to see its counts, eye and reconstruction."""
        if self.exp is None:
            return self._show_table()
        folders = [self.exp.abs_folder(r) for r in self.exp.retinas]
        exp = self.exp

        def work(progress):
            out = {}
            for i, f in enumerate(folders):
                progress("Opening retina %d of %d" % (i + 1, len(folders)), i / max(1, len(folders)))
                try:
                    out[f] = EX.RetinaData(f)
                except Exception as ex:
                    out[f] = ex
            return out

        def done(d):
            if self.exp is not exp:         # another experiment was opened meanwhile
                return
            self.data = d
            self.data_gen += 1
            self._invalidate()
            self._show_table()
            self._fill_counts()
            self.update_view(True)
        if not self.jobs.run(work, done, "Opening the experiment's retinas…") and tries < 240:
            # another job is still running: try again shortly
            QtCore.QTimer.singleShot(500, lambda: self.reload(tries + 1) if self.exp is exp else None)

    def changed_folders(self):
        """Retina folders whose files changed on disk since they were opened here (or never opened)."""
        if self.exp is None:
            return []
        out = []
        for r in self.exp.retinas:
            f = self.exp.abs_folder(r)
            rd = self.data.get(f)
            if not isinstance(rd, EX.RetinaData):
                if os.path.exists(os.path.join(f, "retina.json")):
                    out.append(f)
            elif EX.folder_stamp(f) != rd.stamp:
                out.append(f)
        return out

    def refresh_changed(self, tries=0):
        """Open again only the retinas that changed on disk (called every time step 6 is shown)."""
        if self.exp is None:
            return
        folders = self.changed_folders()
        if not folders:
            return
        exp = self.exp

        def work(progress):
            out = {}
            for i, f in enumerate(folders):
                progress("Reading changed retina %d of %d" % (i + 1, len(folders)), i / max(1, len(folders)))
                try:
                    out[f] = EX.RetinaData(f)
                except Exception as ex:
                    out[f] = ex
            return out

        def done(d):
            if self.exp is not exp:
                return
            self.data.update(d)
            self.data_gen += 1
            self._invalidate()
            self._show_table()
            self._fill_counts()
            self.update_view(True)
            try:
                self.window().statusBar().showMessage("Updated %d changed retina(s)" % len(d), 6000)
            except Exception:
                pass
        if not self.jobs.run(work, done, "Reading changed retinas…") and tries < 120:
            # another job (e.g. a map from step 4) is still running: try again shortly
            QtCore.QTimer.singleShot(500, lambda: self.refresh_changed(tries + 1))

    def _invalidate(self):
        self.res = self.test = None
        self.res_key = self.test_key = None

    def _show_table(self):
        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        e = self.exp
        self.title.setText("<b>%s</b> &nbsp; <span style='color:#5f6b73'>%s</span>" % (
            (e.name or "Experiment"), e.path) if e else "<b>No experiment open</b>")
        if e is None:
            t.blockSignals(False)
            return
        want = self.c.get("count")
        for i, r in enumerate(e.retinas):
            t.insertRow(i)
            f = e.abs_folder(r)
            rd = self.data.get(f)
            use = QtWidgets.QTableWidgetItem()
            use.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            use.setCheckState(QtCore.Qt.Checked if r["include"] else QtCore.Qt.Unchecked)
            t.setItem(i, 0, use)
            name = rd.name if isinstance(rd, EX.RetinaData) else os.path.basename(f)
            fl = QtWidgets.QTableWidgetItem()
            fl.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            fl.setCheckState(QtCore.Qt.Checked if r.get("flip") else QtCore.Qt.Unchecked)
            fl.setToolTip(self.table.horizontalHeaderItem(4).toolTip())
            t.setItem(i, 4, fl)
            for col, text in ((1, name), (3, rd.eye if isinstance(rd, EX.RetinaData) else ""),
                              (5, rd.status if isinstance(rd, EX.RetinaData) else ("missing" if not os.path.exists(f)
                                                                                    else ("…" if rd is None else "error"))),
                              (7, r["folder"])):
                it = QtWidgets.QTableWidgetItem(text)
                it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                if col == 5 and text not in ("ok", "…"):
                    it.setForeground(QtCore.Qt.darkRed if text != "out of date" else QtCore.Qt.darkYellow)
                t.setItem(i, col, it)
            g = QtWidgets.QTableWidgetItem(r["group"])
            t.setItem(i, 2, g)
            cb = QtWidgets.QComboBox()
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(12)
            avail = rd.counts() if isinstance(rd, EX.RetinaData) else []
            auto = EX.match_count(want, avail) if want else None
            cb.addItem("auto: %s" % (auto or "none matches"), "")
            for a in avail:
                cb.addItem(a, a)
            ch = r["counts"].get(want, "") if want else ""
            k = cb.findData(ch)
            cb.setCurrentIndex(max(0, k))
            cb.currentIndexChanged.connect(lambda *_, i=i, cb=cb: self._count_chosen(i, cb))
            t.setCellWidget(i, 6, cb)
        t.blockSignals(False)

    def _item_changed(self, it):
        e = self.exp
        if e is None or it.row() >= len(e.retinas):
            return
        r = e.retinas[it.row()]
        if it.column() == 0:
            r["include"] = it.checkState() == QtCore.Qt.Checked
        elif it.column() == 2:
            r["group"] = it.text().strip()
        elif it.column() == 4:
            r["flip"] = it.checkState() == QtCore.Qt.Checked
        else:
            return
        self._autosave()
        self._invalidate()
        self._fill_groups()
        self.update_view(True)

    def _count_chosen(self, i, cb):
        want = self.c.get("count")
        if not want or self.exp is None:
            return
        v = cb.currentData()
        if v:
            self.exp.retinas[i]["counts"][want] = v
        else:
            self.exp.retinas[i]["counts"].pop(want, None)
        self._autosave()
        self._invalidate()
        self.update_view(True)

    def _fill_counts(self):
        names = []
        for rd in self.data.values():
            if isinstance(rd, EX.RetinaData):
                for n in rd.counts():
                    if EX._norm(n) not in [EX._norm(x) for x in names]:
                        names.append(n)
        cur = self.c.get("count")
        self.count.blockSignals(True)
        self.count.clear()
        for n in names:
            self.count.addItem(n, n)
        k = self.count.findData(cur)
        self.count.setCurrentIndex(k if k >= 0 else (0 if names else -1))
        self.count.blockSignals(False)
        if self.count.currentData() and self.count.currentData() != cur:
            self.c.set("count", self.count.currentData())
        for k, combo in enumerate(self.extra, start=2):
            cur = self.c.get("count%d" % k) or "(none)"
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(none)", "(none)")
            for n in names:
                combo.addItem(n, n)
            i = combo.findData(cur)
            combo.setCurrentIndex(i if i >= 0 else 0)
            combo.blockSignals(False)
        self._fill_groups()

    def _fill_groups(self):
        gs = self.exp.groups() if self.exp else []
        for combo, name, k in ((self.ga, "ga", 1), (self.gb, "gb", 0)):
            cur = self.c.get(name)
            combo.blockSignals(True)
            combo.clear()
            for g in gs:
                combo.addItem(g or "(no group)", g)
            i = combo.findData(cur)
            if i < 0 and gs:
                i = min(k, len(gs) - 1) if len(gs) > 1 else 0
            combo.setCurrentIndex(i)
            combo.blockSignals(False)
            if gs and combo.currentData() != cur:
                self.c.set(name, combo.currentData())

    # ================================================================== analysis
    def _changed(self, name, recompute):
        if name == "layout":
            self.c.enable("ncol", self.c.get("layout") == "cols")
        if name == "count":
            self._show_table()
        if recompute:
            self._invalidate()
        if name in ("ga", "gb", "n_perm"):
            self.test = None
            self.test_key = None
        self.update_view(recompute)

    def _key(self):
        c = self.c
        return (self.data_gen, c.get("count"), c.get("method"), int(c.num("bw", 300)), int(c.num("rim", 75)), int(c.num("grid", 120)),
                bool(c.get("relative")), bool(c.get("mirror")),
                tuple((r["folder"], r["group"], r["include"], bool(r.get("flip")), tuple(sorted(r["counts"].items()))) for r in self.exp.retinas))

    def _compute(self):
        if self._busy or self.exp is None or not self.c.get("count"):
            return
        k = self._key()
        c = self.c
        e = self.exp
        data = {f: d for f, d in self.data.items() if isinstance(d, EX.RetinaData)}
        self._busy = True

        def work(progress):
            res = EX.analyse(e, c.get("count"), data, c.get("method"), int(c.num("bw", 300)), int(c.num("rim", 75)),
                             int(c.num("grid", 120)), bool(c.get("relative")), bool(c.get("mirror")), progress)
            rows = EX.summary_rows(e, c.get("count"), data)
            return res, rows, EX.scalar_tests(rows, "group") if rows else []

        def done(r):
            self._busy = False
            self.res, self.rows, self.tests = r
            self.res_key = k
            self.update_view()

        def failed(ex):
            self._busy = False
            self.plot.message("The maps could not be made:\n%s" % ex)
        if not self.jobs.run(work, done, "Experiment maps…", on_error=failed):
            self._busy = False

    def _run_test(self):
        if self._busy or self.res is None:
            return
        ga, gb = self.c.get("ga"), self.c.get("gb")
        k = (self.res_key, ga, gb, int(self.c.num("n_perm", 5000)))
        res = self.res
        self._busy = True

        def work(progress):
            progress("Permutation test…", 0.1)
            return EX.group_test(res, ga, gb, int(self.c.num("n_perm", 5000)))

        def done(t):
            self._busy = False
            self.test, self.test_key = t, k
            self.update_view()

        def failed(ex):
            self._busy = False
            self.plot.message("The test failed:\n%s" % ex)
        if not self.jobs.run(work, done, "Group test…", on_error=failed):
            self._busy = False

    def _need_test(self):
        k = (self.res_key, self.c.get("ga"), self.c.get("gb"), int(self.c.num("n_perm", 5000)))
        return self.test is None or self.test_key != k

    def update_view(self, recompute=False):
        if not self.isVisible():
            return
        if self.exp is None:
            return self.plot.message("File ▸ New experiment (or the buttons above), then add retina folders.")
        if not self.exp.retinas:
            return self.plot.message("Add retina folders with the buttons above.")
        if not self.c.get("count"):
            return self.plot.message("No counts found in these retinas.")
        if self.res is None or self.res_key != self._key():
            self.plot.message("Making the maps…")
            return self._compute()
        if not self.res.maps:
            return self.plot.message("No retina could be mapped:\n" + "\n".join("%s: %s" % s for s in self.res.skipped))
        view = self.c.get("view")
        if view in ("diff", "stats") and self._need_test():
            self.plot.message("Testing every point…")
            return self._run_test()
        fig = self.plot.fig
        fig.clear()
        try:
            self.draw_into(fig, view)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            return self.plot.message("Could not draw:\n%s" % ex)
        self.plot.draw()
        self._report()

    # ================================================================== figures
    def _norm(self, arrays):
        from matplotlib.colors import Normalize
        c = self.c
        v = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays if a is not None] or [np.zeros(1)])
        if not len(v):
            v = np.zeros(1)
        if c.get("scale") == "manual" and c.num("vmin") is not None and c.num("vmax") is not None:
            return Normalize(c.num("vmin"), c.num("vmax"))
        if c.get("scale") == "pct":
            return Normalize(*np.percentile(v, [1, 99]))
        return Normalize(float(v.min()), float(v.max()))

    def _unit(self):
        return "% of the retina's mean" if self.res.settings.get("relative") else "cells/mm²"

    def _panel_kw(self):
        c = self.c
        lay = {m.get("layout", "Right") for m in self.res.maps}
        return dict(grid_step=int(c.num("gstep", 30) or 0), labels=c.get("labels"),
                    nt=len(lay) <= 1, nasal_right=(lay != {"Left"}), label_size=c.num("label_size", 10))

    def draw_into(self, fig, view=None):
        import matplotlib
        fam = self.c.get("font") or "Arial"
        with matplotlib.rc_context({"font.family": "sans-serif" if fam not in ("Times New Roman", "Georgia",
                                                                               "Courier New") else
                                    ("serif" if fam != "Courier New" else "monospace"),
                                    "font.sans-serif": [fam, "Helvetica", "Arial", "DejaVu Sans"],
                                    "font.serif": [fam, "Times New Roman", "DejaVu Serif"],
                                    "font.monospace": [fam, "DejaVu Sans Mono"],
                                    "svg.fonttype": "none", "pdf.fonttype": 42}):
            import logging
            logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
            self._draw_into(fig, view)

    def _draw_into(self, fig, view=None):
        view = view or self.c.get("view")
        res = self.res
        c = self.c
        title = c.get("title") or ""
        kw = self._panel_kw()
        if view == "small":
            self._draw_small(fig, kw)
        elif view == "means":
            groups = res.groups()
            mn = int(c.num("min_n", 2))
            mus = [res.mean(g, mn) for g in groups]
            norm = self._norm([m for m, _ in mus])
            axs = fig.subplots(1, len(groups), squeeze=False)[0]
            for ax, g, (mu, n) in zip(axs, groups, mus):
                k = sum(1 for m in res.maps if m["group"] == g)
                im = _polar_panel(ax, res.xs, mu, c.get("lut"), norm, "%s (n = %d retinas)" % (g or "(no group)", k), **kw)
            fig.colorbar(im, ax=list(axs), shrink=0.6, label="mean " + self._unit())
        elif view in ("diff", "stats"):
            t = self.test
            ax = fig.add_subplot(111)
            if t is None or t.get("diff") is None:
                ax.axis("off")
                ax.text(0.5, 0.5, "Choose two groups.", ha="center", transform=ax.transAxes)
                return
            from matplotlib.colors import TwoSlopeNorm
            sig = (t["p"] < 0.05) if t.get("p") is not None else None
            if view == "diff":
                z = t["pct"] if c.get("diffmode") == "pct" else t["diff"]
                lab = ("%% difference (%s − %s) / %s" % (t["ga"], t["gb"], t["gb"])) if c.get("diffmode") == "pct" else \
                    ("%s − %s (%s)" % (t["ga"], t["gb"], self._unit()))
            else:
                z = t.get("t")
                lab = "Welch t (%s − %s)" % (t["ga"], t["gb"])
                if z is None:
                    z = t["diff"] * np.nan
            v = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1.0
            norm = TwoSlopeNorm(0, -v or -1, v or 1)
            im = _polar_panel(ax, res.xs, z, c.get("dlut"), norm, title or "%s vs %s" % (t["ga"], t["gb"]), sig=sig, **kw)
            fig.colorbar(im, ax=ax, shrink=0.7, label=lab)
            if sig is not None:
                fig.text(0.5, 0.02, "Black outline: p < 0.05 corrected for the whole eye (%d permutations%s)."
                         % (t["n_perm"], ", all" if t.get("exact") else ""), ha="center", fontsize=9)
        elif view in ("ecc", "dv", "nt"):
            self._draw_profile(fig, view)
        elif view == "regions":
            self._draw_regions(fig)
        if title and view in ("small", "means", "ecc", "dv", "nt", "regions"):
            fig.suptitle(title)

    def _flat_of(self, m):
        """Wholemount panel data for one map entry (cached in memory and on disk)."""
        c = self.c
        rd = self.data.get(m["folder"])
        if not isinstance(rd, EX.RetinaData) or rd.rec is None:
            return None
        st = self.res.settings
        key = (m["folder"], self.data_gen, m["count"], bool(m.get("mirror")), st.get("bw"), st.get("rim"), st.get("grid"))
        if not hasattr(self, "_flat_cache") or self._flat_cache_gen != (self.data_gen, self.res_key):
            self._flat_cache, self._flat_cache_gen = {}, (self.data_gen, self.res_key)
        if key not in self._flat_cache:
            try:
                cache = os.path.join(self.exp.folder, "experiment_cache") if self.exp else None
                self._flat_cache[key] = EX.flat_panel(rd, m["count"], bool(m.get("mirror")), int(st.get("bw", 300)),
                                                      int(st.get("rim", 75)), int(st.get("grid", 120)), cache)
            except Exception as ex:
                print("wholemount of %s failed: %s" % (m["name"], ex))
                self._flat_cache[key] = None
        return self._flat_cache[key]

    def _panel_title(self, m, width):
        import textwrap
        mode = self.c.get("ptitle") or "group"
        grp = (m["group"] or "(no group)") + ("  ↔" if m.get("flip") else "")
        name = "\n".join(textwrap.wrap(textwrap.shorten(m["name"], width=width * 2, placeholder="…"), width)[:2])
        return {"group": grp, "name": name, "both": grp + "\n" + name, "none": ""}.get(mode, grp)

    def _grid_shape(self, n, W, H, aspect=1.45):
        lay = self.c.get("layout") or "auto"
        if lay == "row":
            return 1, n
        if lay == "col":
            return n, 1
        if lay == "cols":
            nc = max(1, min(n, int(self.c.num("ncol", 4))))
            return int(math.ceil(n / nc)), nc
        best = None
        for nc in range(1, n + 1):
            nr = int(math.ceil(n / nc))
            size = min(W * 0.88 / nc, H * 0.95 / (nr * aspect))
            if best is None or size > best[0] + 1e-9:
                best = (size, nc, nr)
        return best[2], best[1]

    def _draw_small(self, fig, kw):
        """Every retina in a grid (or one row / one column), ordered by group, one shared colour scale. Each
        panel: heatmap, heatmap + cells, cells only or cells coloured by density; polar map or wholemount."""
        from matplotlib.cm import ScalarMappable
        import matplotlib.patches as mp
        from retinamap.density import density_at_points
        res, c = self.res, self.c
        groups = res.groups()
        maps = [m for g in groups for m in res.maps if m["group"] == g]
        n = len(maps)
        flat = c.get("space") == "flat"
        panel = c.get("panel") or "heat"
        show_heat = panel in ("heat", "heatcells")
        show_cells = panel != "heat"
        cells_by_d = panel == "cellsheat"
        W, H = fig.get_size_inches()
        mode = c.get("ptitle") or "group"
        nlines = {"none": 0, "group": 1, "name": 2, "both": 3}.get(mode, 1)
        nrow, ncol = self._grid_shape(n, W, H, 1.15 + 0.12 * nlines)
        cell_in = min(W * 0.88 / ncol, H * 0.95 / (nrow * (1.15 + 0.12 * nlines)))
        flats = [self._flat_of(m) for m in maps] if flat else [None] * n
        zs = [(f["z"] if f is not None else None) for f in flats] if flat else [m["z"] for m in maps]
        norm = self._norm(zs)
        cmap = c.get("lut")
        ls = max(5.0, min(float(c.num("label_size", 10)), cell_in * 6))
        tfs = float(c.num("title_fs", 10))
        kw = dict(kw, label_size=ls)
        title_in = (nlines * tfs * 1.25 + (ls * 2.0 if c.get("labels") else 4)) / 72 if nlines else (ls * 1.6 / 72)
        top = 1 - (title_in + (0.35 if c.get("title") else 0.05)) / H
        show_cb = show_heat or cells_by_d
        gs = fig.add_gridspec(nrow, ncol + (1 if show_cb else 0),
                              width_ratios=[1] * ncol + ([0.05] if show_cb else []), wspace=0.12,
                              hspace=max(0.15, title_in / max(cell_in, 0.1) * 1.1),
                              left=0.01, right=0.93 if show_cb else 0.99, top=top,
                              bottom=0.04 + (0.05 if (show_cells and c.get("legend")) else 0))
        width = max(10, int(cell_in * 14))
        gcol = {g: GROUP_COLOURS[k % len(GROUP_COLOURS)] for k, g in enumerate(groups)}
        extras = []
        if show_cells:
            for k in (2, 3, 4):
                nm = c.get("count%d" % k)
                if nm and nm != "(none)" and EX._norm(nm) != EX._norm(c.get("count") or ""):
                    extras.append((nm, c.get("pt_col%d" % k) or "cyan"))
        lim = None
        if flat:
            ext = [np.abs(f["outline"]).max() for f in flats if f is not None]
            lim = (max(ext) if ext else 1.0) * 1.08
        for k in range(nrow * ncol):
            ax = fig.add_subplot(gs[k // ncol, k % ncol])
            if k >= n:
                ax.axis("off")
                continue
            m = maps[k]
            title = self._panel_title(m, width)
            pc = gcol.get(m["group"], "black") if c.get("pt_col") == "group colour" else (c.get("pt_col") or "black")
            nasal_right = m.get("layout", "Right") == "Right"
            if flat:
                f = flats[k]
                if f is None:
                    ax.axis("off")
                    ax.text(0.5, 0.5, "no wholemount", ha="center", va="center", transform=ax.transAxes)
                    continue
                O = f["outline"]
                if show_heat:
                    xs, ys = f["x"], f["y"]
                    h = float(f["h"])
                    ax.imshow(np.ma.masked_invalid(f["z"].T), origin="lower", cmap=cmap, norm=norm,
                              extent=[xs[0] - h / 2, xs[-1] + h / 2, ys[0] - h / 2, ys[-1] + h / 2],
                              interpolation="bilinear")
                else:
                    ax.fill(O[:, 0], O[:, 1], color="#000000", alpha=0.04, lw=0)
                ax.plot(np.r_[O[:, 0], O[:1, 0]], np.r_[O[:, 1], O[:1, 1]], color="black", lw=1.0)
                if show_cells and len(f["allpts"]):
                    x, y = f["allpts"][:, 0], f["allpts"][:, 1]
                    self._scatter(ax, x, y, pc, cmap, norm, f if cells_by_d else None)
                if show_cells:
                    rd = self.data.get(m["folder"])
                    for name, col in extras if isinstance(rd, EX.RetinaData) else []:
                        rc = EX.match_count(name, rd.counts())
                        if rc:
                            P = EX.flat_cells(rd, rc, bool(m.get("mirror")))
                            if len(P):
                                self._scatter(ax, P[:, 0], P[:, 1], col, cmap, norm)
                if c.get("labels"):
                    gap = 0.04 * lim
                    ax.text(0, O[:, 1].max() + gap, "D", ha="center", va="bottom", fontsize=ls, fontweight="bold")
                    ax.text(0, O[:, 1].min() - gap, "V", ha="center", va="top", fontsize=ls, fontweight="bold")
                    nn, tt = ("N", "T") if nasal_right else ("T", "N")
                    ax.text(O[:, 0].max() + gap, 0, nn, ha="left", va="center", fontsize=ls, fontweight="bold")
                    ax.text(O[:, 0].min() - gap, 0, tt, ha="right", va="center", fontsize=ls, fontweight="bold")
                ax.set_xlim(-lim * 1.12, lim * 1.12)
                ax.set_ylim(-lim * 1.12, lim * 1.12)
                ax.set_aspect("equal")
                ax.axis("off")
                if title:
                    ax.set_title(title, fontsize=tfs, pad=ls * (1.6 if c.get("labels") else 0.4))
            else:
                z = m["z"] if show_heat else m["z"] * np.nan
                _polar_panel(ax, res.xs, z, cmap, norm, "", **dict(kw, nasal_right=nasal_right, nt=True))
                if not show_heat:
                    rr = EX.rho_of_deg(m.get("rim_deg") or 90)
                    ax.add_patch(mp.Circle((0, 0), min(rr, res.xs[-1]), color="#000000", alpha=0.04, lw=0))
                if show_cells:
                    rd = self.data.get(m["folder"])
                    if isinstance(rd, EX.RetinaData) and rd.rec is not None:
                        x, y = EX.cells_on_panel(rd, m["count"], bool(m.get("mirror")))
                        dm = dict(x=res.xs, y=res.xs, z=m["z"]) if cells_by_d else None
                        self._scatter(ax, x, y, pc, cmap, norm, dm)
                        for name, col in extras:
                            rc = EX.match_count(name, rd.counts())
                            if rc:
                                ex, ey = EX.cells_on_panel(rd, rc, bool(m.get("mirror")))
                                self._scatter(ax, ex, ey, col, cmap, norm)
                if title:
                    ax.set_title(title, fontsize=tfs, pad=ls * (2.0 if c.get("labels") else 0.6))
        if show_cb:
            cax = fig.add_subplot(gs[:, ncol])
            pos = cax.get_position()
            cax.set_position([pos.x0, pos.y0 + pos.height * 0.2, pos.width, pos.height * 0.6])
            sm = ScalarMappable(norm=norm, cmap=cmap)
            fig.colorbar(sm, cax=cax, label=self._unit() + (" (wholemount)" if flat else ""))
        if show_cells and c.get("legend") and (extras or not cells_by_d):
            from matplotlib.lines import Line2D
            ms = max(4.0, float(c.num("pt_size", 2.5)) * 1.6)
            first = [] if cells_by_d else [(c.get("count") or "cells",
                                            "#888888" if c.get("pt_col") == "group colour" else (c.get("pt_col") or "black"))]
            hs = [Line2D([], [], ls="", marker="o", ms=ms, mfc=col, mec="#555555" if col == "white" else col, label=nm)
                  for nm, col in first + extras]
            fig.legend(handles=hs, loc="lower center", ncol=min(len(hs), 4), frameon=False,
                       fontsize=max(6.0, ls), bbox_to_anchor=(0.5, 0.0))
        if any(m.get("flip") for m in maps) and mode in ("group", "both"):
            fig.text(0.01, 0.005, "↔ nasal-temporal flipped for that retina", fontsize=max(6, ls * 0.8),
                     color="#5f6b73", va="bottom")

    def _scatter(self, ax, x, y, colour, cmap, norm, dm=None):
        from retinamap.density import density_at_points
        c = self.c
        s = float(c.num("pt_size", 2.5)) ** 2
        a = float(c.num("pt_alpha", 0.9))
        edge = dict(edgecolors="white", linewidths=0.4) if c.get("pt_edge") else dict(linewidths=0)
        if dm is not None and len(x):
            d = density_at_points(dm, x, y)
            o = np.argsort(np.nan_to_num(d, nan=-1))
            ax.scatter(np.asarray(x)[o], np.asarray(y)[o], s=s, c=d[o], cmap=cmap, norm=norm, alpha=a, **edge)
        else:
            ax.scatter(x, y, s=s, c=colour, alpha=a, **edge)

    def _profile_of(self, z, view):
        if view == "ecc":
            return EX.ecc_profile(self.res, z)
        return EX.axis_profile(self.res, z, view)

    def _draw_profile(self, fig, view):
        res = self.res
        ax = fig.add_subplot(111)
        for k, g in enumerate(res.groups()):
            col = GROUP_COLOURS[k % len(GROUP_COLOURS)]
            curves = []
            for m in res.maps:
                if m["group"] != g:
                    continue
                x, y = self._profile_of(m["z"], view)
                curves.append((x, y))
                if self.c.get("each"):
                    ax.plot(x, y, color=col, lw=0.6, alpha=0.35)
            if not curves:
                continue
            L = max(len(x) for x, _ in curves)
            xs = max(curves, key=lambda cv: len(cv[0]))[0]
            Y = np.full((len(curves), L), np.nan)
            for i, (x, y) in enumerate(curves):
                idx = np.searchsorted(xs, x)
                Y[i, idx[idx < L]] = y[:len(idx[idx < L])]
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu = np.nanmean(Y, 0)
                n = np.sum(np.isfinite(Y), 0)
                se = np.nanstd(Y, 0, ddof=1) / np.sqrt(n)
            se[n < 2] = np.nan
            ax.plot(xs, mu, color=col, lw=2.2, label="%s (n = %d)" % (g or "(no group)", len(curves)))
            ax.fill_between(xs, mu - se, mu + se, color=col, alpha=0.2, lw=0)
        ax.set_ylabel(self._unit())
        ax.set_xlabel({"ecc": "Angle from the optic pole (°)",
                       "dv": "Ventral (−)  ←  angle from the pole (°)  →  dorsal (+)",
                       "nt": "Temporal (−)  ←  angle from the pole (°)  →  nasal (+)"}[view])
        if view != "ecc":
            ax.axvline(0, color="#999", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        ax.set_title({"ecc": "Density against eccentricity (mean ± SEM across retinas)",
                      "dv": "Dorsal-ventral profile (±15° wedge round the axis; mean ± SEM)",
                      "nt": "Nasal-temporal profile (±15° wedge; right-eye layout; mean ± SEM)"}[view], fontsize=11)

    def _draw_regions(self, fig):
        rows = self.rows or []
        ax = fig.add_subplot(111)
        if not rows:
            ax.axis("off")
            return
        groups = []
        for r in rows:
            if r["group"] not in groups:
                groups.append(r["group"])
        keys = [(k, lab) for k, lab in EX.SCALARS if any(np.isfinite(r.get(k, np.nan)) for r in rows)]
        w = 0.8 / max(1, len(groups))
        rng = np.random.default_rng(0)
        for gi, g in enumerate(groups):
            col = GROUP_COLOURS[gi % len(GROUP_COLOURS)]
            for ki, (k, lab) in enumerate(keys):
                v = np.array([r.get(k, np.nan) for r in rows if r["group"] == g], float)
                v = v[np.isfinite(v)]
                x0 = ki - 0.4 + w * (gi + 0.5)
                if len(v):
                    ax.bar(x0, v.mean(), width=w * 0.9, color=col, alpha=0.25, label=(g or "(no group)") if ki == 0 else None)
                    ax.scatter(x0 + rng.uniform(-w * 0.2, w * 0.2, len(v)), v, s=16, color=col, zorder=3)
        tests = {t["column"]: t for t in (self.tests or [])}
        top = ax.get_ylim()[1]
        ax.set_ylim(0, top * 1.12)
        for ki, (k, lab) in enumerate(keys):
            t = tests.get(k)
            if t and np.isfinite(t.get("p (t)", np.nan)):
                ax.text(ki, top * 1.08, _fmt_p(t["p (t)"]), ha="center", va="top", fontsize=8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([lab for _, lab in keys], rotation=30, ha="right")
        ax.set_ylabel("cells/mm² on the eye")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_title("Density by region, one dot per retina (p: Welch t between groups; ANOVA for 3+)", fontsize=11)
        fig.subplots_adjust(bottom=0.25, right=0.85)

    # ================================================================== text
    def _report(self):
        res = self.res
        L = []
        for g in res.groups():
            ms = [m for m in res.maps if m["group"] == g]
            L.append("<b>%s</b>: %d retinas (%s)" % (g or "(no group)", len(ms), ", ".join(m["name"] for m in ms)))
        if res.skipped:
            L.append("<span style='color:#b35900'>Left out: %s</span>" % "; ".join("%s (%s)" % s for s in res.skipped))
        stale = [m["name"] for m in res.maps if m["status"] != "ok"]
        if stale:
            L.append("<span style='color:#b35900'>Reconstruction out of date: %s</span>" % ", ".join(stale))
        t = self.test
        if t is not None and self.c.get("view") in ("diff", "stats"):
            if t.get("note"):
                L.append(t["note"])
            elif t.get("p") is not None:
                L.append("Point-by-point test %s vs %s: %d permutations%s; smallest possible p = %.3g. %s" % (
                    t["ga"], t["gb"], t["n_perm"], " (all)" if t["exact"] else "", t["p_min"],
                    ("%.0f%% of the tested eye differs at p &lt; 0.05 (corrected); smallest p = %s."
                     % (100 * t["frac_sig"], _fmt_p(t["p_global"]))) if t["n_sig"] else
                    "No point differs at p &lt; 0.05 after correction (smallest p = %s)." % _fmt_p(t["p_global"])))
        for line in (self.tests or [])[:1]:
            if "p (t)" in line:
                L.append("Whole eye: %s (Welch t), %s (Mann-Whitney)%s." % (
                    _fmt_p(line["p (t)"]), _fmt_p(line["p (U)"]),
                    ("; change %+.0f%%" % line["change %"]) if np.isfinite(line.get("change %", np.nan)) else ""))
        self.out.setTextFormat(QtCore.Qt.RichText)
        self.out.setText("<br>".join(L))

    # ================================================================== saving
    def _results_dir(self):
        d = os.path.join(self.exp.folder, "results")
        os.makedirs(d, exist_ok=True)
        return d

    def _stem(self):
        return "%s_%s" % (self.exp.name or "experiment", EX._norm(self.c.get("count") or "count"))

    def save_fig(self, ext):
        if self.res is None or not self.res.maps:
            return
        c = self.c
        view = c.get("view")
        p = save_figure(self, lambda fig: self.draw_into(fig, view), "%s_%s.%s" % (self._stem(), view, ext),
                        self._results_dir(), c.num("w", 12), c.num("h", 8), c.num("dpi", 300))
        if p:
            self.window().statusBar().showMessage("Saved " + p, 8000)

    def _write_tables(self, d):
        from .. import __version__
        e, c = self.exp, self.c
        head = ["Retina Count and Map %s; experiment %s; count %s" % (__version__, e.path, c.get("count")),
                "Map settings: %s" % ", ".join("%s=%s" % kv for kv in self.res.settings.items()),
                "Densities are cells/mm² on the reconstructed eye; quadrants are 90° wedges centred on D, V, N, T."]
        out = []
        if self.rows:
            out.append(S.write_rows_csv(os.path.join(d, self._stem() + "_summary.csv"), self.rows, head))
        if self.tests:
            out.append(S.write_rows_csv(os.path.join(d, self._stem() + "_tests.csv"), self.tests,
                                        head + ["Each retina counts once. Welch t / Mann-Whitney U for two groups, "
                                                "one-way ANOVA / Kruskal-Wallis for more."]))
        cells = EX.cells_rows(e, c.get("count"), {f: x for f, x in self.data.items() if isinstance(x, EX.RetinaData)})
        if cells:
            out.append(S.write_rows_csv(os.path.join(d, self._stem() + "_cells.csv"), cells,
                                        head + ["ecc_deg = angle from the optic pole; angle_from_nasal_deg: 0 nasal, "
                                                "90 dorsal, 180 temporal, -90 ventral (same for both eyes)."]))
        return out

    def save_tables(self):
        if self.res is None:
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save the tables in", self._results_dir())
        if d:
            out = self._write_tables(d)
            QtWidgets.QMessageBox.information(self, "Saved", "\n".join(out) or "Nothing to save.")

    def save_all(self):
        if self.res is None or not self.res.maps:
            return
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
        d = self._results_dir()
        out = self._write_tables(d)
        pdf = os.path.join(d, self._stem() + "_maps.pdf")
        c = self.c
        views = [v for v, _ in VIEWS]
        need_test = len(self.res.groups()) >= 2
        if need_test and self._need_test():
            self.test = EX.group_test(self.res, c.get("ga"), c.get("gb"), int(c.num("n_perm", 5000)))
            self.test_key = (self.res_key, c.get("ga"), c.get("gb"), int(c.num("n_perm", 5000)))
        with PdfPages(pdf) as pp:
            for v in views:
                if v in ("diff", "stats") and not need_test:
                    continue
                fig = Figure(figsize=(c.num("w", 12), c.num("h", 8)))
                try:
                    self.draw_into(fig, v)
                except Exception as ex:
                    fig.text(0.5, 0.5, "%s could not be drawn: %s" % (v, ex), ha="center")
                pp.savefig(fig)
                try:                       # each view also as SVG (text stays editable in Illustrator)
                    sv = os.path.join(d, "%s_%s.svg" % (self._stem(), v))
                    fig.savefig(sv)
                    out.append(sv)
                except Exception as ex:
                    print("SVG of %s failed: %s" % (v, ex))
        out.insert(len(out) - sum(1 for o in out if o.endswith(".svg")), pdf)
        QtWidgets.QMessageBox.information(self, "Saved", "Wrote:\n" + "\n".join(out))


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "p = n/a"
    return "p < 0.001" if p < 0.001 else "p = %.3f" % p
