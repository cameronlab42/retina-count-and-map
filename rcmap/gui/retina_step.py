"""Step 1, Retina: who the retina is (profile), its picture, and its outline, optic disc, dorsal mark
and tears, all on the full-resolution picture."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import ages as A
from ..core.geometry import untangle, self_crossings
from . import canvas as C
from .viewer import CHANNEL_COLOURS


def _section(title):
    box = QtWidgets.QGroupBox(title)
    box.setLayout(QtWidgets.QVBoxLayout())
    box.layout().setContentsMargins(8, 6, 8, 8)
    return box


class ProfileForm(QtWidgets.QWidget):
    """The retina's details. Each box shows where its value came from when you hover over it."""
    edited = QtCore.Signal(str)

    AGES = ["", "P0", "P2", "P4", "P6", "P8", "P10", "P12", "P14", "P16", "P22", "P30", "Adult"]

    def __init__(self):
        super().__init__()
        f = QtWidgets.QFormLayout(self)
        f.setContentsMargins(0, 0, 0, 0)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.w = {}
        self.w["name"] = QtWidgets.QLineEdit()
        self.w["animal_id"] = QtWidgets.QLineEdit()
        self.w["strain"] = QtWidgets.QLineEdit()
        self.w["sex"] = QtWidgets.QComboBox()
        self.w["sex"].addItems(["", "Female", "Male"])
        self.w["age"] = QtWidgets.QComboBox()
        self.w["age"].setEditable(True)
        self.w["age"].addItems(self.AGES)
        self.w["age"].setToolTip("P0 to P64, or Adult. Anything older than P64 counts as Adult.")
        self.w["eye"] = QtWidgets.QComboBox()
        self.w["eye"].addItems(["", "Left", "Right"])
        self.w["mirror_lr"] = QtWidgets.QCheckBox("picture is mirrored left-right")
        self.w["mirror_dv"] = QtWidgets.QCheckBox("picture is upside down")
        self.w["um_per_px"] = QtWidgets.QDoubleSpinBox()
        self.w["um_per_px"].setDecimals(5)
        self.w["um_per_px"].setRange(0, 1000)
        self.w["um_per_px"].setSpecialValueText("unknown")
        self.w["um_per_px"].setSuffix(" µm per pixel")
        self.rim = QtWidgets.QDoubleSpinBox()
        self.rim.setRange(0, 180)
        self.rim.setDecimals(2)
        self.rim.setSuffix("°")
        self.rim.setSpecialValueText("from age")
        self.rim_note = QtWidgets.QLabel()
        self.rim_note.setWordWrap(True)
        self.rim_note.setStyleSheet("color: gray")
        self.w["notes"] = QtWidgets.QPlainTextEdit()
        self.w["notes"].setMaximumHeight(50)
        for lab, k in (("Name", "name"), ("Animal", "animal_id"), ("Strain", "strain"), ("Sex", "sex"),
                       ("Age", "age"), ("Eye", "eye"), ("", "mirror_lr"), ("", "mirror_dv"), ("Scale", "um_per_px")):
            f.addRow(lab, self.w[k])
        f.addRow("Rim angle", self.rim)
        f.addRow("", self.rim_note)
        f.addRow("Notes", self.w["notes"])
        self.prof = None
        self._loading = False
        for k, w in self.w.items():
            if isinstance(w, QtWidgets.QLineEdit):
                w.editingFinished.connect(lambda k=k: self._edit(k))
            elif isinstance(w, QtWidgets.QComboBox):
                (w.currentTextChanged if w.isEditable() else w.currentIndexChanged).connect(lambda *_, k=k: self._edit(k))
            elif isinstance(w, QtWidgets.QCheckBox):
                w.toggled.connect(lambda *_, k=k: self._edit(k))
            elif isinstance(w, QtWidgets.QDoubleSpinBox):
                w.editingFinished.connect(lambda k=k: self._edit(k))
            elif isinstance(w, QtWidgets.QPlainTextEdit):
                w.textChanged.connect(lambda k=k: self._edit(k))
        self.rim.editingFinished.connect(lambda: self._edit("rim_deg"))

    def load(self, prof):
        self._loading = True
        self.prof = prof
        for k, w in self.w.items():
            v = getattr(prof, k)
            if isinstance(w, QtWidgets.QLineEdit):
                w.setText(v or "")
            elif isinstance(w, QtWidgets.QComboBox):
                if w.isEditable():
                    w.setCurrentText(A.age_label(v) if v else "")
                else:
                    i = w.findText(v or "")
                    w.setCurrentIndex(max(0, i))
            elif isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QtWidgets.QDoubleSpinBox):
                w.setValue(float(v or 0))
            elif isinstance(w, QtWidgets.QPlainTextEdit):
                w.setPlainText(v or "")
            src = prof.source(k)
            w.setToolTip(("From: " + src) if src else "")
        self.rim.setValue(float(prof.rim_deg or 0))
        self._rim_note()
        self._loading = False

    def _confirm_scale(self, old, new):
        """Changing a scale that is already set moves every cell and the outline in the picture, so ask first.
        Returns True to go ahead; on No the box goes back to the old value."""
        if getattr(self, "_asking", False):
            return False
        self._asking = True
        try:
            if new:
                f = new / old
                how = ("%.3g times bigger" % f) if f >= 1 else ("%.3g times smaller" % (1 / f))
                txt = ("Change the scale from %.5g to %.5g µm per pixel?\n\nThe new scale is %s. "
                       "The cells and the outline are placed on the picture using the scale, so a wrong value "
                       "makes them stop lining up with the picture.\n\nOnly change it if the old value was wrong."
                       % (old, new, how))
            else:
                txt = ("Clear the scale (was %.5g µm per pixel)?\n\nThe cells and the outline are placed on the "
                       "picture using the scale." % old)
            head, _, rest = txt.partition("\n\n")
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Are you sure?", head,
                                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, self)
            box.setInformativeText(rest)
            box.button(QtWidgets.QMessageBox.Yes).setText("Change the scale")
            box.button(QtWidgets.QMessageBox.No).setText("Keep %.5g" % old)
            box.setDefaultButton(QtWidgets.QMessageBox.No)
            ok = box.exec() == QtWidgets.QMessageBox.Yes
            if not ok:
                self._loading = True
                self.w["um_per_px"].setValue(old)
                self._loading = False
            return ok
        finally:
            self._asking = False

    def _rim_note(self):
        v, why = self.prof.rim_angle()
        self.rim_note.setText("Using %.2f° (%s)" % (v, why))

    def _edit(self, k):
        if self._loading or self.prof is None:
            return
        if k == "rim_deg":
            v = self.rim.value() or None
        else:
            w = self.w[k]
            if isinstance(w, QtWidgets.QLineEdit):
                v = w.text().strip()
            elif isinstance(w, QtWidgets.QComboBox):
                v = w.currentText().strip()
                if k == "age" and v:
                    try:
                        v = A.age_label(v)
                    except Exception:
                        return
            elif isinstance(w, QtWidgets.QCheckBox):
                v = w.isChecked()
            elif isinstance(w, QtWidgets.QDoubleSpinBox):
                v = w.value() or None
            else:
                v = w.toPlainText()
        if getattr(self.prof, k) == v:
            return
        if k == "um_per_px" and v and self.prof.um_per_px and round(float(self.prof.um_per_px), 5) == round(v, 5):
            return     # only the box's rounding to 5 decimals (e.g. 0.21959856 shows as 0.21960): keep the exact value
        if k == "um_per_px" and self.prof.um_per_px and not self._confirm_scale(float(self.prof.um_per_px), v):
            return
        self.prof.set(k, v, "typed")
        if k in ("age", "rim_deg"):
            self._rim_note()
        self.edited.emit(k)


class ChannelList(QtWidgets.QWidget):
    """Channel names (read from the file, e.g. Zeiss .czi stain labels; editable), which channels are
    shown, in what colour, and how bright."""
    changed = QtCore.Signal()
    renamed = QtCore.Signal(int, str)

    def __init__(self):
        super().__init__()
        self.lay = QtWidgets.QGridLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.channels = []

    def set_channels(self, chans):
        while self.lay.count():
            w = self.lay.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        self.channels = chans
        if not chans:
            self.lay.addWidget(QtWidgets.QLabel("No picture (a tracing, or the picture was not found)."), 0, 0)
            return
        for r, ch in enumerate(chans):
            cb = QtWidgets.QCheckBox()
            cb.setChecked(ch.visible)
            cb.setToolTip("Show this channel")
            name = QtWidgets.QLineEdit(ch.name)
            name.setToolTip("Channel name (usually the stain). Read from the picture file when it has one; "
                            "type to change it. Counts in this channel are named after it.")
            name.editingFinished.connect(lambda r=r, ch=ch, name=name: self._rename(r, ch, name))
            col = QtWidgets.QComboBox()
            col.addItems(list(CHANNEL_COLOURS))
            col.setCurrentText(ch.colour)
            br = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            br.setRange(10, 400)
            br.setValue(100)
            br.setToolTip("Brightness (display only; counting uses the real grey values)")
            base_hi = ch.hi
            cb.toggled.connect(lambda v, ch=ch: (setattr(ch, "visible", v), self.changed.emit()))
            col.currentTextChanged.connect(lambda v, ch=ch: (setattr(ch, "colour", v), self.changed.emit()))
            br.sliderReleased.connect(lambda ch=ch, br=br, base=base_hi: (
                setattr(ch, "hi", ch.lo + (base - ch.lo) * 100.0 / br.value()), self.changed.emit()))
            self.lay.addWidget(cb, r, 0)
            self.lay.addWidget(name, r, 1)
            self.lay.addWidget(col, r, 2)
            self.lay.addWidget(br, r, 3)
        self.lay.setColumnStretch(1, 1)

    def _rename(self, k, ch, edit):
        v = edit.text().strip()
        if not v:
            edit.setText(ch.name)
            return
        if v != ch.name:
            ch.name = v
            self.renamed.emit(k, v)


class CountList(QtWidgets.QWidget):
    """Counts already on this retina, shown as dots on the picture (tick to show)."""
    changed = QtCore.Signal()

    def __init__(self, cells_item):
        super().__init__()
        self.item = cells_item
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)

    def refresh(self):
        while self.lay.count():
            w = self.lay.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        if not self.item.layers:
            self.lay.addWidget(QtWidgets.QLabel("No cells yet."))
            return
        for layer in self.item.layers:
            nm, col, P = layer[0], layer[1], layer[2]
            cb = QtWidgets.QCheckBox("%s  (%d)" % (nm, len(P)))
            pm = QtGui.QPixmap(12, 12)
            pm.fill(col)
            cb.setIcon(QtGui.QIcon(pm))
            cb.setChecked(layer[3])
            cb.toggled.connect(lambda v, layer=layer: (layer.__setitem__(3, v), self.item.update()))
            self.lay.addWidget(cb)


class RetinaStep(QtWidgets.QWidget):
    """Canvas on the left, panel on the right."""
    geometryChanged = QtCore.Signal(str)
    profileChanged = QtCore.Signal(str)
    channelsChanged = QtCore.Signal()
    channelRenamed = QtCore.Signal(int, str)

    TOOLS = [("move", "Move", "Drag the picture to look around (also: middle button, or hold Space)."),
             ("draw", "Draw outline", None), ("edit", "Edit outline", None), ("od", "Optic disc", None),
             ("dorsal", "Dorsal", None), ("nasal", "Nasal", None), ("tear", "Tears", None)]

    def __init__(self, view, markup, cells_item):
        super().__init__()
        self.view, self.m, self.cells_item = view, markup, cells_item
        self.tools = {"move": None, "draw": C.DrawOutlineTool(markup), "edit": C.EditOutlineTool(markup),
                      "od": C.ODTool(markup), "dorsal": C.MarkTool(markup, "dorsal"),
                      "nasal": C.MarkTool(markup, "nasal"), "tear": C.TearTool(markup)}
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        pl.setContentsMargins(6, 6, 6, 6)

        s = _section("Retina details")
        self.form = ProfileForm()
        self.form.edited.connect(self.profileChanged)
        s.layout().addWidget(self.form)
        pl.addWidget(s)

        s = _section("Outline and marks")
        grid = QtWidgets.QGridLayout()
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for i, (k, lab, _) in enumerate(self.TOOLS):
            b = QtWidgets.QToolButton()
            b.setText(lab)
            b.setCheckable(True)
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.group.addButton(b)
            self.buttons[k] = b
            b.clicked.connect(lambda _=False, k=k: self.set_tool(k))
            grid.addWidget(b, i // 4, i % 4)
        s.layout().addLayout(grid)
        self.help = QtWidgets.QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: #555; padding: 4px; background: #f3f3f0; border-radius: 4px")
        s.layout().addWidget(self.help)
        row = QtWidgets.QHBoxLayout()
        self.b_untangle = QtWidgets.QPushButton("Untangle outline")
        self.b_untangle.setToolTip("Uncross an outline that crosses itself, keeping every point (and the area)")
        self.b_untangle.clicked.connect(self.untangle)
        self.b_clear = QtWidgets.QPushButton("Clear…")
        self.b_clear.clicked.connect(self.clear_menu)
        row.addWidget(self.b_untangle)
        row.addWidget(self.b_clear)
        s.layout().addLayout(row)
        self.problems = QtWidgets.QLabel()
        self.problems.setWordWrap(True)
        s.layout().addWidget(self.problems)
        pl.addWidget(s)

        s = _section("Picture")
        self.pic_section = s
        self.chlist = ChannelList()
        self.chlist.changed.connect(self.channelsChanged)
        self.chlist.renamed.connect(self.channelRenamed)
        s.layout().addWidget(self.chlist)
        pl.addWidget(s)

        s = _section("Cells on the picture")
        self.counts = CountList(cells_item)
        s.layout().addWidget(self.counts)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Dot size"))
        self.dot = QtWidgets.QDoubleSpinBox()
        self.dot.setRange(0.5, 30)
        self.dot.setValue(cells_item.dot_px)
        self.dot.setSuffix(" px")
        self.dot.setToolTip("Size of the dots on screen here. Figure dot sizes are set in the Style panel.")
        self.dot.valueChanged.connect(lambda v: (setattr(cells_item, "dot_px", v), cells_item.update()))
        row.addWidget(self.dot)
        row.addStretch()
        s.layout().addLayout(row)
        pl.addWidget(s)
        pl.addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(410)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.split = QtWidgets.QSplitter()
        self.holder = QtWidgets.QWidget()          # the shared view is put here when this step is shown
        QtWidgets.QVBoxLayout(self.holder).setContentsMargins(0, 0, 0, 0)
        self.split.addWidget(self.holder)
        self.split.addWidget(scroll)
        self.split.setStretchFactor(0, 1)
        self.split.setSizes([880, 420])
        lay.addWidget(self.split)
        self.m.changed.connect(self._geometry_changed)
        self.set_tool("move")

    # ---- shared view
    def take_view(self):
        self.pic_section.layout().insertWidget(0, self.chlist)
        self.holder.layout().addWidget(self.view)
        self.view.show()
        self.view.set_tool(self.tools.get(self.current))

    # ---- tools
    def set_tool(self, k):
        self.current = k
        self.buttons[k].setChecked(True)
        t = self.tools[k]
        if k in ("edit", "tear", "dorsal", "nasal") and len(self.m.g.outline) < 4:
            self.help.setText("Draw the outline first.")
        else:
            self.help.setText(t.help if t else self.TOOLS[0][2])
        self.view.set_tool(t)
        self.view.setFocus()

    def untangle(self):
        O = self.m.g.outline
        if len(O) < 4 or not self_crossings(O):
            QtWidgets.QMessageBox.information(self, "Untangle", "The outline does not cross itself.")
            return
        P, n = untangle(O)
        self.m.change("outline", "Untangle outline", lambda: setattr(self.m.g, "outline", P))

    def clear_menu(self):
        menu = QtWidgets.QMenu(self)
        g = self.m.g
        acts = [("Outline (and tears)", lambda: (setattr(g, "outline", np.zeros((0, 2))), setattr(g, "tears", [])), "outline"),
                ("Optic disc", lambda: setattr(g, "od", None), "od"),
                ("Dorsal mark", lambda: setattr(g, "dorsal", None), "dorsal"),
                ("Nasal mark", lambda: setattr(g, "nasal", None), "nasal"),
                ("All tears", lambda: setattr(g, "tears", []), "tears")]
        for lab, fn, what in acts:
            menu.addAction(lab, lambda fn=fn, what=what, lab=lab: self.m.change(what, "Clear " + lab.lower(), fn))
        menu.exec(QtGui.QCursor.pos())

    def _geometry_changed(self, what):
        self.show_problems()
        self.set_tool(self.current) if what in ("outline", "all") else None
        self.geometryChanged.emit(what)

    def show_problems(self):
        g = self.m.g
        probs = g.check() if len(g.outline) else ["No outline yet: use Draw outline."]
        if g.od is None and len(g.outline):
            probs.append("No optic disc yet.")
        pr = self.form.prof
        if pr is not None and pr.eye not in ("Left", "Right"):
            probs.append("Which eye (Left or Right) is not set in Retina details.")
        ok = not probs
        bits = ["<b style='color:#1a7f37'>Ready to reconstruct.</b>"] if ok else ["<span style='color:#b35900'>• %s</span>" % p for p in probs]
        if len(g.outline) >= 3:
            bits.append("<span style='color:gray'>Area %.2f mm², %d outline points, %d tears</span>"
                        % (g.area_mm2(), len(g.outline), len(g.tears)))
        self.problems.setText("<br>".join(bits))
        self.b_untangle.setEnabled(bool(len(g.outline) >= 4 and self.m.item.crossing))
