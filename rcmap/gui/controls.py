"""A column of controls built the way RetinaMap's tabs are: sections, sliders with their value, ticks,
drop-down lists, radio buttons and text boxes. Values are kept with the retina (its Style, under a prefix)
so a tab looks the same when the retina is opened again."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class Slider(QtWidgets.QWidget):
    """Horizontal slider with its value shown on the right; reports when let go (or after a key press)."""
    released = QtCore.Signal(float)

    def __init__(self, lo, hi, val, step):
        super().__init__()
        self.lo, self.hi, self.step = float(lo), float(hi), float(step)
        self.s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.s.setRange(0, max(1, int(round((self.hi - self.lo) / self.step))))
        self.lab = QtWidgets.QLabel()
        self.lab.setMinimumWidth(44)
        self.lab.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.s, 1)
        lay.addWidget(self.lab)
        self.s.valueChanged.connect(self._moved)
        self.s.sliderReleased.connect(lambda: self.released.emit(self.value()))
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(lambda: self.released.emit(self.value()))
        self.set_value(val)

    def value(self):
        v = self.lo + self.s.value() * self.step
        return round(v, 6)

    def set_value(self, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = self.lo
        self.s.blockSignals(True)
        self.s.setValue(int(round((min(max(v, self.lo), self.hi) - self.lo) / self.step)))
        self.s.blockSignals(False)
        self._label()

    def _label(self):
        self.lab.setText("%g" % self.value())

    def _moved(self, *_):
        self._label()
        if not self.s.isSliderDown():          # keyboard or a click on the track
            self._timer.start()


WRAP_AT = 26


class Controls(QtWidgets.QWidget):
    """changed(name, recompute): a value was changed by the user."""
    changed = QtCore.Signal(str, bool)

    def __init__(self, prefix=""):
        super().__init__()
        self.prefix = prefix
        self.style = None
        self.defaults = {}
        self.v = {}
        self.w = {}
        self.kind = {}
        self.compute = {}
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.box = None
        self._quiet = False

    # ---------------------------------------------------------------- values
    def get(self, name, default=None):
        return self.v.get(name, default)

    def num(self, name, default=None):
        try:
            s = str(self.v.get(name, "")).strip()
            return float(s) if s else default
        except ValueError:
            return default

    def set(self, name, val, save=True):
        self.v[name] = val
        self._show(name)
        if save:
            self._save(name)

    def bind(self, style):
        """Take the values saved with this retina (or the defaults)."""
        self.style = style
        self._quiet = True
        for name, d in self.defaults.items():
            v = style.get(self.prefix + name) if style is not None else None
            self.v[name] = d if v is None else v
            self._show(name)
        self._quiet = False

    def _save(self, name):
        if self.style is not None:
            self.style.set(self.prefix + name, self.v[name], "retina")

    def _user(self, name, val):
        if self._quiet:
            return
        self.v[name] = val
        self._save(name)
        self.changed.emit(name, self.compute.get(name, False))

    def _show(self, name):
        w, k, v = self.w.get(name), self.kind.get(name), self.v.get(name)
        if w is None:
            return
        self._quiet, q = True, self._quiet
        try:
            if k == "check":
                w.setChecked(bool(v))
            elif k == "slider":
                w.set_value(v)
            elif k == "combo":
                i = w.findData(v)
                if i < 0:
                    i = w.findText(str(v))
                if i >= 0:
                    w.setCurrentIndex(i)
            elif k == "radio":
                for b in w:
                    b.setChecked(b.property("val") == v)
            elif k == "entry":
                w.setText("" if v is None else str(v))
        finally:
            self._quiet = q

    # ---------------------------------------------------------------- layout
    def _target(self):
        return self.box.layout() if self.box is not None else self.lay

    def sec(self, title):
        self.box = QtWidgets.QGroupBox(title)
        QtWidgets.QVBoxLayout(self.box).setContentsMargins(8, 6, 8, 8)
        self.lay.addWidget(self.box)
        return self.box

    def end(self):
        self.box = None

    def add(self, w):
        self._target().addWidget(w)
        return w

    def note(self, text):
        l = QtWidgets.QLabel(text)
        l.setWordWrap(True)
        l.setStyleSheet("color: #5f6b73")
        l.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        return self.add(l)

    def label(self, text=""):
        l = QtWidgets.QLabel(text)
        l.setWordWrap(True)
        l.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        l.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)   # long names wrap, never widen
        return self.add(l)

    def _reg(self, name, kind, w, val, compute):
        self.w[name], self.kind[name] = w, kind
        self.defaults[name] = val
        self.v.setdefault(name, val)
        self.compute[name] = compute

    def check(self, name, text, val, compute=False):
        c = QtWidgets.QCheckBox(text if len(text) <= WRAP_AT else "")
        c.setChecked(bool(val))
        c.toggled.connect(lambda x: self._user(name, bool(x)))
        self._reg(name, "check", c, bool(val), compute)
        if len(text) <= WRAP_AT:
            return self.add(c)
        self.add(self._wrapped(c, text))
        return c

    @staticmethod
    def _wrapped(button, text):
        """A tick box or radio button with a long label that wraps onto more lines (clicking the words ticks it)."""
        row = QtWidgets.QWidget()
        l = QtWidgets.QHBoxLayout(row)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(4)
        l.addWidget(button, 0, QtCore.Qt.AlignTop)
        lab = QtWidgets.QLabel(text)
        lab.setWordWrap(True)
        lab.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        lab.mousePressEvent = lambda e: button.click() if button.isEnabled() else None
        l.addWidget(lab, 1)
        button.setProperty("row", row)
        return row

    def slider(self, name, text, lo, hi, val, step, compute=False):
        box = QtWidgets.QWidget()
        l = QtWidgets.QVBoxLayout(box)
        l.setContentsMargins(0, 2, 0, 2)
        l.setSpacing(0)
        l.addWidget(QtWidgets.QLabel(text))
        s = Slider(lo, hi, val, step)
        s.released.connect(lambda x: self._user(name, x))
        l.addWidget(s)
        self._reg(name, "slider", s, val, compute)
        self.add(box)
        return s

    def combo(self, name, text, values, val, compute=False):
        c = QtWidgets.QComboBox()
        c.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(8)          # long count names must not widen the panel
        for x in values:
            v, lab = (x if isinstance(x, tuple) else (x, x))
            c.addItem(str(lab), v)
        i = c.findData(val)
        c.setCurrentIndex(max(i, 0))
        c.currentIndexChanged.connect(lambda *_: self._user(name, c.currentData()))
        self._reg(name, "combo", c, val, compute)
        self.add(self._row(text, c))
        return c

    def radio(self, name, val, choices, compute=False):
        grp = QtWidgets.QButtonGroup(self)
        btns = []
        for v, lab in choices:
            b = QtWidgets.QRadioButton(lab if len(lab) <= WRAP_AT else "")
            b.setProperty("val", v)
            b.setChecked(v == val)
            grp.addButton(b)
            b.toggled.connect(lambda on, v=v: on and self._user(name, v))
            self.add(b if len(lab) <= WRAP_AT else self._wrapped(b, lab))
            btns.append(b)
        self._reg(name, "radio", btns, val, compute)
        return btns

    def entry(self, name, text, val, compute=False, width=None):
        e = QtWidgets.QLineEdit("" if val is None else str(val))
        if width:
            e.setMaximumWidth(width)
        e.editingFinished.connect(lambda: self._user(name, e.text().strip()))
        self._reg(name, "entry", e, val, compute)
        self.add(self._row(text, e))
        return e

    def button(self, text, fn, primary=False):
        b = QtWidgets.QPushButton(text)
        b.clicked.connect(lambda *_: fn())
        if primary:
            from .style import primary as P
            P(b)
        return self.add(b)

    def buttons(self, items):
        row = QtWidgets.QWidget()
        l = QtWidgets.QHBoxLayout(row)
        l.setContentsMargins(0, 0, 0, 0)
        out = []
        for text, fn in items:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda *_, fn=fn: fn())
            l.addWidget(b)
            out.append(b)
        self.add(row)
        return out

    @staticmethod
    def _row(text, w):
        row = QtWidgets.QWidget()
        l = QtWidgets.QHBoxLayout(row)
        l.setContentsMargins(0, 1, 0, 1)
        lab = QtWidgets.QLabel(text)
        lab.setWordWrap(True)
        l.addWidget(lab, 1)
        l.addWidget(w, 1)
        return row

    def enable(self, name, on):
        w = self.w.get(name)
        for x in (w if isinstance(w, list) else [w]):
            if x is not None:
                row = x.property("row") if isinstance(x, QtWidgets.QAbstractButton) else None
                (row if row is not None else
                 x.parentWidget() if self.kind.get(name) in ("combo", "entry") else x).setEnabled(on)


class _FitScroll(QtWidgets.QScrollArea):
    """Vertical scroll area whose content is always exactly as wide as the view (long names are cut
    instead of pushing controls off the right edge)."""

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        w = self.widget()
        if w is not None:
            w.setFixedWidth(max(50, self.viewport().width()))

    def eventFilter(self, obj, e):
        if obj is self.viewport() and e.type() == QtCore.QEvent.Resize:
            self._fit()
        return super().eventFilter(obj, e)


def scroll_panel(widget, width=400):
    sc = _FitScroll()
    sc.setWidget(widget)
    sc.setWidgetResizable(True)
    sc.viewport().installEventFilter(sc)
    sc.setMinimumWidth(width)
    sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    return sc
