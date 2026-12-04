"""The app's look: one style sheet for the whole window (soft panels, rounded buttons, a teal accent)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

ACCENT = "#1f7a8c"
ACCENT_DARK = "#17606e"
ACCENT_SOFT = "#e3f1f3"
INK = "#1f2a33"
MUTED = "#5f6b73"
LINE = "#d5dadd"
PANEL = "#f7f8f9"
BG = "#ffffff"

QSS = f"""
QWidget {{ color: {INK}; font-size: 13px; }}
QMainWindow, QDialog {{ background: {PANEL}; }}
QToolTip {{ background: {INK}; color: white; border: none; padding: 6px; border-radius: 4px; }}

/* top bar and step rail */
#topbar {{ background: #1c2b36; }}
#topbar QLabel {{ color: #e8eef2; }}
#topbar QPushButton {{ background: rgba(255,255,255,0.08); color: #e8eef2; border: 1px solid rgba(255,255,255,0.18); }}
#topbar QPushButton:hover {{ background: rgba(255,255,255,0.16); }}
QListWidget#rail {{ background: #eef1f3; border: none; border-right: 1px solid {LINE}; font-size: 14px; outline: 0; padding-top: 8px; }}
QListWidget#rail::item {{ padding: 12px 10px; margin: 2px 8px; border-radius: 8px; color: {INK}; }}
QListWidget#rail::item:hover {{ background: #e2e8ec; }}
QListWidget#rail::item:selected {{ background: {ACCENT}; color: white; font-weight: 600; }}

/* panels and section boxes */
QGroupBox {{ background: {BG}; border: 1px solid {LINE}; border-radius: 10px; margin-top: 14px; padding: 12px 10px 10px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {ACCENT_DARK}; font-weight: 600; font-size: 13px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}

/* buttons */
QPushButton {{ background: {BG}; border: 1px solid #c3cacf; border-radius: 7px; padding: 6px 12px; min-height: 18px; }}
QPushButton:hover {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #cfe6ea; }}
QPushButton:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT_DARK}; }}
QPushButton:disabled {{ color: #a4acb1; background: #f1f3f4; border-color: #e0e4e6; }}
QPushButton[primary="true"] {{ background: {ACCENT}; color: white; border-color: {ACCENT_DARK}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {ACCENT_DARK}; }}
QToolButton {{ border: 1px solid transparent; border-radius: 6px; padding: 4px; }}
QToolButton:hover {{ background: {ACCENT_SOFT}; border-color: {LINE}; }}
QToolButton:checked {{ background: {ACCENT}; color: white; }}

/* entry boxes */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {BG}; border: 1px solid #c3cacf; border-radius: 6px; padding: 4px 6px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url(@DOWN@); width: 9px; height: 6px; margin-right: 6px; }}
QAbstractSpinBox {{ padding-right: 18px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 16px; border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {ACCENT_SOFT}; }}
QAbstractSpinBox::up-arrow {{ image: url(@UP@); width: 9px; height: 6px; }}
QAbstractSpinBox::down-arrow {{ image: url(@DOWN@); width: 9px; height: 6px; }}
QComboBox QAbstractItemView {{ border: 1px solid {LINE}; selection-background-color: {ACCENT_SOFT}; selection-color: {INK}; }}

/* tabs */
QTabWidget::pane {{ border: none; background: transparent; }}
QTabBar::tab {{ background: transparent; padding: 8px 13px; margin-right: 2px; border-bottom: 3px solid transparent;
    color: #3d4a53; font-weight: 700; font-size: 15px; }}
QTabBar::tab:hover {{ color: {INK}; }}
QTabBar::tab:selected {{ color: {ACCENT_DARK}; border-bottom: 3px solid {ACCENT}; }}

/* sliders, checks, progress */
QSlider::groove:horizontal {{ height: 4px; background: #d9dee1; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; border: 2px solid {ACCENT}; width: 12px; height: 12px; margin: -6px 0; border-radius: 8px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; }}
QProgressBar {{ border: 1px solid {LINE}; border-radius: 6px; background: #eef1f3; text-align: center; height: 14px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QStatusBar {{ background: #eef1f3; border-top: 1px solid {LINE}; color: {MUTED}; }}
QMenuBar {{ background: {PANEL}; }}
QMenu {{ background: {BG}; border: 1px solid {LINE}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; color: {INK}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: #c8cfd3; border-radius: 4px; min-width: 30px; }}
QScrollBar::handle:vertical {{ background: #c8cfd3; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
"""


def _arrows():
    """Small arrow pictures for drop-down lists and number boxes (drawn once, kept in ~/.rcmap)."""
    import os
    from PySide6 import QtCore
    d = os.path.join(os.path.expanduser("~"), ".rcmap", "style")
    os.makedirs(d, exist_ok=True)
    out = {}
    for name, pts in (("up", [(1, 10), (9, 2), (17, 10)]), ("down", [(1, 2), (9, 10), (17, 2)])):
        f = os.path.join(d, "arrow_%s.png" % name)
        img = QtGui.QImage(18, 12, QtGui.QImage.Format_ARGB32)
        img.fill(QtCore.Qt.transparent)
        pa = QtGui.QPainter(img)
        pa.setRenderHint(QtGui.QPainter.Antialiasing)
        pa.setPen(QtCore.Qt.NoPen)
        pa.setBrush(QtGui.QColor(MUTED))
        pa.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts]))
        pa.end()
        img.save(f)
        out[name] = f.replace("\\", "/")
    return out


def apply(app: QtWidgets.QApplication):
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor(PANEL))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor(BG))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(ACCENT))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor(INK))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(INK))
    pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(INK))
    app.setPalette(pal)        # light look on every system, so the Mac dark mode does not mix with it
    qss = QSS
    try:
        a = _arrows()
        qss = qss.replace("@UP@", a["up"]).replace("@DOWN@", a["down"])
    except Exception:                    # no arrows rather than no style
        qss = "\n".join(l for l in qss.splitlines() if "@UP@" not in l and "@DOWN@" not in l)
    app.setStyleSheet(qss)
    global _WHEEL
    _WHEEL = _WheelGuard(app)
    app.installEventFilter(_WHEEL)


_WHEEL = None


class _WheelGuard(QtCore.QObject):
    """Scrolling a panel with the trackpad must not change the slider, list or number box that happens to pass
    under the pointer: those only take the wheel after they have been clicked (focused); otherwise the scroll
    goes to the panel."""
    KINDS = (QtWidgets.QAbstractSlider, QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox)

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.Wheel and isinstance(obj, self.KINDS) and not isinstance(obj, QtWidgets.QScrollBar):
            if obj.hasFocus():
                return False
            w = obj.parentWidget()
            while w is not None and not isinstance(w, QtWidgets.QAbstractScrollArea):
                w = w.parentWidget()
            if w is not None:
                bar = w.verticalScrollBar()
                d = e.pixelDelta().y()
                if d:
                    bar.setValue(bar.value() - d)
                else:
                    bar.setValue(bar.value() - int(e.angleDelta().y() / 120 * bar.singleStep() * 3))
            return True
        return False


def primary(*buttons):
    """Mark the main button(s) of a panel, drawn filled in the accent colour."""
    for b in buttons:
        b.setProperty("primary", True)
        b.style().unpolish(b)
        b.style().polish(b)
    return buttons[0] if len(buttons) == 1 else buttons
