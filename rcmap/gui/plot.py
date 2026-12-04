"""A matplotlib figure inside the window, with zoom / pan / save buttons."""
from __future__ import annotations

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from .canvas import count_colour  # noqa: E402


class Plot(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(8, 6.7), dpi=100, facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.bar = NavigationToolbar2QT(self.canvas, self)
        self.bar.setIconSize(self.bar.iconSize() * 0.8)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.bar)
        lay.addWidget(self.canvas, 1)
        self.setStyleSheet("background: white;")

    def message(self, text):
        self.fig.clear()
        self.fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=13, color="#5f6b73", wrap=True)
        self.canvas.draw_idle()

    def draw(self):
        self.canvas.draw_idle()


def count_colours(project):
    """{count name: hex colour}, the same colours as the dots on the picture."""
    out = {}
    if project is None:
        return out
    info = {c["name"]: c for c in project.profile.counts}
    for k, name in enumerate(project.cells.counts()):
        out[name] = count_colour(info.get(name, {}), k).name()
    return out
