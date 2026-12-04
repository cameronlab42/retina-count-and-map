"""Reconstruct zoom with full-res picture, Rim check, imported count opened for editing, wheel guard."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6 import QtWidgets, QtCore, QtGui
app = QtWidgets.QApplication([])
from rcmap.gui import style as _S; _S.apply(app)
from rcmap.gui import mainwindow as MW
from rcmap.core.project import RetinaProject
QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: print("INFO", a[1], "|", a[2][:200]))
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("WARN", a[1], "|", a[2][:200]))
QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
QtWidgets.QInputDialog.getItem = staticmethod(lambda *a, **k: (a[3][0], True))
folder, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
w = MW.MainWindow(); w.resize(1500, 920); w.show()
w.jobs.failed.disconnect()
w.jobs.failed.connect(lambda label, e: (print("JOB FAILED", label, e), print(getattr(e, "traceback", ""))))
def pump(t=0.3):
    e = time.time() + t
    while time.time() < e:
        app.processEvents(); time.sleep(0.005)
def wait(maxs=900):
    t = time.time(); pump(0.3)
    while w.jobs.busy and time.time() - t < maxs:
        pump(0.1)
    pump(0.5)
def shot(name):
    pump(0.3); w.grab().save(os.path.join(out, name)); print("shot", name)
w.set_project(RetinaProject.load(folder)); pump(2)
print("channels", len(w.channels))
R = w.recon
w.rail.setCurrentRow(2); wait(); shot("10_polar.png")
# zoom about the end of a tear: the ZoomPan works in canvas pixels
ax = R.zp.ax
def zoom_at(xd, yd, k):
    r = R.plot.canvas.device_pixel_ratio or 1
    X, Y = ax.transData.transform((xd, yd))
    pos = QtCore.QPointF(X / r, R.plot.canvas.height() - Y / r)
    R.zp.zoom_by(k, pos)
zoom_at(0.0, 0.9, 6); t = time.time(); pump(4); print("detail art:", R._det_art is not None, "%.1fs" % (time.time() - t))
shot("11_polar_zoom.png")
R.c.set("cell_size", 4); R.c.changed.emit("cell_size", False); pump(4)
print("zoom kept after setting change:", R.zp.zoomed(), "detail:", R._det_art is not None)
shot("12_polar_zoom_kept.png")
R.c.set("view", "flat"); R.c.changed.emit("view", False); pump(1)
ax = R.zp.ax; xl, yl = ax.get_xlim(), ax.get_ylim()
zoom_at(np.mean(xl), np.mean(yl) + 0.2 * (yl[1] - yl[0]), 8); pump(4)
print("flat detail:", R._det_art is not None); shot("13_flat_zoom.png")
R.zp.reset(); pump(1)
R.rim_check(); pump(1); print("rim:", R.rim_out.text()[:300].replace("\n", " / ")); shot("14_rim.png")
# wheel over a slider in Explore must scroll the panel, not move the slider
w.rail.setCurrentRow(3); wait()
E = w.explore; E.tabs.setCurrentIndex(0); wait()
sl = None
for s_ in E.heat.findChildren(QtWidgets.QSlider):
    if s_.isVisible():
        sl = s_; break
v0 = sl.value()
ev = QtGui.QWheelEvent(QtCore.QPointF(5, 5), sl.mapToGlobal(QtCore.QPointF(5, 5)), QtCore.QPoint(0, -40), QtCore.QPoint(0, -120),
                       QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
app.sendEvent(sl, ev); pump(0.3)
print("slider unchanged by wheel:", sl.value() == v0)
# imported count opens with its cells for review
w.rail.setCurrentRow(1); wait()
C = w.count
C.open_count("Opn4_chick_concentrated"); wait(1200)
print("count open:", C.proj is not None, "cells:", len(C.proj.cells) if C.proj else None,
      "channel now:", [c for c in w.project.profile.counts if c["name"] == "Opn4_chick_concentrated"])
C.set_mode("review"); wait(); shot("20_count_review_imported.png")
w.dirty = False; w.close()
