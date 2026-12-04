"""Drive the window offscreen: import, draw, tear, undo, save; screenshots to argv[1]."""
import os, sys, time, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6 import QtWidgets, QtCore, QtGui
from PySide6.QtTest import QTest
app = QtWidgets.QApplication([])
from rcmap.gui import style as _S; _S.apply(app)
from rcmap.gui import dialogs as D, mainwindow as MW
from rcmap.core import importers as I
D.show_report = lambda *a, **k: print("REPORT", a[1:])
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("WARN", a[1:3]))
QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: print("INFO", a[1:3]))
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
w = MW.MainWindow(); w.resize(1500, 920); w.show()
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.processEvents(); time.sleep(0.01)
def shot(name):
    pump(0.6); w.grab().save(os.path.join(out, name)); print("shot", name)

R4 = "/home/user/testdata/R4"
cc = R4 + "/ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat_cellcount_regions"
rt = R4 + "/ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat_retina"
shutil.rmtree(rt, ignore_errors=True)
t0 = time.time()
parts = I.from_cellcount(cc)
w._finish_import(cc, parts, "cellcount")
print("import+picture %.1fs" % (time.time() - t0))
shot("01_imported.png")
v = w.view
# timing: zoom in to full res and pan around
times = []
for k in range(6):
    v.zoom_by(1.6); pump(0.25)
    times.append(v.picture.stats.get("ms", 0))
print("repaint ms while zooming", [round(x, 1) for x in times], "level", v.picture.stats.get("level"))
shot("02_zoomed.png")
v.fit(); pump(0.3)
w.fit(); pump(0.3)
# tears tool: click three outline points
g = w.markup.g
n0 = len(g.tears)
O = g.outline
def click(p, mod=QtCore.Qt.NoModifier, button=QtCore.Qt.LeftButton):
    q = v.mapFromScene(QtCore.QPointF(*p))
    QTest.mouseClick(v.viewport(), button, mod, q); pump(0.05)
w.retina.set_tool("tear")
i = len(O) // 3
apex = O[i] * 0.8 + g.outline.mean(0) * 0.2
click(O[i]); click(O[i - 15]); click(O[i + 15])
print("tears", n0, "->", len(g.tears))
w.retina.set_tool("dorsal"); click(O[len(O) // 2])
print("dorsal", g.dorsal)
shot("03_tear_dorsal.png")
w.markup.undo.undo(); w.markup.undo.undo(); pump()
print("after 2 undos tears", len(g.tears), "dorsal", g.dorsal)
w.markup.undo.redo(); w.markup.undo.redo(); pump()
w.save()
from rcmap.core.project import RetinaProject
q = RetinaProject.load(rt)
print("saved tears", len(q.geometry.tears), "dorsal", q.geometry.dorsal, "cells", len(q.cells))
w.retina.set_tool("edit"); shot("04_edit.png")
w.rail.setCurrentRow(1); shot("05_count.png")
w.rail.setCurrentRow(0)
# draw outline on an asc import
asc = R4 + "/ND2_4.asc"
parts = I.from_asc(asc)
shutil.rmtree(R4 + "/ND2_4_retina", ignore_errors=True)
w._finish_import(asc, parts, "tracing")
shot("06_asc.png")
w.retina.set_tool("od"); c = w.markup.g.outline.mean(0)
q0 = v.mapFromScene(QtCore.QPointF(*c)); q1 = v.mapFromScene(QtCore.QPointF(c[0] + 150, c[1]))
QTest.mousePress(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, q0)
ev = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(q1), QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
QtWidgets.QApplication.sendEvent(v.viewport(), ev)
QTest.mouseRelease(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, q1); pump()
print("od", w.markup.g.od)
shot("07_asc_od.png")
w.close()
