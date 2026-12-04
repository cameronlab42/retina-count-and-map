"""Drive steps 3 and 4 offscreen on a retina with a reconstruction. Screenshots to argv[2]."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6 import QtWidgets, QtCore
app = QtWidgets.QApplication([])
from rcmap.gui import style as _S; _S.apply(app)
from rcmap.gui import dialogs as D, mainwindow as MW
from rcmap.core.project import RetinaProject
QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: print("INFO", a[1], "|", a[2][:200]))
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("WARN", a[1], "|", a[2][:200]))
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
def setc(c, name, v):
    c.set(name, v); c.changed.emit(name, c.compute.get(name, False)); wait()
w.set_project(RetinaProject.load(folder)); pump(1)
print("rail", w.project.status(), "channels", len(w.channels))
w.rail.setCurrentRow(2); wait(); shot("10_recon_polar.png")
print("state:", w.recon.state.text()[:120], "|", w.recon.quality.text().replace("\n", " / "))
setc(w.recon.c, "cell_size", 6); shot("11_recon_big_points.png")
setc(w.recon.c, "view", "flat"); shot("12_recon_flat.png")
setc(w.recon.c, "view", "polar")
setc(w.recon.c, "img", False); shot("13_recon_noimg.png"); setc(w.recon.c, "img", True)
E = w.explore
w.rail.setCurrentRow(3); wait()
E.tabs.setCurrentIndex(0); wait(); shot("20_heat.png")
setc(E.heat.c, "bino", True); pump(3); wait(); shot("21_heat_bino.png")
setc(E.heat.c, "lut", "inferno"); setc(E.heat.c, "underlay", True); shot("22_heat_inferno_underlay.png")
E.tabs.setCurrentIndex(1); wait(); shot("30_vis.png")
setc(E.vis.c, "tears", False); shot("31_vis_notears.png")
setc(E.vis.c, "binocular", True); setc(E.vis.c, "e2_on", True); setc(E.vis.c, "e2_src", "mirror"); shot("32_vis_bino.png")
E.tabs.setCurrentIndex(2); wait()
names = w.project.cells.counts(); print("counts", names)
if len(names) >= 2:
    E.col.c.set("a", names[0]); E.col.c.set("b", names[1])
E.col.run(); wait(); shot("40_coloc.png")
n0 = len(w.project.cells)
E.col.add("pair"); wait()
print("after add group: counts", w.project.cells.counts(), "cells", n0, "->", len(w.project.cells))
print("derived:", [c for c in w.project.profile.counts if c.get("derived")])
shot("41_coloc_added.png")
E.tabs.setCurrentIndex(3); wait(); E.tile.run(); wait(); shot("50_tiling.png")
E.tabs.setCurrentIndex(4); wait(); E.stat.c.set("n_sim", 39); E.stat.run(); wait(); shot("60_stats.png")
print("stats:", E.stat.result.text()[:300] if hasattr(E.stat, "result") else "")
w.rail.setCurrentRow(2); wait(); shot("14_recon_with_new_group.png")
print("recon rows:", list(w.recon.rows))
print("retina style:", sorted(w.project.style.layer_dict("retina"))[:60])
w.dirty = False; w.close()
