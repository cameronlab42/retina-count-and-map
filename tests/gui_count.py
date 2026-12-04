"""Drive the Count step offscreen on the Retina 4 test folder (synthetic picture): map, paint, train,
find, review, manual count. Screenshots to argv[1]."""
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
D.show_report = lambda *a, **k: None
YES = QtWidgets.QMessageBox.Yes
QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: (print("ASK", a[1], "|", a[2][:90].replace("\n", " ")), YES)[1])
QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: print("INFO", a[1], "|", a[2][:200].replace("\n", " ")))
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("WARN", a[1], "|", a[2][:200]))
QtWidgets.QInputDialog.getDouble = staticmethod(lambda *a, **k: (9.0, True))
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
w = MW.MainWindow(); w.resize(1500, 920); w.show()
w.jobs.failed.disconnect()
w.jobs.failed.connect(lambda label, e: (print("JOB FAILED", label, e), print(getattr(e, "traceback", ""))))
def pump(t=0.2):
    e = time.time() + t
    while time.time() < e:
        app.processEvents(); time.sleep(0.005)
def wait(maxs=600):
    t = time.time()
    pump(0.1)
    while (w.jobs.busy or w.count._live_running) and time.time() - t < maxs:
        pump(0.05)
    pump(0.2)
def shot(n):
    pump(0.5); w.grab().save(os.path.join(out, n)); print("shot", n)

R4 = "/home/user/testdata/R4"
cc = R4 + "/ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat_cellcount_regions"
rt = R4 + "/ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat_retina"
shutil.rmtree(rt, ignore_errors=True)
for d in ("cache",):
    shutil.rmtree(os.path.join(cc, d), ignore_errors=True)
for f in os.listdir(cc + "/c-fos"):
    if f.startswith(("work_", "labels_", "prob", "map_", "lnorm_", "candidates_")):
        os.remove(os.path.join(cc, "c-fos", f))
w._finish_import(cc, I.from_cellcount(cc), "cellcount")
truth = w.project.cells.xy(w.project.cells.select("c-fos"))
print("truth c-fos", len(truth))
w.rail.setCurrentRow(1); pump()
cs = w.count
t0 = time.time()
cs.open_count("c-fos"); wait()
print("open count %.1fs" % (time.time() - t0), "proj", cs.proj is not None, "cells loaded", len(cs.proj.cells), "f", round(cs.proj.f, 3))
shot("c01_open.png")
cs.set_mode("map"); t0 = time.time(); cs.make_map(); wait()
print("map %.1fs" % (time.time() - t0), cs.map_info.text())
shot("c02_map.png")
cs.next_tile(); pump(0.5)
p = cs.proj
x0, y0, x1, y1 = p.tile_rect_image(cs.cur_tile)
um = p.um_per_px
T = truth / um
inside = T[(T[:, 0] > x0 + 10) & (T[:, 0] < x1 - 10) & (T[:, 1] > y0 + 10) & (T[:, 1] < y1 - 10)]
print("cells in tile", len(inside))
v = w.view
def stroke(pts_px, label):
    cs.brush_group.button(label).setChecked(True)
    cs.paint_begin(np.array(pts_px[0]) * um)
    for q in pts_px[1:]:
        cs.paint_to(np.array(q) * um)
    cs.paint_end()
cs.auto.setChecked(False)
cs.brush[1].set_value(3.0); cs.brush[2].set_value(6.0)
for c in inside[:25]:
    stroke([c], 1)
# background: lines between cells
rng = np.random.default_rng(0)
from scipy.spatial import cKDTree
kd = cKDTree(T)
n_bg = 0
for _ in range(400):
    q = rng.uniform([x0 + 5, y0 + 5], [x1 - 5, y1 - 5])
    if kd.query(q)[0] > 15:
        stroke([q, q + [6, 0]], 2); n_bg += 1
    if n_bg >= 40: break
cs.update_label_info(); print(cs.label_info.text())
t0 = time.time(); cs.live_kick(True); wait()
print("train+predict view %.1fs" % (time.time() - t0), "has model", p.has_model())
shot("c03_train.png")
cs.set_mode("find"); pump()
t0 = time.time(); cs.find_cells(); wait()
print("find %.1fs" % (time.time() - t0), cs.find_info.text().replace("\n", " | "))
found = np.array(p.xy()).T * um
d, _ = cKDTree(truth).query(found)
d2, _ = cKDTree(found).query(truth)
print("found", len(found), "truth", len(truth), "found within 5um of truth %.3f" % np.mean(d < 5), "truth recovered %.3f" % np.mean(d2 < 5))
print("retina table c-fos rows", int(np.sum(w.project.cells["count"] == "c-fos")), "sources", set(w.project.cells["source"][w.project.cells["count"] == "c-fos"]))
v.fit(); shot("c04_find.png")
# review: sample 2%
cs.rv_which.button(1).setChecked(True); cs.rv_pct.setValue(2)
cs.set_mode("review"); cs.review_start(); pump()
cs.review_choose(enter=False) if cs.rv and cs.rv.get("choosing") else None
pump(0.3)
r = cs.rv
print("review boxes", len(r["boxes"]), "selected", len(r["sel"]))
bx = r["boxes"][r["idx"]]
cx, cy = p.xy()
inbox = np.flatnonzero((cx > bx[0]) & (cx < bx[2]) & (cy > bx[1]) & (cy < bx[3]))
if len(inbox):
    i = inbox[0]
    cs.review_click(np.array([cx[i], cy[i]]) * um)              # mark wrong
cs.review_click(np.array([(bx[0] + bx[2]) / 2 + 3, (bx[1] + bx[3]) / 2 + 3]) * um)   # add (or toggle)
shot("c05_review.png")
c = p.counts(); print("review counts", c)
cs.review_step(1); pump()
cs.review_finish(); wait(); pump(0.5)
print(cs.save_info.text()[:300].replace("\n", " | "))
print("retina table c-fos rows", int(np.sum(w.project.cells["count"] == "c-fos")), "review values", set(w.project.cells["review"][w.project.cells["count"] == "c-fos"]))
# manual count of Opn4
cs.open_count("Opn4_chick_concentrated"); wait()
cs.set_mode("review"); cs.rv_which.button(0).setChecked(True); cs.rv_box.setValue(1000)
cs.manual_count(); pump(0.3)
r = cs.rv
bx = r["boxes"][r["idx"]]
for k in range(5):
    cs.review_click(np.array([bx[0] + 50 + 60 * k, bx[1] + 80]) * cs.proj.um_per_px)
print("manual counts", cs.proj.counts())
cs.review_step(1); pump()
shot("c06_manual.png")
w.rail.setCurrentRow(0); pump()
w.save()
from rcmap.core.project import RetinaProject
q = RetinaProject.load(rt)
print("saved counts", {n: int(np.sum(q.cells.select(n))) for n in q.cells.counts()})
shot("c07_retina_after.png")
w.dirty = False; w.close()
