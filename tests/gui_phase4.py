"""Export step on one retina and the Experiment step on the synthetic experiment. Screenshots to argv[3]."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets, QtCore
app = QtWidgets.QApplication([])
from rcmap.gui import style as _S; _S.apply(app)
from rcmap.gui import mainwindow as MW
from rcmap.core.project import RetinaProject
for n in ("information", "warning"):
    setattr(QtWidgets.QMessageBox, n, staticmethod(lambda *a, **k: print("MSG", a[1], "|", str(a[2])[:300])))
folder, expf, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
w = MW.MainWindow(); w.resize(1500, 920); w.show()
w.jobs.failed.disconnect()
w.jobs.failed.connect(lambda label, e: (print("JOB FAILED", label, e), print(getattr(e, "traceback", ""))))
def pump(t=0.3):
    e = time.time() + t
    while time.time() < e:
        app.processEvents(); time.sleep(0.005)
def wait(maxs=900):
    t = time.time(); pump(0.4)
    while w.jobs.busy and time.time() - t < maxs:
        pump(0.1)
    pump(0.6)
def shot(name):
    pump(0.3); w.grab().save(os.path.join(out, name)); print("shot", name)
w.set_project(RetinaProject.load(folder)); pump(1)
w.rail.setCurrentRow(2); wait()
w.rail.setCurrentRow(4); wait()
X = w.export
X.c.set("vis", True); X.c.set("warped", True); X.c.set("retistruct", True); X.c.set("fpdf", True)
t = time.time(); X.run(); wait(); pump(2)
print("export %.0fs" % (time.time() - t)); print(X.log.toPlainText())
shot("40_export.png")
w.rail.setCurrentRow(5); pump(0.5)
E = w.experiment
E.open(expf); wait(); wait()
print("counts:", [E.count.itemText(i) for i in range(E.count.count())])
E.c.set("count", "Opn4_chick_concentrated"); E.c.changed.emit("count", True); wait(); wait()
shot("50_exp_small.png")
for v in ("means", "diff", "stats", "ecc", "dv", "nt", "regions"):
    E.c.set("view", v); E.c.changed.emit("view", False); wait(); wait(); shot("51_exp_%s.png" % v)
print("report:", E.out.text()[:800])
E.save_all(); pump(1)
print(sorted(os.listdir(os.path.join(os.path.dirname(expf), "results"))))
w.dirty = False; w.close()
