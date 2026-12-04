"""Open a big picture as a new retina and time the first opening, a reopening, and redraws."""
import os, sys, time, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets, QtCore
app = QtWidgets.QApplication([])
from rcmap.gui import mainwindow as MW
from rcmap.core.project import RetinaProject
from rcmap.core.profile import RetinaProfile
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("WARN", a[1:3]))
img = sys.argv[1]
folder = os.path.splitext(img)[0] + "_retina"
shutil.rmtree(folder, ignore_errors=True)
from cellcount.imageio import default_project_dir
shutil.rmtree(default_project_dir(img), ignore_errors=True)
w = MW.MainWindow(); w.resize(1500, 920); w.show()
def pump(t):
    end = time.time() + t
    while time.time() < end:
        app.processEvents(); time.sleep(0.005)
for k in range(2):
    t0 = time.time()
    p = RetinaProject(folder, RetinaProfile(name="big", image_path=img, um_per_px=0.65)); p.save()
    w.set_project(p)
    print("open #%d: %.1f s" % (k + 1, time.time() - t0))
v = w.view
v.fit(); pump(0.5)
res = []
for k in range(14):
    v.zoom_by(1.4); 
    t = time.time(); pump(0.02)
    while v.picture.pending and time.time() - t < 5:
        pump(0.01)
    res.append((round(v.px_per_um(), 3), v.picture.stats["level"], round(v.picture.stats["ms"], 1), round((time.time() - t) * 1000)))
print("zoom (px/um, level, paint ms, ms until all tiles sharp):"); [print("  ", r) for r in res]
t = time.time(); n = 0
for k in range(40):
    v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + 120); pump(0.01); n += 1
print("pan at full res: %.1f ms per step (incl. tile making)" % ((time.time() - t) * 1000 / n), "max paint", round(v.picture.stats["ms"], 1))
print("tiles cached", len(v.picture.cache), "%.0f MB" % (v.picture.cache_bytes / 1e6))
w.dirty = False; w.close()
