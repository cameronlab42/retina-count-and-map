"""Small dialogs: background work with a progress bar, MBF marker naming, import reports, batch import."""
from __future__ import annotations

import os
import traceback

from PySide6 import QtCore, QtWidgets


class _Relay(QtCore.QObject):
    """Lives in the GUI thread, so the worker's signals are handled there."""

    def __init__(self, prog, done):
        super().__init__()
        self._prog, self._done = prog, done

    @QtCore.Slot(str, float)
    def prog(self, msg, frac):
        self._prog(msg, frac)

    @QtCore.Slot(object, object)
    def done(self, r, err):
        self._done(r, err)


class _Worker(QtCore.QObject):
    progress = QtCore.Signal(str, float)
    finished = QtCore.Signal(object, object)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            r = self.fn(lambda msg="", frac=0.0: self.progress.emit(str(msg), float(frac or 0)))
            self.finished.emit(r, None)
        except Exception as e:
            self.finished.emit(None, (e, traceback.format_exc()))


def run_with_progress(parent, title, fn):
    """Run fn(progress) in a thread with a progress dialog; returns its result or raises its error."""
    dlg = QtWidgets.QProgressDialog(title, None, 0, 1000, parent)
    dlg.setWindowTitle(title)
    dlg.setWindowModality(QtCore.Qt.WindowModal)
    dlg.setMinimumDuration(300)
    dlg.setAutoClose(False)
    dlg.setValue(0)
    th = QtCore.QThread()
    w = _Worker(fn)
    w.moveToThread(th)
    out = {}
    loop = QtCore.QEventLoop()

    def prog(msg, frac):
        if msg:
            dlg.setLabelText(msg)
        dlg.setValue(int(1000 * max(0.0, min(1.0, frac))))

    def done(r, err):
        out["r"], out["err"] = r, err
        loop.quit()
    relay = _Relay(prog, done)
    w.progress.connect(relay.prog)
    w.finished.connect(relay.done)
    th.started.connect(w.run)
    th.start()
    loop.exec()
    th.quit()
    th.wait()
    dlg.close()
    if out.get("err"):
        e, tb = out["err"]
        e.traceback = tb
        raise e
    return out.get("r")


def show_error(parent, title, e):
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, title, str(e), parent=parent)
    tb = getattr(e, "traceback", None)
    if tb:
        box.setDetailedText(tb)
    box.exec()


def show_report(parent, title, lines, intro=""):
    if not lines and not intro:
        return
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, title, intro or "Imported.", parent=parent)
    if lines:
        box.setInformativeText("\n".join("• " + l for l in lines[:25]) + ("\n…" if len(lines) > 25 else ""))
    box.exec()


class MarkerNamingDialog(QtWidgets.QDialog):
    """Name the markers of MBF tracings once; the names are remembered for the next files."""

    def __init__(self, parent, names, naming):
        super().__init__(parent)
        self.setWindowTitle("Name the markers")
        self.naming = naming
        lay = QtWidgets.QVBoxLayout(self)
        lab = QtWidgets.QLabel("These marker types are in the tracing. Give each the name of the count it "
                               "belongs to (for example TH or c-Fos), or untick it to leave it out. "
                               "The names are remembered for the next tracings.")
        lab.setWordWrap(True)
        lay.addWidget(lab)
        self.table = QtWidgets.QTableWidget(len(names), 3)
        self.table.setHorizontalHeaderLabels(["Marker in the file", "Markers", "Count name"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        for r, (k, n) in enumerate(names.items()):
            it = QtWidgets.QTableWidgetItem(k)
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked if k in naming.drop else QtCore.Qt.Checked)
            self.table.setItem(r, 0, it)
            c = QtWidgets.QTableWidgetItem(str(n))
            c.setFlags(QtCore.Qt.ItemIsEnabled)
            self.table.setItem(r, 1, c)
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(naming.rename.get(k, k)))
        self.table.resizeColumnsToContents()
        lay.addWidget(self.table)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(560, 120 + 32 * min(12, len(names)))

    def accept(self):
        for r in range(self.table.rowCount()):
            k = self.table.item(r, 0).text()
            new = self.table.item(r, 2).text().strip() or k
            if self.table.item(r, 0).checkState() == QtCore.Qt.Checked:
                self.naming.drop.discard(k)
                self.naming.rename[k] = new
            else:
                self.naming.drop.add(k)
        self.naming.save()
        super().accept()


def ask_marker_names(parent, paths, naming, always=False):
    """Ask for names of markers not seen before (or all of them when always=True). False = cancelled."""
    from ..core import importers as I
    found = {}
    for p in paths:
        try:
            for k, n in I.marker_names(p).items():
                found[k] = found.get(k, 0) + n
        except Exception:
            continue
    ask = found if always else {k: found[k] for k in naming.unknown(found)}
    if not ask:
        return True
    return MarkerNamingDialog(parent, ask, naming).exec() == QtWidgets.QDialog.Accepted


class BatchResults(QtWidgets.QDialog):
    def __init__(self, parent, results):
        super().__init__(parent)
        self.setWindowTitle("Batch import")
        lay = QtWidgets.QVBoxLayout(self)
        ok = sum(1 for r in results if r[1])
        lay.addWidget(QtWidgets.QLabel("%d of %d imported." % (ok, len(results))))
        t = QtWidgets.QTableWidget(len(results), 3)
        t.setHorizontalHeaderLabels(["File", "Retina folder", "Notes"])
        t.verticalHeader().hide()
        for r, (src, d, notes) in enumerate(results):
            t.setItem(r, 0, QtWidgets.QTableWidgetItem(os.path.basename(src)))
            t.setItem(r, 1, QtWidgets.QTableWidgetItem(os.path.basename(d) if d else "—"))
            t.setItem(r, 2, QtWidgets.QTableWidgetItem("; ".join(notes)))
        t.horizontalHeader().setStretchLastSection(True)
        t.resizeColumnsToContents()
        lay.addWidget(t)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
        self.resize(820, 420)
