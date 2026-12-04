"""Background jobs that keep the window responsive: one main job at a time (with progress in the status
bar), plus quick helper threads (live training, previews)."""
from __future__ import annotations

import traceback

from PySide6 import QtCore


class _Signals(QtCore.QObject):
    progress = QtCore.Signal(str, float)
    done = QtCore.Signal(object, object, object)       # job id, result, error


class _Run(QtCore.QRunnable):
    def __init__(self, jid, fn, sig):
        super().__init__()
        self.jid, self.fn, self.sig = jid, fn, sig

    def _emit(self, signal, *args):
        try:
            signal.emit(*args)
        except RuntimeError:          # the window closed while this job was still running
            pass

    def run(self):
        try:
            r = self.fn(lambda msg="", frac=0.0: self._emit(self.sig.progress, str(msg or ""), float(frac or 0)))
            self._emit(self.sig.done, self.jid, r, None)
        except Exception as e:
            e.traceback = traceback.format_exc()
            self._emit(self.sig.done, self.jid, None, e)


class Jobs(QtCore.QObject):
    """run(fn, done, label): fn(progress) runs in a thread, done(result) in the window's thread."""
    status = QtCore.Signal(str, float)       # message, fraction (-1 = idle)
    failed = QtCore.Signal(str, object)      # label, error

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QtCore.QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.sig = _Signals()
        self.sig.progress.connect(self._progress)
        self.sig.done.connect(self._done)
        self._n = 0
        self._cb = {}
        self.main = None          # id of the main job, if one is running

    @property
    def busy(self):
        return self.main is not None

    def run(self, fn, done=None, label="Working...", main=True, on_error=None):
        if main and self.main is not None:
            return False
        self._n += 1
        jid = self._n
        self._cb[jid] = (done, label, main, on_error)
        if main:
            self.main = jid
            self.status.emit(label, 0.0)
        self.pool.start(_Run(jid, fn, self.sig))
        return True

    def _progress(self, msg, frac):
        if self.main is not None:
            self.status.emit(msg or self._cb.get(self.main, (None, "", 0, 0))[1], frac)

    def _done(self, jid, r, err):
        done, label, main, on_error = self._cb.pop(jid, (None, "", False, None))
        if main and self.main == jid:
            self.main = None
            self.status.emit("", -1.0)
        if err is not None:
            if on_error is not None:
                on_error(err)
            else:
                self.failed.emit(label, err)
            return
        if done is not None:
            done(r)

    def wait(self, ms=-1):
        return self.pool.waitForDone(ms)
