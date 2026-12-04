"""Start the app:  python -m rcmap  [retina folder or file to open]"""
from __future__ import annotations

import os
import sys


def main(argv=None):
    argv = sys.argv if argv is None else argv
    argv = [a for a in argv if not a.startswith("-psn_")]     # added by older macOS when started from Finder
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if here not in sys.path:          # cellcount/ and retinamap/ sit beside rcmap/
        sys.path.insert(0, here)
    from PySide6 import QtGui, QtWidgets
    from .mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName("Retina Count and Map")
    ic = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")
    if os.path.exists(ic):
        app.setWindowIcon(QtGui.QIcon(ic))       # window and (on a Mac) Dock icon
    from . import style
    style.apply(app)
    w = MainWindow()
    w.show()
    if len(argv) > 1:
        p = argv[1]
        if os.path.exists(os.path.join(p, "retina.json")):
            w.load_project(p)
        else:
            from ..core import importers as I
            kind, parts = I.open_any(p)
            w._finish_import(p, parts, kind)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
